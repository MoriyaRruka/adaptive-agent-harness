import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, patch

import compare_memory as comparison
from order_harness import simulate


KEY = "fake-scope-token"
PRIVATE = "private-reasoning-and-response"
CONDITION = "fake-card-condition"
USAGE = {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}


def generation(tip):
    return {"type": "write", "card": {"condition": CONDITION, "tip": tip}}


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.getenv = self.enterContext(patch("compare_memory.os.getenv", return_value=KEY))
        self.https = self.enterContext(patch("order_client.HTTPSConnection", side_effect=self.connection))
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory(dir=Path(__file__).parent)))
        self.log = self.directory / "log.jsonl"
        self.views = []
        self.respond = simulate

    def connection(self, host, timeout):
        self.assertEqual((host, timeout), ("api-inference.modelscope.cn", 15))
        connection = Mock()
        connection.request.side_effect = self.receive
        connection.getresponse.side_effect = lambda: self.response
        return connection

    def receive(self, method, path, *, body, headers):
        request = json.loads(body)
        self.assertEqual((method, path, headers["Authorization"]),
                         ("POST", "/v1/chat/completions", f"Bearer {KEY}"))
        self.assertEqual((request["model"], request["max_tokens"], request["stream"]),
                         ("Qwen/Qwen4-35B-A3B", 1024, False))
        self.assertEqual(len(request["messages"]), 2)
        view = json.loads(request["messages"][1]["content"])
        self.views.append(view)
        result = self.respond(view)
        status, finish, usage = 200, "stop", USAGE
        if isinstance(result, tuple):
            status, finish, usage, result = result
        content = result if isinstance(result, str) else json.dumps(result)
        response = self.response = Mock(status=status)
        response.getheader.return_value = None
        response.read.return_value = json.dumps({
            "model": "provider/actual-model", "usage": usage,
            "choices": [{"finish_reason": finish, "message": {"content": content,
                         "reasoning_content": PRIVATE}}],
        }).encode()

    def invoke(self, *args):
        console = io.StringIO()
        with redirect_stdout(console):
            code = comparison.main(args)
        output = console.getvalue()
        log = self.log.read_text(encoding="utf-8") if self.log.is_file() else ""
        for secret in (KEY, PRIVATE, CONDITION):
            self.assertNotIn(secret, output + log)
        return code, json.loads(output), [json.loads(line) for line in log.splitlines()]

    def live(self, *args):
        return self.invoke("--live", "--out", str(self.log), *args)

    def test_preview_and_configuration_do_not_send_requests(self):
        code, plan, events = self.invoke("--rounds", "1", "--out", str(self.log))
        self.assertEqual((code, plan["kind"], plan["planned"], plan["max_requests_per_round"]),
                         (0, "plan", 10, 33))
        self.assertEqual(events, [])
        self.assertFalse(self.log.exists())
        self.getenv.assert_not_called()
        code, error, _ = self.invoke("--provider", PRIVATE)
        self.assertEqual((code, error["stop_reason"]), (2, "invalid_arguments"))
        for key, reason in [(None, "missing_api_key"), ("bad key", "invalid_api_key")]:
            self.getenv.return_value = key
            code, error, _ = self.live()
            self.assertEqual((code, error["stop_reason"]), (2, reason))
            self.assertFalse(self.log.exists())
        self.getenv.assert_has_calls([call("MODELSCOPE_API_TOKEN")] * 2)
        self.https.assert_not_called()
        self.getenv.return_value = KEY
        self.log.write_text('{"original":true}\n', encoding="utf-8")
        code, error, events = self.live()
        self.assertEqual((code, error["stop_reason"], events), (2, "output_exists", [{"original": True}]))
        self.https.assert_not_called()

    def test_live_option_cannot_be_abbreviated(self):
        self.getenv.return_value = None
        for option in ("--l", "--li", "--liv"):
            with self.subTest(option=option):
                code, error, events = self.invoke(option, "--out", str(self.log))
                self.assertEqual((code, error["stop_reason"], events), (2, "invalid_arguments", []))
        self.assertFalse(self.log.exists())
        self.getenv.assert_not_called()
        self.https.assert_not_called()

    def test_two_independent_rounds_and_card_transitions(self):
        answers_before_review = []
        cards = iter([generation("first-round-card"), generation("second-round-card")])
        revisions = iter([{"type": "revise", "reason": "supported", "card": {
                               "condition": CONDITION, "tip": "updated-card"}},
                          {"type": "question", "reason": "conflict"},
                          {"type": "disable", "reason": "conflict"},
                          {"type": "keep", "reason": "insufficient"}])

        def respond(view):
            if "current_experience" not in view:
                return simulate(view)
            evidence = view["current_experience"]
            self.assertEqual(set(evidence), {"task", "rows", "columns", "observations", "actions", "correct"})
            self.assertTrue(evidence["correct"])
            self.assertEqual(len(evidence["actions"]), 3)
            answers_before_review.append(sum('"kind": "answer"' in line
                                             for line in self.log.read_text(encoding="utf-8").splitlines()))
            return next(revisions if "current_card" in view else cards)

        self.respond = respond
        code, summary, events = self.live()
        self.assertEqual((code, summary["planned"], summary["completed"], summary["correct"],
                          summary["queried_amount"], summary["request_count"], summary["tokens"]),
                         (0, 20, 20, 20, 20, 66, 1056))
        self.assertEqual(summary["comparable_rounds"], [1, 2])
        self.assertEqual(answers_before_review, [1, 8, 9, 11, 18, 19])
        self.assertEqual(summary["answering"]["request_count"], 60)
        self.assertEqual(summary["generation"]["request_count"], 2)
        self.assertEqual(summary["revision"]["request_count"], 4)
        answers = [event for event in events if event["kind"] == "answer"]
        generations = [event for event in events if event["kind"] == "generation"]
        self.assertEqual([event["request_count"] for event in events if event["kind"] == "round_summary"],
                         [33, 33])
        self.assertNotEqual(generations[0]["after"]["digest"], generations[1]["after"]["digest"])
        for number, (_, sequence) in enumerate(comparison.PLANS, 1):
            groups = {group: [e for e in answers if e["round"] == number and e["group"] == group]
                      for group in comparison.GROUPS}
            initial = generations[number - 1]["after"]
            for group in groups.values():
                self.assertEqual([e["case_id"] for e in group], list(sequence))
            self.assertEqual([e["card"] for e in groups["fixed"]], [initial] * 3)
            self.assertEqual(groups["revisable"][0]["card"], initial)
            self.assertEqual([e["card"]["state"] for e in groups["revisable"]],
                             ["active", "active", "uncertain"] if number == 1 else
                             ["active", "disabled", "disabled"])
            self.assertTrue(all(e["card"]["state"] == "absent" for e in groups["no_memory"]))
        task_views = [view for view in self.views if "current_experience" not in view and not view["observations"]]
        for view, answer in zip(task_views, answers, strict=True):
            keys = {"task", "rows", "columns", "observations", "operations"}
            if answer["card"]["state"] in ("active", "uncertain"):
                keys.add("optional_reference")
                self.assertEqual(view["optional_reference"]["uncertain"], answer["card"]["state"] == "uncertain")
            self.assertEqual(set(view), keys)
            self.assertEqual(answer["attempts"][-1]["response_model"], "provider/actual-model")
            self.assertEqual(answer["attempts"][-1]["action"]["answer"], answer["submitted_answer"])

    def test_no_card_and_wrong_or_malformed_answers_count_as_completed(self):
        outcomes = iter([{"type": "lookup", "field": "status"}, {"type": "submit", "answer": "1.00"},
                         {"type": "skip"}, {"type": "submit", "answer": PRIVATE},
                         {"type": "submit", "answer": "9.0"}, PRIVATE,
                         (200, "length", None, PRIVATE), {"type": "submit", "answer": "9x0"}])

        def respond(view):
            if "current_experience" in view:
                evidence = view["current_experience"]
                self.assertEqual(set(evidence["observations"]), {"status"})
                self.assertEqual(evidence["actions"][-1], {"type": "submit", "answer": "1.00"})
                self.assertFalse(evidence["correct"])
                self.assertNotIn("56.26", json.dumps(evidence))
            return next(outcomes, {"type": "submit", "answer": "1.00"})

        self.respond = respond
        code, summary, events = self.live("--rounds", "1")
        self.assertEqual((code, summary["completed"], summary["correct"], summary["incomplete"]), (0, 10, 0, False))
        self.assertEqual(summary["comparable_rounds"], [])
        self.assertIsNone(summary["comparable_groups"])
        self.assertIsNone(summary["tokens"])
        self.assertEqual(summary["revision"]["request_count"], 0)
        self.assertTrue(all("optional_reference" not in view for view in self.views))
        answers = [event for event in events if event["kind"] == "answer"]
        self.assertEqual([e["stop_reason"] for e in answers[:5]], [
            "submitted", "invalid_submission", "invalid_submission", "invalid_model_output", "output_limit"])
        self.assertTrue(answers[1]["submission_redacted"])
        self.assertEqual(answers[2]["submitted_answer"], "9.0")
        self.assertTrue(answers[5]["submission_redacted"])
        self.assertIs(answers[4]["attempts"][0]["output_limit"], True)

    def test_timeout_after_generation_stops_and_preserves_partial_log(self):
        def respond(view):
            if "current_experience" in view:
                return generation("fake-valid-tip")
            if len(self.views) == 6:
                raise TimeoutError(PRIVATE)
            return simulate(view)

        self.respond = respond
        code, summary, events = self.live()
        self.assertEqual((code, summary["stop_reason"], summary["request_count"], summary["incomplete"]),
                         (1, "timeout", 6, True))
        self.assertEqual((summary["planned"], summary["completed"], summary["correct"]), (20, 1, 1))
        self.assertIsNone(summary["tokens"])
        self.assertEqual(self.https.call_count, 6)
        self.assertEqual(events[-3]["attempts"][-1]["error"], "timeout")
        self.assertEqual(events[-1], summary)
        self.assertEqual(summary["comparable_rounds"], [])
        self.assertIsNone(summary["comparable_groups"])

    def test_rejected_revision_keeps_card_and_rejected_generation_does_not_create_one(self):
        cards = iter([generation("valid-tip"), generation(KEY)])
        second_round = False

        def respond(view):
            nonlocal second_round
            if "current_card" in view:
                return {"type": "revise", "card": {"condition": CONDITION, "tip": PRIVATE * 5},
                        "reason": "conflict"}
            if "current_experience" in view:
                return next(cards)
            if ["posted", 293] in view["rows"]:
                second_round = True
            return simulate(view) if second_round else {"type": "submit", "answer": "1.00"}

        self.respond = respond
        code, summary, events = self.live()
        self.assertEqual((code, summary["comparable_rounds"], summary["request_count"]), (0, [1], 44))
        revisions = [event for event in events if event["kind"] == "revision"]
        self.assertEqual([event["stop_reason"] for event in revisions], ["invalid_review"] * 2)
        self.assertTrue(all(event["before"] == event["after"] for event in revisions))
        failed = next(event for event in events if event["kind"] == "generation" and event["round"] == 2)
        self.assertEqual((failed["stop_reason"], failed["after"]["state"]), ("invalid_review", "absent"))
        round_summaries = [event for event in events if event["kind"] == "round_summary"]
        self.assertEqual(summary["comparable_groups"], round_summaries[0]["groups"])
        full = summary["groups"]["fixed"]
        subset = summary["comparable_groups"]["fixed"]
        self.assertEqual((full["planned"], full["correct"], full["queried_amount"], full["tokens"]), (6, 3, 3, 192))
        self.assertEqual((subset["planned"], subset["correct"], subset["queried_amount"], subset["tokens"]),
                         (3, 0, 0, 48))

    def test_generation_rejects_current_amount_and_own_submission(self):
        for tip in ("曾见到一笔 ５，３０９ 元", "上次合计54.95元", "上次合计＋５４．９５０元"):
            with self.subTest(tip=tip):
                self.log = self.log.with_name(f"generation-{len(self.views)}.jsonl")
                self.respond = lambda view: (generation(tip) if "current_experience" in view else
                                             {"type": "submit", "answer": "54.95"})
                code, summary, events = self.live("--rounds", "1")
                created = next(event for event in events if event["kind"] == "generation")
                self.assertEqual(code, 0)
                self.assertEqual((created["stop_reason"], created["after"]["state"]), ("card_amount_echo", "absent"))
                self.assertIsNone(summary["comparable_groups"])
                self.assertNotIn("optional_reference", json.dumps(self.views))
                self.assertNotIn(json.dumps(tip)[1:-1], self.log.read_text(encoding="utf-8"))

    def test_revision_rejects_echo_and_keeps_general_conversion_rule(self):
        rule = "分转元时除以100，100分等于1元。"
        first_seed = True
        conditions = iter(("上次合计54.950元", "上次有 3,971.00 元"))

        def respond(view):
            nonlocal first_seed
            if "current_card" in view:
                return {"type": "revise", "reason": "supported",
                        "card": {"condition": next(conditions), "tip": "记住前题金额"}}
            if "current_experience" in view:
                return generation(rule)
            if first_seed:
                first_seed = False
                return {"type": "submit", "answer": "100.00"}
            return {"type": "submit", "answer": "54.95"}

        self.respond = respond
        code, summary, events = self.live("--rounds", "1")
        self.assertEqual((code, summary["comparable_rounds"]), (0, [1]))
        revisions = [event for event in events if event["kind"] == "revision"]
        self.assertEqual([event["stop_reason"] for event in revisions], ["card_amount_echo"] * 2)
        self.assertTrue(all(event["before"] == event["after"] for event in revisions))
        references = [view["optional_reference"]["tip"] for view in self.views if "optional_reference" in view]
        self.assertEqual(references, [rule] * 6)
        self.assertNotIn("3,971.00", self.log.read_text(encoding="utf-8"))

    def test_revision_rejects_fullwidth_comma_list_of_visible_amounts(self):
        def respond(view):
            if "current_card" in view:
                return {"type": "revise", "reason": "supported",
                        "card": {"condition": CONDITION, "tip": "683，3971，4812"}}
            if "current_experience" in view:
                return generation("valid-tip")
            return {"type": "submit", "answer": "1.00"}

        self.respond = respond
        code, _, events = self.live("--rounds", "1")
        revised = next(event for event in events if event["kind"] == "revision" and event["case_id"] == "holdout-a")
        self.assertEqual((code, revised["stop_reason"]), (0, "card_amount_echo"))
        self.assertEqual(revised["before"], revised["after"])

    def test_transport_truncation_stops_and_has_no_output_limit_flag(self):
        def truncated(host, timeout):
            connection = self.connection(host, timeout)

            def getresponse():
                self.response.getheader.return_value = "4000"
                return self.response

            connection.getresponse.side_effect = getresponse
            return connection

        self.https.side_effect = truncated
        code, summary, events = self.live("--rounds", "1")
        self.assertEqual((code, summary["stop_reason"], summary["request_count"]), (1, "response_truncated", 1))
        self.assertNotIn("output_limit", events[1]["attempts"][0])

    def test_http_error_during_review_after_seed_reaches_step_limit(self):
        def respond(view):
            if "current_experience" in view:
                evidence = view["current_experience"]
                self.assertEqual(evidence["observations"].keys(), {"status"})
                self.assertIsNone(evidence["correct"])
                return 503, "stop", None, PRIVATE
            return {"type": "lookup", "field": "amount" if len(self.views) == 3 else "status"}

        self.respond = respond
        code, summary, events = self.live()
        self.assertEqual((code, summary["stop_reason"], summary["completed"], summary["request_count"]),
                         (1, "http_status", 1, 4))
        self.assertEqual(events[1]["stop_reason"], "budget_exhausted")
        self.assertTrue(events[1]["queried_amount"])
        self.assertEqual(events[2]["attempts"][0]["http_status"], 503)
        self.response.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
