import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import compare_m06 as m06
from order_client import RemoteError


ROOT = Path(__file__).parent
KEY = "offline-test-key"
CARD = {"condition": "适用条件为订单统计任务", "tip": "先核对已支付状态，再按已查字段说明处理金额。"}


class FakeDecision:
    actions = []
    views = []

    def __init__(self, _provider, _model, _key):
        self.attempts = []

    def __call__(self, view):
        self.views.append(json.loads(json.dumps(view, ensure_ascii=False)))
        action = self.actions.pop(0)
        self.attempts.append({"requested_model": m06.MODEL, "response_model": "test/model",
                              "http_status": 200, "usage": {"prompt_tokens": 2,
                              "completion_tokens": 1, "total_tokens": 3}, "http_requests": 1})
        return action


class M06Tests(unittest.TestCase):
    def setUp(self):
        self.dataset = m06.load_dataset(m06.DATASET.read_text(encoding="utf-8"))
        FakeDecision.actions = []
        FakeDecision.views = []

    def test_dataset_has_unrelated_columns_and_three_new_unit_cases(self):
        self.assertEqual(self.dataset.columns, ["status", "amount", "freight", "points", "tax_rate"])
        self.assertEqual([case.id for case in self.dataset.cases], ["seed", *m06.CASE_IDS])
        self.assertEqual([case.unit for case in self.dataset.cases], ["分", "元", "元", "分"])
        self.assertTrue(all(set(case.schema) == set(self.dataset.columns) for case in self.dataset.cases))

    def test_actual_http_request_serializes_blind_answer_view(self):
        dataset = self.dataset
        case = dataset.cases[1]
        captured = []
        requested_limits = []

        responses = []
        for action in ({"type": "lookup", "field": "status"},
                {"type": "submit", "answer": "1955.00"}):
            responses.append(json.dumps({"model": "provider/model", "usage": {}, "choices": [{
                "finish_reason": "stop", "message": {"content": json.dumps(action)}}]}).encode())

        class Response:
            status = 200
            def __init__(self, body):
                self.body = body
            def getheader(self, _name):
                return None
            def read(self, _size):
                return self.body

        class Connection:
            def __init__(self, *_args, **_kwargs):
                pass
            def request(self, _method, _path, *, body, **_kwargs):
                request = json.loads(body)
                requested_limits.append(request["max_tokens"])
                captured.append(json.loads(request["messages"][1]["content"]))
            def getresponse(self):
                return Response(responses.pop(0))
            def close(self):
                pass

        with patch("order_client.HTTPSConnection", Connection):
            event, evidence = m06.answer_case(dataset, case, None, KEY)
        first_view, final_view = captured
        self.assertEqual(event["correct"], True)
        self.assertEqual(requested_limits, [4096, 4096])
        self.assertEqual((first_view["remaining_steps"], final_view["remaining_steps"]), (1, 0))
        self.assertEqual(first_view["tool_help"], "lookup 按列名返回当前表中该列的字段说明。")
        self.assertEqual(set(first_view), {"task", "rows", "columns", "observations", "remaining_steps",
                                           "actions_taken", "operations", "tool_help"})
        self.assertEqual([op["type"] for op in final_view["operations"]], ["submit"])
        self.assertEqual(final_view["actions_taken"][0]["action"], {"type": "lookup", "field": "status"})
        self.assertEqual(evidence["actions"], [{"type": "lookup", "field": "status"},
                                                {"type": "submit", "answer": "1955.00"}])
        self.assertTrue(all(set(action).issubset({"type", "field", "answer"})
                            for action in evidence["actions"]))
        for view in (first_view, final_view):
            self.assertNotIn("schema", json.dumps(view))
            self.assertNotIn("case_id", json.dumps(view))
            self.assertNotIn("correct", json.dumps(view))

    def test_review_uses_4096_tokens_and_429_retries_are_bounded(self):
        class Response:
            def __init__(self, status, body=b""):
                self.status = status
                self.body = body
            def getheader(self, _name):
                return None
            def read(self, _size):
                return self.body

        responses = []
        for action in ({"type": "lookup", "field": "status"},
                       {"type": "lookup", "field": "amount"}, {"type": "skip"}):
            body = json.dumps({"model": "provider/model", "usage": {"prompt_tokens": 2,
                "completion_tokens": 1, "total_tokens": 3}, "choices": [{"finish_reason": "stop",
                "message": {"content": json.dumps(action)}}]}).encode()
            responses.extend((Response(429), Response(200, body)))
        requests = []
        requested_limits = []

        class Connection:
            def __init__(self, *_args, **_kwargs):
                pass
            def request(self, _method, _path, *, body, **_kwargs):
                requested_limits.append(json.loads(body)["max_tokens"])
            def getresponse(self):
                return responses.pop(0)
            def close(self):
                pass

        case = self.dataset.cases[0]
        evidence = {"task": self.dataset.task, "rows": case.rows, "columns": self.dataset.columns,
                    "observations": {}, "actions": [], "correct": True,
                    "case_id": case.id, "schema": case.schema}
        with patch("order_client.HTTPSConnection", Connection), patch("order_client.sleep") as sleeper:
            event, card = m06.review_case(evidence, None, KEY)
        self.assertEqual(event["stop_reason"], "skip")
        self.assertIsNone(card)
        self.assertEqual(requested_limits, [4096] * 6)
        self.assertEqual([attempt["http_requests"] for attempt in event["attempts"]], [2, 2, 2])
        self.assertEqual(sleeper.call_args_list, [unittest.mock.call(0.2)] * 3)

    def test_review_lookup_repeat_invalid_and_step_exhaustion(self):
        case = self.dataset.cases[0]
        evidence = {"task": self.dataset.task, "rows": case.rows, "columns": self.dataset.columns,
                    "observations": {"status": case.schema["status"]},
                    "actions": [{"type": "lookup", "field": "status"}], "correct": False,
                    "case_id": case.id, "schema": case.schema}
        FakeDecision.actions = [{"type": "lookup", "field": "status"},
                                {"type": "lookup", "field": "tax_rate"}, {"type": "skip"}]
        with patch.object(m06, "Decision", FakeDecision):
            event, card = m06.review_case(evidence, None, KEY)
        self.assertIsNone(card)
        self.assertEqual(event["stop_reason"], "skip")
        self.assertEqual([item.get("error") for item in event["actions"]], ["invalid_review", None, None])
        self.assertEqual(event["actions"][1]["observation"]["field"], "tax_rate")
        self.assertEqual([view["remaining_steps"] for view in FakeDecision.views], [2, 1, 0])
        review_evidence = FakeDecision.views[0]["current_experience"]
        self.assertEqual(set(review_evidence), {"task", "rows", "columns", "observations", "actions", "correct"})
        self.assertNotIn("schema", json.dumps(FakeDecision.views[0]))
        self.assertNotIn("case_id", json.dumps(FakeDecision.views[0]))
        self.assertEqual([action["type"] for action in FakeDecision.views[2]["operations"]], ["write", "skip"])
        self.assertEqual(FakeDecision.views[1]["review_actions"][0]["error"], "invalid_review")
        self.assertNotIn("unit", json.dumps(FakeDecision.views[0], ensure_ascii=False))

        FakeDecision.actions = [{"type": "lookup", "field": "amount"}] * 3
        with patch.object(m06, "Decision", FakeDecision):
            exhausted, card = m06.review_case(evidence, None, KEY)
        self.assertIsNone(card)
        self.assertEqual(exhausted["stop_reason"], "invalid_review")
        self.assertIn("observation", exhausted["actions"][0])
        self.assertTrue(all("observation" not in item for item in exhausted["actions"][1:]))

        FakeDecision.actions = [{"type": "skip"}]
        with patch.object(m06, "Decision", FakeDecision):
            early, card = m06.review_case(evidence, None, KEY)
        self.assertEqual(early["stop_reason"], "skip")
        self.assertEqual(len(early["actions"]), 1)
        self.assertIsNone(card)

    def test_group_cards_are_isolated_and_rejected_card_text_is_not_logged(self):
        def dispatch(_provider, _model, _key):
            instance = FakeDecision(_provider, _model, _key)
            return instance

        def actions(view):
            if "current_experience" in view:
                if view["remaining_steps"]:
                    evidence = view["current_experience"]
                    unseen = next(field for field in evidence["columns"]
                                  if field not in evidence["observations"])
                    return {"type": "lookup", "field": unseen}
                if view["current_card"] is None:
                    return {"type": "write", "card": CARD}
                return {"type": "keep", "reason": "supported"}
            if not view["observations"]:
                return {"type": "lookup", "field": "status"}
            return {"type": "submit", "answer": "0.00"}

        class Dispatch(FakeDecision):
            def __call__(self, view):
                self.views.append(json.loads(json.dumps(view, ensure_ascii=False)))
                action = actions(view)
                self.attempts.append({"requested_model": m06.MODEL, "response_model": "test/model",
                                      "http_status": 200, "usage": {"prompt_tokens": 2,
                                      "completion_tokens": 1, "total_tokens": 3}, "http_requests": 1})
                return action

        emitted = []
        with patch.object(m06, "Decision", Dispatch):
            summary = m06.run(self.dataset, KEY, emitted.append)
        answers = [event for event in emitted if event["kind"] == "answer"]
        self.assertEqual([event["group"] for event in answers if event["group"] != "seed"],
                         [g for _ in m06.CASE_IDS for g in m06.GROUPS])
        fixed = [event["card"] for event in answers if event["group"] == "fixed"]
        revisable = [event["card"] for event in answers if event["group"] == "revisable"]
        self.assertEqual(fixed, [fixed[0]] * 3)
        self.assertEqual(revisable, [fixed[0]] * 3)
        self.assertTrue(all(event["card"]["state"] == "absent" for event in answers if event["group"] == "no_memory"))
        self.assertEqual(summary["groups"].keys(), set(m06.GROUPS))

        bad = {"type": "write", "card": {"condition": "金额 317", "tip": "不安全卡文本"}}
        FakeDecision.actions = [{"type": "lookup", "field": "amount"},
                                {"type": "lookup", "field": "freight"}, bad]
        seed = self.dataset.cases[0]
        evidence = {"task": self.dataset.task, "rows": seed.rows, "columns": self.dataset.columns,
                    "observations": {}, "actions": [], "correct": False,
                    "case_id": seed.id, "schema": seed.schema}
        with patch.object(m06, "Decision", FakeDecision):
            rejected, card = m06.review_case(evidence, None, KEY)
        self.assertIsNone(card)
        self.assertEqual(rejected["stop_reason"], "card_amount_echo")
        serialized = json.dumps(rejected, ensure_ascii=False)
        self.assertNotIn("不安全卡文本", serialized)
        self.assertNotIn("金额 317", serialized)

    def test_review_does_not_change_answer_verdict(self):
        case = self.dataset.cases[0]
        evidence = {"task": self.dataset.task, "rows": case.rows, "columns": self.dataset.columns,
                    "observations": {}, "actions": [{"type": "submit", "answer": "0.00"}],
                    "correct": False, "case_id": case.id, "schema": case.schema}
        FakeDecision.actions = [{"type": "lookup", "field": "status"},
                                {"type": "lookup", "field": "amount"},
                                {"type": "write", "card": CARD}]
        with patch.object(m06, "Decision", FakeDecision):
            review, _ = m06.review_case(evidence, None, KEY)
        self.assertFalse(evidence["correct"])
        self.assertEqual(review["stop_reason"], "write")
        self.assertNotIn("correct", review)

    def test_unavailable_service_stops_the_experiment(self):
        calls = []

        class Unavailable:
            def __init__(self, *_args):
                self.attempts = []
            def __call__(self, _view):
                calls.append(True)
                self.attempts.append({"http_status": 401, "http_requests": 1,
                                      "usage": {"prompt_tokens": None, "completion_tokens": None,
                                                "total_tokens": None}, "error": "http_status"})
                raise RemoteError("http_status")

        emitted = []
        with patch.object(m06, "Decision", Unavailable):
            result = m06.run(self.dataset, KEY, emitted.append)
        self.assertEqual(result["stop_reason"], "http_status")
        self.assertTrue(result["incomplete"])
        self.assertEqual(len(calls), 1)
        self.assertEqual([event["kind"] for event in emitted], ["answer"])

    def test_unhashable_action_and_ungraded_answer_stop_without_review(self):
        actions = iter([{"type": []}])
        class BrokenDecision:
            def __init__(self, *_args):
                self.attempts = []
            def __call__(self, _view):
                self.attempts.append({"http_status": 200, "http_requests": 1,
                                      "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                                "total_tokens": 2}})
                return next(actions)
        emitted = []
        with patch.object(m06, "Decision", BrokenDecision):
            result = m06.run(self.dataset, KEY, emitted.append)
        self.assertTrue(result["incomplete"])
        self.assertEqual(result["stop_reason"], "invalid_action")
        self.assertEqual([event["kind"] for event in emitted], ["answer"])

    def test_revisable_revision_does_not_change_fixed_card(self):
        case = self.dataset.cases[0]
        initial = m06.Card("旧条件", "旧建议")
        revised, outcome, _ = m06.apply_review(
            {"type": "revise", "card": {"condition": "新条件", "tip": "新建议"},
             "reason": "conflict"},
            initial, KEY, {"columns": self.dataset.columns, "rows": case.rows,
                           "actions": [], "observations": {}})
        self.assertEqual(outcome, "revise")
        self.assertEqual(initial.content(), {"condition": "旧条件", "tip": "旧建议"})
        self.assertEqual(revised.content(), {"condition": "新条件", "tip": "新建议"})

    def test_question_and_disable_card_states_flow_into_answer_view(self):
        case = self.dataset.cases[1]
        initial = m06.Card("旧条件", "旧建议")
        evidence = {"task": self.dataset.task, "rows": case.rows, "columns": self.dataset.columns,
                    "observations": {}, "actions": [{"type": "submit", "answer": "0.00"}],
                    "correct": False, "case_id": case.id, "schema": case.schema}
        FakeDecision.actions = [{"type": "question", "reason": "insufficient"}]
        with patch.object(m06, "Decision", FakeDecision):
            _, questioned = m06.review_case(evidence, initial, KEY)
        self.assertEqual(questioned.state, "uncertain")
        uncertain_view = m06.view_for_answer(self.dataset, case, {}, [], questioned, 1)
        self.assertTrue(uncertain_view["optional_reference"]["uncertain"])

        FakeDecision.actions = [{"type": "disable", "reason": "conflict"}]
        with patch.object(m06, "Decision", FakeDecision):
            _, disabled = m06.review_case(evidence, questioned, KEY)
        self.assertEqual(disabled.state, "disabled")
        disabled_view = m06.view_for_answer(self.dataset, case, {}, [], disabled, 1)
        self.assertNotIn("optional_reference", disabled_view)


if __name__ == "__main__":
    unittest.main()
