import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import compare_models as comparison
from order_client import SYSTEM_PROMPT
from order_harness import simulate


FAKE_KEY = "test-modelscope-token"
PRIVATE = "private implementation or reasoning text"
OUT = Path("comparison-test.jsonl")


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.getenv = self.enterContext(patch("compare_models.os.getenv", return_value=FAKE_KEY))
        self.https = self.enterContext(patch("order_client.HTTPSConnection"))
        self.log = io.StringIO()
        self.handle = MagicMock()
        self.handle.__enter__.return_value = self.handle
        self.handle.write.side_effect = self.log.write
        self.exists = False
        self.opens = []
        real_open = Path.open

        def open_path(path, mode="r", **kwargs):
            if path.name == "example.json":
                return real_open(path, mode, **kwargs)
            if path != OUT:
                raise OSError(PRIVATE)
            self.opens.append(mode)
            if mode == "x":
                if self.exists:
                    raise FileExistsError(PRIVATE)
                self.exists = True
                return self.handle
            if not self.exists:
                raise FileNotFoundError(PRIVATE)
            return io.StringIO(self.log.getvalue())

        self.enterContext(patch.object(Path, "open", autospec=True, side_effect=open_path))

    def run_cli(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                code = comparison.main(list(args))
            except SystemExit as exc:
                code = exc.code
        output = stdout.getvalue() + stderr.getvalue()
        safe_output = output + (self.log.getvalue() if "--live" in args else "")
        self.assertNotIn(FAKE_KEY, safe_output)
        self.assertNotIn(PRIVATE, safe_output)
        return code, json.loads(output)

    def live(self, rounds=1):
        return self.run_cli("--live", "--out", str(OUT), "--rounds", str(rounds))

    def rows(self):
        return [json.loads(line) for line in self.log.getvalue().splitlines()]

    def server(self, decide):
        def connect(host, *, timeout):
            self.assertEqual((host, timeout), ("api-inference.modelscope.cn", 15))
            connection = Mock()

            def request(method, path, *, body, headers):
                self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
                self.assertEqual(headers["Authorization"], f"Bearer {self.getenv.return_value}")
                payload = json.loads(body)
                self.assertEqual(payload["max_tokens"], 1024)
                self.assertEqual(len(payload["messages"]), 2)
                self.assertEqual(payload["messages"][0], {"role": "system", "content": SYSTEM_PROMPT})
                view = json.loads(payload["messages"][1]["content"])
                self.assertEqual(set(view), {"columns", "rows", "task", "operations", "observations"})
                reply = decide(payload["model"], view)
                action, status, tokens = reply[:3]
                response_model = reply[3] if len(reply) > 3 else "served/actual-model"
                response = connection.getresponse.return_value
                response.status = status
                response.getheader.return_value = None
                content = action if isinstance(action, str) else json.dumps(action)
                response.read.return_value = json.dumps({
                    "model": response_model, "usage": {"total_tokens": tokens},
                    "choices": [{"finish_reason": "stop", "message": {
                        "content": content, "reasoning_content": PRIVATE,
                    }}],
                }).encode("utf-8")

            connection.request.side_effect = request
            return connection

        self.https.side_effect = connect

    def test_preview_fixed_plan_and_no_side_effects(self):
        code, preview = self.run_cli("--out", str(OUT))
        self.assertEqual((code, preview["kind"], preview["planned"], preview["max_requests"]), (0, "preview", 18, 54))
        self.assertEqual(preview["max_output_tokens"], 1024)
        schedule = [(row["round"], row["case_id"], row["requested_model"]) for row in preview["plan"]]
        models = comparison.MODELS
        self.assertEqual(schedule, [(1, case, model) for case in ("A", "B", "A2") for model in models]
                         + [(2, case, model) for case in ("A2", "B", "A") for model in models[1:] + models[:1]])
        self.assertEqual(self.run_cli("--rounds", "1")[1]["planned"], 9)
        self.assertEqual(self.opens, [])
        self.getenv.assert_not_called()
        self.https.assert_not_called()

    def test_live_preserves_case_independence_and_replays_summary(self):
        observations = []

        def decide(model, view):
            observations.append(view["observations"])
            self.assertEqual(self.handle.flush.call_count, (len(observations) - 1) // 3)
            return simulate(view), 200, 5

        self.server(decide)
        code, summary = self.live(rounds=2)
        self.assertEqual((code, summary["completed"], summary["correct"], summary["request_count"],
                          summary["total_tokens"], summary["amount_lookups"], summary["incomplete"]),
                         (0, 18, 18, 54, 270, 18, False))
        self.assertEqual(observations[::3], [{}] * 18)
        self.assertEqual(self.handle.flush.call_count, 18)
        self.assertEqual(self.opens, ["x"])
        self.getenv.assert_called_once_with("MODELSCOPE_API_TOKEN")
        for model in comparison.MODELS:
            self.assertEqual(summary["models"][model]["correct"], 6)
        first = self.rows()[0]
        self.assertEqual(first["response_models"], ["served/actual-model"])
        self.assertEqual(first["submitted_answer"], "20.00")
        self.assertEqual(first["events"][1]["action"], {"type": "lookup", "field": "amount"})
        self.assertIsNone(first["usage"]["prompt_tokens"])
        self.assertGreaterEqual(first["elapsed_ns"], 0)
        self.assertEqual(self.run_cli("--report", str(OUT)), (0, summary))
        self.assertEqual(self.https.call_count, 54)
        self.getenv.assert_called_once_with("MODELSCOPE_API_TOKEN")

        self.log = io.StringIO(json.dumps(first) + "\n")
        code, partial = self.run_cli("--report", str(OUT))
        self.assertEqual((code, partial["planned"], partial["completed"], partial["stop_reason"]),
                         (1, 18, 1, "log_incomplete"))
        del first["tokens"]
        self.log = io.StringIO(json.dumps(first) + "\n")
        self.assertEqual(self.run_cli("--report", str(OUT)), (2, {"kind": "error", "stop_reason": "invalid_log"}))

    def test_answer_errors_continue_and_are_counted_separately(self):
        actions = iter([
            {"type": "submit", "answer": "20.00"}, {"type": "submit", "answer": "2000.00"},
            PRIVATE, {"type": "submit", "answer": PRIVATE}, {"type": "delete", "extra": PRIVATE},
            *[{"type": "lookup", "field": "amount"}] * 3,
            *[{"type": "submit", "answer": "13.25"}] * 3,
        ])
        self.server(lambda model, view: (next(actions), 200, 2))
        code, summary = self.live()
        self.assertEqual((code, summary["completed"], summary["correct"], summary["wrong"],
                          summary["not_submitted"], summary["correct_without_amount"],
                          summary["cases_with_amount_lookup"], summary["amount_lookups"]), (0, 9, 4, 1, 4, 4, 1, 3))
        self.assertEqual([row["stop_reason"] for row in self.rows()[2:6]],
                         ["invalid_model_output", "invalid_submission", "invalid_action", "budget_exhausted"])
        self.assertIsNone(self.rows()[3]["submitted_answer"])

    def test_http_error_stops_and_keeps_failed_case_and_prior_rows(self):
        replies = iter([({"type": "submit", "answer": "20.00"}, 200, 3), (PRIVATE, 503, 3)])
        self.server(lambda model, view: next(replies))
        code, summary = self.live()
        self.assertEqual((code, summary["planned"], summary["recorded"], summary["completed"],
                          summary["service_errors"], summary["request_count"], summary["total_tokens"],
                          summary["stop_reason"], summary["incomplete"]), (1, 9, 2, 1, 1, 2, None, "http_status", True))
        self.assertEqual(self.https.call_count, 2)
        self.assertEqual(self.rows()[-1]["events"][0]["http_status"], 503)
        self.assertEqual(self.run_cli("--report", str(OUT)), (1, summary))

    def test_timeout_stops_without_retry(self):
        self.https.side_effect = TimeoutError(PRIVATE)
        code, summary = self.live()
        self.assertEqual((code, summary["completed"], summary["stop_reason"]), (1, 0, "timeout"))
        self.assertEqual(self.rows()[0]["events"][0]["error"], "timeout")
        self.https.assert_called_once()

    def test_response_model_summary_marks_missing_and_mismatch_and_report_replays_it(self):
        def decide(model, view):
            response_model = None if model == comparison.MODELS[0] else model
            if model == comparison.MODELS[2]:
                response_model = "served/wrong"
            return simulate(view), 200, 1, response_model

        self.server(decide)
        code, summary = self.live()
        first = summary["models"][comparison.MODELS[0]]
        second = summary["models"][comparison.MODELS[1]]
        third = summary["models"][comparison.MODELS[2]]
        self.assertEqual((first["response_models"], first["response_model_status"],
                          first["response_model_missing"], first["response_model_consistent"]),
                         ([], "unknown", True, None))
        self.assertEqual((second["response_models"], second["response_model_status"],
                          second["response_model_inconsistent"], second["response_model_consistent"]),
                         ([comparison.MODELS[1]], "consistent", False, True))
        self.assertEqual((third["response_models"], third["response_model_status"],
                          third["response_model_inconsistent"], third["response_model_consistent"]),
                         (["served/wrong"], "inconsistent", True, False))
        self.assertEqual(self.run_cli("--report", str(OUT)), (0, summary))

    def test_response_model_completeness_checks_every_step(self):
        def decide(model, view):
            response_model = model if not view["observations"] else None
            return simulate(view), 200, 1, response_model

        self.server(decide)
        code, summary = self.live()
        for model in comparison.MODELS:
            group = summary["models"][model]
            self.assertEqual((group["response_models"], group["response_model_status"],
                              group["response_model_missing"], group["response_model_consistent"]),
                             ([model], "unknown", True, None))
        self.assertEqual(self.run_cli("--report", str(OUT)), (0, summary))

    def test_report_rejects_nested_response_models_without_type_error(self):
        self.server(lambda model, view: (simulate(view), 200, 1))
        self.live()
        row = self.rows()[0]
        row["response_models"] = {"unexpected": []}
        self.log = io.StringIO(json.dumps(row) + "\n")
        code, result = self.run_cli("--report", str(OUT))
        self.assertEqual((code, result), (2, {"kind": "error", "stop_reason": "invalid_log"}))

    def test_output_limit_is_a_non_submitted_case_and_continues(self):
        calls = 0

        def connect(host, *, timeout):
            connection = Mock()

            def request(method, path, *, body, headers):
                nonlocal calls
                payload = json.loads(body)
                view = json.loads(payload["messages"][1]["content"])
                calls += 1
                if calls == 1:
                    action, status, tokens, response_model, finish = {}, 200, 7, "served/limited", "length"
                else:
                    action, status, tokens = simulate(view), 200, 5
                    response_model, finish = "served/actual-model", "stop"
                response = connection.getresponse.return_value
                response.status = status
                response.getheader.return_value = None
                response.read.return_value = json.dumps({
                    "model": response_model, "usage": {"total_tokens": tokens},
                    "choices": [{"finish_reason": finish, "message": {"content": json.dumps(action)}}],
                }).encode()

            connection.request.side_effect = request
            return connection

        self.https.side_effect = connect
        code, summary = self.live()
        self.assertEqual((code, summary["recorded"], summary["completed"], summary["correct"],
                          summary["not_submitted"], summary["service_errors"], summary["request_count"],
                          summary["total_tokens"]), (0, 9, 9, 8, 1, 0, 25, 127))
        self.assertEqual(self.rows()[0]["stop_reason"], "output_limit")
        self.assertTrue(self.rows()[0]["events"][0]["output_limit"])
        self.assertEqual(self.rows()[0]["tokens"], 7)

    def test_write_failure_and_interrupt_mark_request_total_unknown(self):
        self.server(lambda model, view: (simulate(view), 200, 5))
        self.handle.flush.side_effect = OSError(PRIVATE)
        code, summary = self.live()
        self.assertEqual((code, summary["recorded_request_count"], summary["request_count"],
                          summary["request_count_unknown"], summary["possible_request_undercount"],
                          summary["incomplete"]), (2, 0, None, True, True, True))
        self.assertEqual(self.https.call_count, 3)
        code, report = self.run_cli("--report", str(OUT))
        self.assertEqual((code, report["recorded_request_count"], report["request_count"],
                          report["request_count_unknown"], report["possible_request_undercount"],
                          report["total_tokens"], report["recorded_total_tokens"],
                          report["models"][comparison.MODELS[0]]["request_count"],
                          report["models"][comparison.MODELS[0]]["recorded_request_count"]),
                         (1, 3, None, True, True, None, 15, None, 3))

        self.https.reset_mock()
        self.exists = False
        self.log = io.StringIO()
        self.handle.flush.side_effect = None
        self.https.side_effect = KeyboardInterrupt(PRIVATE)
        code, interrupted = self.run_cli("--live", "--out", str(OUT), "--rounds", "1")
        self.assertEqual((code, interrupted["recorded_request_count"], interrupted["request_count"],
                          interrupted["request_count_unknown"], interrupted["possible_request_undercount"]),
                         (1, 0, None, True, True))

    def test_invalid_key_arguments_and_exclusive_output(self):
        for value, reason in [(None, "missing_api_key"), ("invalid key", "invalid_api_key"), ("Qwen", "invalid_api_key")]:
            with self.subTest(reason=reason):
                self.getenv.return_value = value
                self.assertEqual(self.live()[1]["stop_reason"], reason)
                self.assertEqual(self.opens, [])
        self.getenv.reset_mock()
        self.assertEqual(self.run_cli("--live")[0], 2)
        self.assertEqual(self.run_cli("--rounds", PRIVATE)[0], 2)
        self.getenv.assert_not_called()
        self.exists = True
        self.log.write("existing log")
        self.getenv.return_value = FAKE_KEY
        self.assertEqual(self.live()[1]["stop_reason"], "out_exists")
        self.assertEqual(self.log.getvalue(), "existing log")
        self.https.assert_not_called()

    def test_key_in_valid_submission_is_redacted_without_changing_grade(self):
        self.getenv.return_value = "20.00"
        self.server(lambda model, view: ({"type": "submit", "answer": self.getenv.return_value}, 200, None))
        code, summary = self.live()
        self.assertEqual((code, summary["correct"], summary["total_tokens"]), (0, 3, None))
        self.assertNotIn(self.getenv.return_value, self.log.getvalue())
        self.assertIsNone(self.rows()[0]["events"][0]["action"]["answer"])

    def test_report_handles_empty_log_and_rejects_corruption_offline(self):
        self.exists = True
        code, summary = self.run_cli("--report", str(OUT))
        self.assertEqual((code, summary["planned"], summary["completed"], summary["incomplete"],
                          summary["request_count"], summary["request_count_unknown"]),
                         (1, None, 0, True, None, True))
        self.log.write(json.dumps({"rounds": 1, "stop_reason": [PRIVATE]}))
        self.assertEqual(self.run_cli("--report", str(OUT))[1]["stop_reason"], "invalid_log")
        self.getenv.assert_not_called()
        self.https.assert_not_called()


if __name__ == "__main__":
    unittest.main()
