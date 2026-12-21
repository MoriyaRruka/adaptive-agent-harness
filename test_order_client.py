import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import Mock, call, patch

import order_client as client
import order_harness as harness
from order_harness import OPERATIONS, parse_dataset


ROOT = Path(__file__).resolve().parent
FAKE_MODELSCOPE_TOKEN = "fake-modelscope-token"
FAKE_BEICHEN_KEY = "fake-beichen-key"
PRIVATE_TEXT = "private response text"
USAGE = {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}


def envelope(action, **fields):
    content = action if isinstance(action, str) else json.dumps(action)
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": content, "reasoning_content": PRIVATE_TEXT}}],
        **fields,
    }


class ClientTests(unittest.TestCase):
    def setUp(self):
        # 连实际环境变量读取也替换，测试只使用本文件里的假值。
        self.fake_credentials = {"MODELSCOPE_API_TOKEN": FAKE_MODELSCOPE_TOKEN, "MODA_API_KEY": FAKE_BEICHEN_KEY}
        self.getenv = self.enterContext(patch("order_client.os.getenv", side_effect=self.fake_credentials.get))
        self.https = self.enterContext(patch("order_client.HTTPSConnection"))
        self.dataset = parse_dataset((ROOT / "example.json").read_text(encoding="utf-8"))

    def connection(self, payload=None, *, status=200, length=None, read_error=None):
        connection = Mock()
        response = connection.getresponse.return_value
        response.status = status
        response.getheader.return_value = length
        response.read.return_value = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        response.read.side_effect = read_error
        return connection

    def run_client(self, *connections, args=("--case", "A")):
        self.https.reset_mock()
        self.https.side_effect = connections
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = client.main(list(args))
        output = stdout.getvalue()
        self.assertNotIn(PRIVATE_TEXT, output)
        self.assertNotIn(FAKE_MODELSCOPE_TOKEN, output)
        self.assertNotIn(FAKE_BEICHEN_KEY, output)
        return code, [json.loads(line) for line in output.splitlines()]

    def test_lookup_then_submit_sends_only_current_view_and_collects_usage(self):
        case = self.dataset.cases[-1]
        actions = [{"type": "lookup", "field": "amount"}, {"type": "lookup", "field": "status"},
                   {"type": "submit", "answer": "13.25"}]
        connections = [self.connection(envelope(action, model="provider/model-35b", usage=USAGE)) for action in actions]
        code, events = self.run_client(*connections, args=("--case", "A2", "--model", "vendor/replacement"))

        observations = [{}, {"amount": case.schema["amount"]}, case.schema]
        self.assertEqual(self.https.call_args_list, [call("api-inference.modelscope.cn", timeout=15)] * 3)
        for connection, event, action, seen in zip(connections, events[:-1], actions, observations, strict=True):
            self.assertEqual(connection.request.call_args.args, ("POST", "/v1/chat/completions"))
            kwargs = connection.request.call_args.kwargs
            self.assertEqual(kwargs["headers"]["Authorization"], f"Bearer {FAKE_MODELSCOPE_TOKEN}")
            request = json.loads(kwargs["body"])
            system, user = request["messages"]
            self.assertEqual(system, {"role": "system", "content": client.SYSTEM_PROMPT})
            self.assertEqual(user["role"], "user")
            self.assertEqual(json.loads(user["content"]), {
                "task": self.dataset.task, "columns": self.dataset.columns, "rows": case.rows,
                "operations": OPERATIONS, "observations": seen,
            })
            self.assertEqual(set(request), {"model", "messages", "max_tokens", "stream"})
            self.assertEqual(request["model"], "vendor/replacement")
            self.assertEqual(request["max_tokens"], 1024)
            self.assertIs(request["stream"], False)
            self.assertEqual(event["action"], action)
            self.assertEqual(event["usage"], USAGE)
            self.assertEqual(event["response_model"], "provider/model-35b")
            self.assertEqual(event["http_status"], 200)
            connection.close.assert_called_once_with()

        result = events[-1]
        self.assertEqual(code, 0)
        self.assertTrue(all(event["simulation"] is False for event in events))
        self.assertTrue(all(event["provider"] == "modelscope" for event in events))
        self.assertEqual((result["request_count"], result["steps"], result["queries"]), (3, 3, 2))
        self.assertEqual(result["response_models"], ["provider/model-35b"])
        self.assertEqual(result["usage"], {field: value * 3 for field, value in USAGE.items()})
        self.assertEqual(result["tokens"], 48)
        self.assertIsNone(result["cost"])
        self.assertGreaterEqual(result["elapsed_ns"], 0)
        self.assertIs(result["correct"], True)
        self.getenv.assert_called_once_with("MODELSCOPE_API_TOKEN")

    def test_direct_correct_and_wrong_submission_stop_after_one_request(self):
        for answer, correct in [("20.00", True), ("2000.00", False)]:
            with self.subTest(answer=answer):
                connection = self.connection(envelope({"type": "submit", "answer": answer}))
                code, (step, result) = self.run_client(connection)
                self.https.assert_called_once()
                self.assertEqual(code, 0 if correct else 1)
                self.assertEqual(result["stop_reason"], "submitted")
                self.assertEqual(result["queries"], 0)
                self.assertEqual(result["submitted_answer"], answer)
                self.assertIs(result["correct"], correct)
                self.assertEqual(step["requested_model"], "Qwen/Qwen4-35B-A3B")
                self.assertIsNone(result["tokens"])

    def test_explicit_beichen_uses_only_its_key_and_never_follows_redirect(self):
        args = ("--case", "A", "--provider", "beichen")
        connection = self.connection(envelope({"type": "submit", "answer": "20.00"}))
        code, (step, result) = self.run_client(connection, args=args)
        self.assertEqual(code, 0)
        self.https.assert_called_once_with("api.beichenapi.com", timeout=15)
        self.getenv.assert_called_once_with("MODA_API_KEY")
        kwargs = connection.request.call_args.kwargs
        self.assertEqual(connection.request.call_args.args, ("POST", "/v1/chat/completions"))
        self.assertEqual(kwargs["headers"]["Authorization"], f"Bearer {FAKE_BEICHEN_KEY}")
        self.assertEqual(json.loads(kwargs["body"])["model"], "qwen4-35b-a3b")
        self.assertEqual((step["provider"], result["provider"]), ("beichen", "beichen"))

        self.getenv.reset_mock()
        redirect = self.connection(status=302)
        redirect.getresponse.return_value.getheader.return_value = "https://api-inference.modelscope.cn/"
        code, (step, result) = self.run_client(redirect, args=args)
        self.assertEqual((code, step["http_status"], result["request_count"]), (1, 302, 1))
        self.assertEqual(result["stop_reason"], "http_status")
        redirect.getresponse.return_value.getheader.assert_not_called()
        self.https.assert_called_once_with("api.beichenapi.com", timeout=15)
        self.getenv.assert_called_once_with("MODA_API_KEY")

    def test_preflight_does_not_open_connection(self):
        code, (result,) = self.run_client(args=("--case", "missing"))
        self.assertEqual((code, result["stop_reason"], result["request_count"]), (2, "case_not_found", 0))
        self.getenv.assert_not_called()
        self.https.assert_not_called()

        for provider, key_variable in [("modelscope", "MODELSCOPE_API_TOKEN"), ("beichen", "MODA_API_KEY")]:
            with self.subTest(provider=provider):
                key = self.fake_credentials.pop(key_variable)
                self.getenv.reset_mock()
                code, (result,) = self.run_client(args=("--case", "A", "--provider", provider))
                self.assertEqual((code, result["stop_reason"], result["request_count"]), (2, "missing_api_key", 0))
                self.assertEqual(result["provider"], provider)
                self.getenv.assert_called_once_with(key_variable)
                self.https.assert_not_called()
                self.fake_credentials[key_variable] = key

    def test_unlisted_provider_is_rejected_before_key_lookup(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            client.main(["--case", "A", "--provider", "other"])
        self.assertEqual(raised.exception.code, 2)
        self.getenv.assert_not_called()
        self.https.assert_not_called()

    def test_extreme_decimal_exponent_is_a_safe_input_error_in_both_clis(self):
        source = (ROOT / "example.json").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "extreme-exponent.json"
            path.write_text(source.replace("1200", "1e99999999999999999999", 1), encoding="utf-8")
            with self.subTest(cli="offline"):
                stderr = io.StringIO()
                with patch("order_harness.sys.argv", ["order_harness.py", "--input", str(path)]), redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as raised:
                        harness.main()
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("指数超出可解析范围", stderr.getvalue())
                self.assertNotIn("Traceback", stderr.getvalue())
            with self.subTest(cli="remote"):
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    code, (result,) = self.run_client(args=("--case", "A", "--input", str(path)))
                self.assertEqual((code, result["stop_reason"], result["request_count"]), (2, "invalid_dataset", 0))
                self.assertEqual(stderr.getvalue(), "")
                self.https.assert_not_called()
                self.getenv.assert_not_called()

    def test_budget_and_partial_usage(self):
        action = {"type": "lookup", "field": "status"}
        connections = [self.connection(envelope(action, usage=USAGE)),
                       self.connection(envelope(action, usage={"prompt_tokens": 0, "completion_tokens": True,
                                                               "total_tokens": PRIVATE_TEXT}, model=FAKE_MODELSCOPE_TOKEN)),
                       self.connection(envelope(action, usage=USAGE, model=PRIVATE_TEXT))]
        code, events = self.run_client(*connections)
        self.assertEqual(events[1]["usage"], {"prompt_tokens": 0, "completion_tokens": None, "total_tokens": None})
        self.assertIsNone(events[1]["response_model"])
        self.assertIsNone(events[2]["response_model"])
        result = events[-1]
        self.assertEqual((code, result["stop_reason"], result["request_count"]), (1, "budget_exhausted", 3))
        self.assertEqual(result["usage"], {"prompt_tokens": 24, "completion_tokens": None, "total_tokens": None})
        self.assertIsNone(result["tokens"])
        self.assertIsNone(result["correct"])

    def test_service_errors_do_not_expose_body_or_retry(self):
        for status in (302, 401, 503):
            with self.subTest(status=status):
                connection = self.connection({"error": PRIVATE_TEXT}, status=status)
                code, (step, result) = self.run_client(connection)
                self.assertEqual((code, step["http_status"], result["stop_reason"]), (1, status, "http_status"))
                self.assertIsNone(result["correct"])
                connection.getresponse.return_value.read.assert_not_called()
                connection.close.assert_called_once_with()
                self.https.assert_called_once()
        code, (step, result) = self.run_client(self.connection({"error": {"message": PRIVATE_TEXT}}))
        self.assertEqual((code, step["error"], result["stop_reason"]), (1, "provider_error", "provider_error"))

    def test_timeout_truncation_and_size_limit(self):
        answer = envelope({"type": "submit", "answer": "20.00"})
        truncated = envelope({"type": "submit", "answer": "20.00"})
        truncated["choices"][0]["finish_reason"] = "length"
        timeout = self.connection()
        timeout.getresponse.side_effect = TimeoutError(PRIVATE_TEXT)
        large = self.connection(length=str(client.MAX_RESPONSE_BYTES + 1))
        scenarios = [(timeout, "timeout"),
                     (self.connection(read_error=IncompleteRead(PRIVATE_TEXT.encode())), "response_truncated"),
                     (self.connection(answer, length="1000"), "response_truncated"),
                     (self.connection(truncated), "response_truncated"),
                     (large, "response_too_large"),
                     (self.connection(b"x" * (client.MAX_RESPONSE_BYTES + 1)), "response_too_large")]
        for connection, reason in scenarios:
            with self.subTest(reason=reason):
                code, (step, result) = self.run_client(connection)
                self.assertEqual((code, step["error"], result["stop_reason"]), (1, reason, reason))
                self.assertIsNone(result["correct"])
                self.https.assert_called_once()
                connection.close.assert_called_once_with()
        large.getresponse.return_value.read.assert_not_called()

    def test_response_requires_unique_json_objects_and_valid_actions(self):
        good = '{"type":"submit","answer":"20.00"}'
        scenarios = [
            (b'{"choices":[],"choices":[]}', "invalid_response"),
            (b'{"choices":', "invalid_response"),
            (b'{} {}', "invalid_response"),
            (envelope(good + " " + PRIVATE_TEXT), "invalid_model_output"),
            (envelope('{"type":"submit","answer":"20.00","answer":"20.00"}'), "invalid_model_output"),
            (envelope('```json\n' + good + '\n```'), "invalid_model_output"),
            (envelope('[]'), "invalid_model_output"),
            (envelope({"type": "lookup", "field": PRIVATE_TEXT}), "invalid_action"),
            (envelope({"type": "submit", "answer": "20.00", "extra": PRIVATE_TEXT}), "invalid_action"),
            (envelope({"type": "submit", "answer": PRIVATE_TEXT}), "invalid_submission"),
        ]
        tool_call = envelope(good)
        tool_call["choices"][0]["message"]["tool_calls"] = [{"id": PRIVATE_TEXT}]
        scenarios.append((tool_call, "invalid_model_output"))
        for payload, reason in scenarios:
            with self.subTest(reason=reason):
                code, (step, result) = self.run_client(self.connection(payload))
                self.assertEqual((code, step["error"], result["stop_reason"]), (1, reason, reason))
                self.assertNotIn("action", step)
                self.assertIsNone(result["submitted_answer"])
                self.assertIsNot(result["correct"], True)
                self.https.assert_called_once()


if __name__ == "__main__":
    unittest.main()
