"""可选的单题 HTTPS 客户端，复用离线 Harness 的动作与判分。"""

import argparse
import json
import os
import re
import ssl
from contextlib import closing
from dataclasses import dataclass
from http.client import HTTPException, HTTPSConnection, IncompleteRead
from pathlib import Path
from time import perf_counter_ns, sleep

from order_harness import parse_dataset, reject_constant, run_case


PATH = "/v1/chat/completions"
TIMEOUT_SECONDS = 15
MAX_RESPONSE_BYTES = 256 * 1024
MAX_STEPS = 3
MAX_TOKENS = 1024
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")
KEY_VALUE = re.compile(r"[!-~]+")
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
SYSTEM_PROMPT = (
    "根据当前视图，从 operations 中选择一个动作。只返回表示该动作的单个 JSON 对象，"
    "不要添加解释、代码围栏或其他文本。"
)


@dataclass(frozen=True)
class Provider:
    host: str
    default_model: str
    key_variable: str


PROVIDERS = {
    "modelscope": Provider("api-inference.modelscope.cn", "Qwen/Qwen4-35B-A3B", "MODELSCOPE_API_TOKEN"),
    "beichen": Provider("api.beichenapi.com", "qwen4-35b-a3b", "MODA_API_KEY"),
}


class RemoteError(Exception):
    """仅携带代码定义的错误类型。"""


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def json_object(text, error_type):
    try:
        result = json.loads(text, object_pairs_hook=unique_keys, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        raise RemoteError(error_type) from None
    if not isinstance(result, dict):
        raise RemoteError(error_type)
    return result


def response_body(response):
    content_length = response.getheader("Content-Length")
    size = None
    if content_length is not None:
        content_length = content_length.strip()
        if not re.fullmatch(r"[0-9]+", content_length):
            raise RemoteError("invalid_response")
        digits = content_length.lstrip("0") or "0"
        if len(digits) > len(str(MAX_RESPONSE_BYTES)) or int(digits) > MAX_RESPONSE_BYTES:
            raise RemoteError("response_too_large")
        size = int(digits)
    body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise RemoteError("response_too_large")
    if size is not None and len(body) != size:
        raise RemoteError("response_truncated")
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError:
        raise RemoteError("invalid_response") from None


def read_usage(payload):
    reported = payload.get("usage")
    if not isinstance(reported, dict):
        return dict.fromkeys(USAGE_FIELDS)
    usage = {}
    for field in USAGE_FIELDS:
        value = reported.get(field)
        usage[field] = value if type(value) is int and 0 <= value <= 2**31 - 1 else None
    return usage


class RemoteDecision:
    def __init__(self, provider, model, key):
        self.host = PROVIDERS[provider].host
        self.model = model
        self.key = key
        self.max_tokens = MAX_TOKENS
        self.attempts = []

    def __call__(self, view):
        attempt = {
            "requested_model": self.model,
            "response_model": None,
            "http_status": None,
            "usage": dict.fromkeys(USAGE_FIELDS),
            "http_requests": 0,
        }
        self.attempts.append(attempt)
        try:
            return self.request_action(view, attempt)
        except RemoteError as exc:
            attempt["error"] = exc.args[0]
            raise

    def request_action(self, view, attempt):
        body = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(view, ensure_ascii=False)},
            ],
            "max_tokens": self.max_tokens,
            "stream": False,
        }).encode("utf-8")
        try:
            for retry in range(3):
                with closing(HTTPSConnection(self.host, timeout=TIMEOUT_SECONDS)) as connection:
                    attempt["http_requests"] += 1
                    connection.request("POST", PATH, body=body, headers={
                        "Authorization": f"Bearer {self.key}",
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                    })
                    response = connection.getresponse()
                    attempt["http_status"] = response.status
                    if response.status == 200:
                        payload = json_object(response_body(response), "invalid_response")
                        break
                    if response.status != 429 or retry == 2:
                        raise RemoteError("http_status")
                sleep(0.2 * (retry + 1))
        except TimeoutError:
            raise RemoteError("timeout") from None
        except IncompleteRead:
            raise RemoteError("response_truncated") from None
        except ssl.SSLError:
            raise RemoteError("tls_error") from None
        except (HTTPException, OSError):
            raise RemoteError("transport_error") from None

        response_model = payload.get("model")
        if isinstance(response_model, str) and MODEL_NAME.fullmatch(response_model) and self.key not in response_model:
            attempt["response_model"] = response_model
        attempt["usage"] = read_usage(payload)
        if payload.get("error") is not None:
            raise RemoteError("provider_error")

        choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise RemoteError("invalid_response")
        choice = choices[0]
        if choice.get("finish_reason") == "length":
            attempt["output_limit"] = True
            raise RemoteError("response_truncated")
        message = choice.get("message")
        if choice.get("finish_reason") != "stop" or not isinstance(message, dict):
            raise RemoteError("invalid_response")
        content = message.get("content")
        if not isinstance(content, str) or message.get("tool_calls") or message.get("function_call"):
            raise RemoteError("invalid_model_output")
        return json_object(content, "invalid_model_output")


def summarize_usage(attempts):
    summary = {}
    for field in USAGE_FIELDS:
        counts = [attempt["usage"][field] for attempt in attempts]
        summary[field] = sum(counts) if counts and all(count is not None for count in counts) else None
    return summary


def run_remote_case(dataset, case, provider, model, key):
    decide = RemoteDecision(provider, model, key)
    events = run_case(dataset.task, dataset.columns, case, decide, MAX_STEPS)
    for step, attempt in zip(events[:-1], decide.attempts, strict=True):
        if "error" in step:
            # Harness 的原动作供本地调试。真实客户端只输出通过校验的动作。
            step.pop("action", None)
        if "error" in attempt:
            step.pop("exception", None)
        yield {**step, **attempt, "provider": provider, "simulation": False}

    result = events[-1]
    if result["stop_reason"] != "submitted":
        result["submitted_answer"] = None
    if "error" in decide.attempts[-1]:
        result["stop_reason"] = decide.attempts[-1]["error"]
    usage = summarize_usage(decide.attempts)
    yield {
        **result,
        "simulation": False,
        "provider": provider,
        "requested_model": model,
        "response_models": sorted({a["response_model"] for a in decide.attempts if a["response_model"] is not None}),
        "request_count": len(decide.attempts),
        "usage": usage,
        "tokens": usage["total_tokens"],
    }


def configuration_error(start, reason, provider, case_id=None, model=None):
    print(json.dumps({
        "kind": "result", "simulation": False, "case_id": case_id, "provider": provider,
        "requested_model": model, "response_models": [], "request_count": 0,
        "stop_reason": reason, "correct": None, "submitted_answer": None,
        "steps": 0, "queries": 0, "elapsed_ns": perf_counter_ns() - start,
        "usage": dict.fromkeys(USAGE_FIELDS), "tokens": None, "cost": None,
    }))
    return 2


def main(argv=None):
    start = perf_counter_ns()
    parser = argparse.ArgumentParser(description="通过 HTTPS 只运行一道订单题")
    parser.add_argument("--case", required=True, help="题库中唯一的题号")
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("example.json"), help="题库 JSON")
    parser.add_argument("--provider", choices=PROVIDERS, default="modelscope", help="推理渠道（默认 modelscope）")
    parser.add_argument("--model", help="覆盖所选渠道的默认模型")
    args = parser.parse_args(argv)
    provider = PROVIDERS[args.provider]
    model = provider.default_model if args.model is None else args.model
    if not MODEL_NAME.fullmatch(model):
        return configuration_error(start, "invalid_model", args.provider)
    try:
        dataset = parse_dataset(args.input.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return configuration_error(start, "invalid_dataset", args.provider)
    case = next((case for case in dataset.cases if case.id == args.case), None)
    if case is None:
        return configuration_error(start, "case_not_found", args.provider)

    key = os.getenv(provider.key_variable)
    if not key:
        return configuration_error(start, "missing_api_key", args.provider, case.id, model)
    if not KEY_VALUE.fullmatch(key):
        return configuration_error(start, "invalid_api_key", args.provider, case.id)
    if key in model:
        return configuration_error(start, "invalid_model", args.provider, case.id)

    for event in run_remote_case(dataset, case, args.provider, model, key):
        print(json.dumps(event))
    return 0 if event["correct"] is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
