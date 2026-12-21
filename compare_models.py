"""用固定的订单题小样横向对照 ModelScope 模型。"""

import argparse
import json
import os
from pathlib import Path

import order_client as client
from order_harness import parse_dataset


PROVIDER = "modelscope"
MODELS = ("Qwen/Qwen4-35B-A3B", "Qwen/Qwen3.5-35B-A3B", "deepseek-ai/DeepSeek-V4.1-Flash")
CASE_IDS = ("A", "B", "A2")
CASE_OUTCOMES = {"submitted", "budget_exhausted", "invalid_action", "invalid_submission", "invalid_model_output",
                 "output_limit"}
SERVICE_ERRORS = {"http_status", "timeout", "tls_error", "transport_error", "provider_error",
                  "invalid_response", "response_truncated", "response_too_large", "decision_error"}
STEP_FIELDS = ("step", "action", "observation", "response_model", "output_limit", "http_status", "usage", "error", "detail")
RESULT_FIELDS = ("response_models", "submitted_answer", "correct", "steps", "queries",
                 "elapsed_ns", "stop_reason", "request_count", "usage", "tokens")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, '{"kind":"error","stop_reason":"invalid_arguments"}\n')


def plan(rounds):
    schedule = [(CASE_IDS, MODELS), (CASE_IDS[::-1], MODELS[1:] + MODELS[:1])]
    return [(round_number, case_id, model)
            for round_number, (cases, models) in enumerate(schedule[:rounds], 1)
            for case_id in cases for model in models]


def record_case(dataset, case, round_number, model, rounds, key):
    *steps, result = client.run_remote_case(dataset, case, PROVIDER, model, key)
    events = [{field: step[field] for field in STEP_FIELDS if field in step} for step in steps]
    metrics = {field: result[field] for field in RESULT_FIELDS}
    if any(event.get("output_limit") is True for event in events):
        metrics["stop_reason"] = "output_limit"
        metrics["submitted_answer"] = None
        metrics["correct"] = None
    answer = metrics["submitted_answer"]
    if answer is not None and key in answer:
        metrics["submitted_answer"] = None
        for event in events:
            if event.get("action", {}).get("type") == "submit":
                event["action"] = {"type": "submit", "answer": None}
    lookups = sum(event.get("observation", {}).get("field") == "amount" for event in events)
    return {"kind": "case", "provider": PROVIDER, "rounds": rounds, "round": round_number,
            "case_id": case.id, "requested_model": model, "events": events,
            "amount_lookups": lookups, "queried_amount": lookups > 0, **metrics}


def counts(records, planned, request_count_unknown=False):
    completed = [row for row in records if row["stop_reason"] in CASE_OUTCOMES]
    submitted = [row for row in completed if row["stop_reason"] == "submitted"]
    correct = [row for row in submitted if row["correct"] is True]
    tokens = [row["tokens"] for row in records if row["request_count"]]
    known_tokens = [token for token in tokens if type(token) is int]
    recorded_total_tokens = sum(known_tokens) if known_tokens else None
    recorded_request_count = sum(row["request_count"] for row in records)
    return {"planned": planned, "recorded": len(records), "completed": len(completed),
            "correct": len(correct), "wrong": len(submitted) - len(correct),
            "not_submitted": len(completed) - len(submitted), "service_errors": len(records) - len(completed),
            "correct_without_amount": sum(not row["queried_amount"] for row in correct),
            "cases_with_amount_lookup": sum(row["queried_amount"] for row in records),
            "amount_lookups": sum(row["amount_lookups"] for row in records),
            "recorded_request_count": recorded_request_count,
            "request_count": None if request_count_unknown else recorded_request_count,
            "recorded_total_tokens": recorded_total_tokens,
            "total_tokens": recorded_total_tokens if tokens and len(known_tokens) == len(tokens)
            and not request_count_unknown else None}


def event_model_names(row):
    events = row.get("events")
    if not isinstance(events, list) or not events:
        raise ValueError
    names = []
    missing = False
    for event in events:
        if not isinstance(event, dict):
            raise ValueError
        response_model = event.get("response_model")
        if response_model is None:
            missing = True
            continue
        if type(response_model) is not str or client.MODEL_NAME.fullmatch(response_model) is None:
            raise ValueError
        names.append(response_model)
    return sorted(set(names)), missing


def response_model_info(records, requested_model):
    names = set()
    missing = not records
    inconsistent = False
    for row in records:
        row_names, row_missing = event_model_names(row)
        names.update(row_names)
        missing = missing or row_missing
        inconsistent = inconsistent or any(name != requested_model for name in row_names)
    return {
        "response_models": sorted(names),
        "response_model_missing": missing,
        "response_model_inconsistent": inconsistent,
        "response_model_consistent": None if missing else not inconsistent,
        "response_model_status": "unknown" if missing else ("inconsistent" if inconsistent else "consistent"),
    }


def summarize(records, rounds, stop_reason=None, request_count_unknown=False):
    planned_per_model = rounds * len(CASE_IDS) if rounds else None
    stats = counts(records, planned_per_model * len(MODELS) if rounds else None, request_count_unknown)
    incomplete = stats["completed"] != stats["planned"] or stop_reason is not None
    summary = {"kind": "summary", "provider": PROVIDER, "rounds": rounds, **stats, "incomplete": incomplete,
            "request_count_unknown": request_count_unknown,
            "possible_request_undercount": request_count_unknown,
            "stop_reason": stop_reason or ("log_incomplete" if incomplete else "completed"),
            "models": {}}
    for model in MODELS:
        model_records = [row for row in records if row["requested_model"] == model]
        summary["models"][model] = {
            **counts(model_records, planned_per_model, request_count_unknown),
            **response_model_info(model_records, model),
        }
    return summary


def read_report(path):
    records = []
    rounds = stop_reason = None
    schedule = []
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            row = client.json_object(line, "invalid_log")
            if index == 0:
                rounds = row.get("rounds")
                if type(rounds) is not int or rounds not in (1, 2):
                    raise ValueError
                schedule = plan(rounds)
            reason = row.get("stop_reason")
            requests, lookups, tokens = (row.get(field) for field in ("request_count", "amount_lookups", "tokens"))
            position = tuple(row.get(field) for field in ("round", "case_id", "requested_model"))
            response_models = row.get("response_models")
            try:
                event_names, _ = event_model_names(row)
            except (TypeError, ValueError):
                raise ValueError from None
            if (stop_reason or index >= len(schedule) or position != schedule[index]
                    or type(row.get("round")) is not int or type(row.get("rounds")) is not int
                    or row.get("kind") != "case" or row.get("provider") != PROVIDER or row.get("rounds") != rounds
                    or type(requests) is not int or not 1 <= requests <= client.MAX_STEPS
                    or type(lookups) is not int or not 0 <= lookups <= requests
                    or row.get("queried_amount") is not (lookups > 0)
                    or not isinstance(response_models, list)
                    or any(type(name) is not str or client.MODEL_NAME.fullmatch(name) is None for name in response_models)
                    or response_models != sorted(response_models)
                    or len(response_models) != len(set(response_models))
                    or response_models != event_names
                    or "tokens" not in row
                    or (tokens is not None and (type(tokens) is not int or not 0 <= tokens <= requests * (2**31 - 1)))
                    or not isinstance(reason, str) or reason not in CASE_OUTCOMES | SERVICE_ERRORS
                    or (reason == "submitted" and type(row.get("correct")) is not bool)):
                raise ValueError
            records.append(row)
            if reason in SERVICE_ERRORS:
                stop_reason = reason
    return summarize(records, rounds, stop_reason,
                     request_count_unknown=not records or (stop_reason is None and len(records) < len(schedule)))


def error(reason):
    print(json.dumps({"kind": "error", "stop_reason": reason}))
    return 2


def run_live(path, rounds):
    key = os.getenv(client.PROVIDERS[PROVIDER].key_variable)
    if not key:
        return error("missing_api_key")
    if not client.KEY_VALUE.fullmatch(key) or any(key in model for model in MODELS):
        return error("invalid_api_key")
    try:
        dataset = parse_dataset(Path(__file__).with_name("example.json").read_text(encoding="utf-8-sig"))
        cases = {case.id: case for case in dataset.cases}
        if not all(case_id in cases for case_id in CASE_IDS):
            return error("invalid_dataset")
    except (OSError, ValueError, RecursionError):
        return error("invalid_dataset")

    try:
        stream = path.open("x", encoding="utf-8", newline="\n")
    except FileExistsError:
        return error("out_exists")
    except (OSError, ValueError):
        return error("out_unavailable")

    records = []
    stop_reason = None
    request_count_unknown = False
    try:
        with stream:
            for round_number, case_id, model in plan(rounds):
                row = record_case(dataset, cases[case_id], round_number, model, rounds, key)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                records.append(row)
                if row["stop_reason"] in SERVICE_ERRORS:
                    stop_reason = row["stop_reason"]
                    break
    except OSError:
        stop_reason = "write_error"
        request_count_unknown = True
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        request_count_unknown = True
    summary = summarize(records, rounds, stop_reason, request_count_unknown)
    print(json.dumps(summary))
    return 2 if stop_reason == "write_error" else int(summary["incomplete"])


def main(argv=None):
    parser = Parser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="实际发请求，须指定 --out")
    mode.add_argument("--report", type=Path, help="离线汇总已有的对照 JSONL")
    parser.add_argument("--out", type=Path, help="新建 JSONL 路径")
    parser.add_argument("--rounds", type=int, choices=(1, 2), help="执行轮数（默认 2）")
    args = parser.parse_args(argv)
    if args.report is not None:
        if args.out is not None or args.rounds is not None:
            parser.error("report options")
        try:
            summary = read_report(args.report)
        except (OSError, ValueError, client.RemoteError):
            return error("invalid_log")
        print(json.dumps(summary))
        return int(summary["incomplete"])
    rounds = args.rounds or 2
    if args.live:
        if args.out is None:
            parser.error("missing out")
        return run_live(args.out, rounds)

    schedule = plan(rounds)
    print(json.dumps({"kind": "preview", "provider": PROVIDER, "rounds": rounds, "planned": len(schedule),
                      "max_requests": len(schedule) * client.MAX_STEPS, "max_output_tokens": client.MAX_TOKENS,
                      "plan": [{"round": number, "case_id": case_id, "requested_model": model}
                               for number, case_id, model in schedule]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
