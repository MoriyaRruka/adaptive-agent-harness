"""M06 单轮经验卡对照。默认只输出离线计划，live 必须显式启用。"""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns, sleep

from compare_memory import (Decision as BaseDecision, Card, card_marker,
                            echoes_amount, safe_submission)
import order_client
from order_client import KEY_VALUE, RemoteError
from order_harness import ANSWER, Case, Dataset, grade, parse_dataset


MODEL = "Qwen/Qwen4-35B-A3B"
PROVIDER = "modelscope"
KEY_VARIABLE = "MODELSCOPE_API_TOKEN"
DATASET = Path(__file__).with_name("m06_cases.json")
GROUPS = ("no_memory", "fixed", "revisable")
SEED_ID = "seed"
CASE_IDS = ("yuan-a", "yuan-b", "fen")
SERVICE_ERRORS = {"http_status", "timeout", "transport_error", "tls_error", "provider_error",
                  "invalid_response", "response_too_large", "response_truncated",
                  "invalid_model_output", "output_limit"}
LIVE_TIMEOUT_SECONDS = 60
LIVE_PACING_SECONDS = 1.5
LIVE_429_BACKOFFS = (3.0, 6.0, 10.0, 15.0)
MAX_CARD_CHARS = 160
MAX_COMPLETION_TOKENS = 4096
CARD_SHAPE = {"condition": "<适用条件，单行最多160字>", "tip": "<建议，单行最多160字>"}
REASONS = ("supported", "conflict", "insufficient", "other")
REVIEW_TERMINAL_TYPES = {"write", "keep", "revise", "question", "disable", "skip"}
_LIVE_MODE = False


class Decision(BaseDecision):
    def __call__(self, view):
        if _LIVE_MODE:
            sleep(LIVE_PACING_SECONDS)
        carried_requests = 0
        for backoff in (*LIVE_429_BACKOFFS, None):
            try:
                result = super().__call__(view)
                if carried_requests and self.attempts:
                    self.attempts[-1]["http_requests"] += carried_requests
                return result
            except RemoteError as exc:
                last = self.attempts[-1] if self.attempts else {}
                if carried_requests and last:
                    last["http_requests"] += carried_requests
                if not _LIVE_MODE or exc.args[0] != "http_status" or last.get("http_status") != 429 or backoff is None:
                    raise
                carried_requests = last.get("http_requests", 0)
                self.attempts.pop()
                sleep(backoff)


def parse_m06_card(value, key, evidence):
    if not isinstance(value, dict) or value.keys() != CARD_SHAPE.keys():
        return None, "invalid_review"
    cleaned = {}
    for name, raw in value.items():
        if not isinstance(raw, str):
            return None, "invalid_review"
        text = " ".join(raw.split())
        if not (1 <= len(text) <= MAX_CARD_CHARS and text.isprintable() and key not in text):
            return None, "invalid_review"
        cleaned[name] = text
    if echoes_amount(cleaned, evidence):
        return None, "card_amount_echo"
    return Card(**cleaned), None


def apply_review(action, card, key, evidence):
    operation = action.get("type")
    if card is None:
        if action == {"type": "skip"}:
            return None, "skip", None
        if operation == "write" and action.keys() == {"type", "card"}:
            created, error = parse_m06_card(action["card"], key, evidence)
            return created, error or "write", None
    elif action.get("reason") in REASONS:
        cause = action["reason"]
        if operation == "revise" and action.keys() == {"type", "card", "reason"}:
            edited, error = parse_m06_card(action["card"], key, evidence)
            if error:
                return card, error, None
            return replace(edited, version=card.version + 1), "revise", cause
        if operation in ("keep", "question", "disable") and action.keys() == {"type", "reason"}:
            state = {"keep": card.state, "question": "uncertain", "disable": "disabled"}[operation]
            updated = replace(card, version=card.version + 1, state=state) if state != card.state else card
            return updated, operation, cause
    return card, "invalid_review", None


def load_dataset(source):
    raw = json.loads(source, parse_float=str)
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list):
        raise ValueError("invalid_m06_dataset")
    columns = raw.get("columns")
    if columns != ["status", "amount", "freight", "points", "tax_rate"]:
        raise ValueError("invalid_m06_columns")
    reduced = {"task": raw.get("task"), "columns": ["status", "amount"], "cases": []}
    for entry in raw.get("cases", []):
        if not isinstance(entry, dict) or set(entry) != {"id", "rows", "schema"}:
            raise ValueError("invalid_m06_case")
        schema = entry["schema"]
        if not isinstance(schema, dict) or set(schema) != set(columns):
            raise ValueError("invalid_m06_schema")
        rows = entry["rows"]
        if not isinstance(rows, list) or any(not isinstance(row, list) for row in rows):
            raise ValueError("invalid_m06_rows")
        reduced["cases"].append({"id": entry["id"], "rows": [row[:2] for row in rows],
                                 "schema": {"status": schema["status"], "amount": schema["amount"]}})
    base = parse_dataset(json.dumps(reduced, ensure_ascii=False))
    cases = []
    for original, parsed in zip(raw["cases"], base.cases, strict=True):
        rows = original["rows"]
        for row in rows:
            if (not isinstance(row, list) or len(row) != len(columns)
                    or any(type(value) not in (str, int) for value in row[2:])):
                raise ValueError("invalid_m06_row")
        cases.append(Case(parsed.id, rows, original["schema"], parsed.paid_status, parsed.unit))
    return Dataset(base.task, columns, cases)


def view_for_answer(dataset, case, observations, actions, card, remaining):
    operations = [{"type": "submit", "answer": "<两位小数的元金额字符串>"}]
    if remaining:
        operations.insert(0, {"type": "lookup", "field": "<列名>"})
    view = {
        "task": dataset.task,
        "rows": case.rows,
        "columns": dataset.columns,
        "observations": dict(observations),
        "remaining_steps": remaining,
        "actions_taken": list(actions),
        "operations": operations,
        "tool_help": "lookup 按列名返回当前表中该列的字段说明。",
    }
    if card is not None and card.state != "disabled":
        view["optional_reference"] = {"guidance": "仅在适用时参考，可以忽略。", **card.reference()}
    return view


def answer_case(dataset, case, card, key):
    remote = Decision(PROVIDER, MODEL, key)
    remote.max_tokens = MAX_COMPLETION_TOKENS
    observations = {}
    actions = []
    start = perf_counter_ns()
    answer = None
    correct = None
    reason = "budget_exhausted"
    evidence_actions = []
    for step_number in range(1, 3):
        view = view_for_answer(dataset, case, observations, actions, card, 2 - step_number)
        try:
            action = remote(view)
        except RemoteError as exc:
            reason = exc.args[0]
            break
        try:
            safe_action = json.loads(json.dumps(action, allow_nan=False))
        except (TypeError, ValueError, OverflowError, RecursionError):
            reason = "invalid_action"
            actions.append({"step": step_number, "error": reason})
            evidence_actions.append({"type": "invalid"})
            break
        if (isinstance(action, dict) and action.keys() == {"type", "field"}
                and action.get("type") == "lookup"):
            field = action["field"]
            if step_number == 2 or not isinstance(field, str) or field not in dataset.columns or field in observations:
                reason = "invalid_action"
                actions.append({"step": step_number, "type": "lookup", "error": reason})
                evidence_actions.append({"type": "invalid"})
                break
            observations[field] = case.schema.get(field, "此列没有可用字段说明")
            actions.append({"step": step_number, "action": safe_action,
                            "observation": {"field": field, "description": observations[field]}})
            evidence_actions.append({"type": "lookup", "field": field})
        elif isinstance(action, dict) and action.keys() == {"type", "answer"} and action.get("type") == "submit":
            answer, redacted = safe_submission(action["answer"], key)
            actions.append({"step": step_number, "action": {"type": "submit", "answer": answer},
                            "submission_redacted": redacted})
            evidence_action = {"type": "submit"}
            if answer is not None:
                evidence_action["answer"] = answer
            evidence_actions.append(evidence_action)
            if answer is not None and isinstance(answer, str) and ANSWER.fullmatch(answer):
                correct = grade(dataset.columns, case, answer)
                reason = "submitted"
            else:
                correct = False
                reason = "invalid_submission"
            break
        else:
            reason = "invalid_action"
            action_type = action.get("type") if isinstance(action, dict) else None
            if not isinstance(action_type, str) or action_type not in {"lookup", "submit"}:
                action_type = "invalid"
            actions.append({"step": step_number, "type": action_type, "error": reason})
            evidence_actions.append({"type": "invalid"})
            break
    else:
        redacted = False
    if answer is not None:
        answer, redacted = safe_submission(answer, key)
    event = {
        "kind": "answer", "case_id": case.id, "correct": correct,
        "submitted_answer": answer, "submission_redacted": bool(answer is None and correct is False),
        "actions": actions, "observations": observations,
        "steps": len(actions), "card": card_marker(card), "stop_reason": reason,
        "elapsed_ns": perf_counter_ns() - start, "attempts": remote.attempts,
    }
    evidence = {"task": dataset.task, "rows": case.rows, "columns": dataset.columns,
                "observations": dict(observations), "actions": evidence_actions, "correct": correct}
    return event, evidence


def review_view(evidence, card, remaining, actions):
    if card is None:
        terminal_operations = [{"type": "write", "card": CARD_SHAPE}, {"type": "skip"}]
    else:
        reason = "<supported|conflict|insufficient|other>"
        terminal_operations = [{"type": "keep", "reason": reason},
                               {"type": "revise", "card": CARD_SHAPE, "reason": reason},
                               {"type": "question", "reason": reason},
                               {"type": "disable", "reason": reason},
                               {"type": "skip"}]
    operations = ([{"type": "lookup", "field": "<列名>"}] if remaining else [])
    operations.extend(terminal_operations)
    public_evidence = {name: evidence[name] for name in
                       ("task", "rows", "columns", "observations", "actions", "correct")}
    return {"task": "根据本题公开资料、自己采取的动作、已查说明和判分结果自主复盘。"
                    "可查尚未看过的列，也可提前结束。最后一步只能处理经验卡。不得重答。",
            "current_experience": public_evidence,
            "current_card": None if card is None else {**card.content(), "state": card.state},
            "remaining_steps": remaining, "review_actions": list(actions), "operations": operations,
            "tool_help": "lookup 按列名返回当前表中该列的字段说明。"}


def review_case(evidence, card, key):
    remote = Decision(PROVIDER, MODEL, key)
    remote.max_tokens = MAX_COMPLETION_TOKENS
    observations = dict(evidence["observations"])
    actions = []
    initial_card = card
    start = perf_counter_ns()
    outcome = "budget_exhausted"
    accepted = False
    for step_number in range(1, 4):
        review_evidence = {**evidence, "observations": dict(observations)}
        view = review_view(review_evidence, card, 3 - step_number, actions)
        try:
            action = remote(view)
        except RemoteError as exc:
            outcome = exc.args[0]
            break
        try:
            safe_action = json.loads(json.dumps(action, allow_nan=False))
        except (TypeError, ValueError, OverflowError, RecursionError):
            actions.append({"step": step_number, "error": "invalid_review"})
            outcome = "invalid_review"
            continue
        if isinstance(action, dict) and action.keys() == {"type", "field"} and action.get("type") == "lookup":
            field = action["field"]
            if step_number == 3 or not isinstance(field, str) or field not in evidence["columns"] or field in observations:
                actions.append({"step": step_number, "type": "lookup", "error": "invalid_review"})
                outcome = "invalid_review"
                continue
            schema = evidence["schema"]
            observations[field] = schema[field]
            actions.append({"step": step_number, "action": safe_action,
                            "observation": {"field": field, "description": observations[field]}})
            continue
        action_type = action.get("type") if isinstance(action, dict) else None
        if not isinstance(action_type, str) or action_type not in REVIEW_TERMINAL_TYPES:
            actions.append({"step": step_number, "type": "invalid", "error": "invalid_review"})
            outcome = "invalid_review"
            continue
        if card is not None and action == {"type": "skip"}:
            updated, outcome = card, "skip"
        else:
            updated, outcome, _cause = apply_review(
                action, card, key, {**evidence, "observations": observations})
        accepted = outcome not in {"invalid_review", "card_amount_echo"}
        step_record = {"step": step_number, "type": action_type, "outcome": outcome}
        if not accepted:
            step_record["error"] = outcome
        actions.append(step_record)
        if not accepted and step_number < 3:
            continue
        if accepted:
            card = updated
        break
    event = {"kind": "review", "case_id": evidence["case_id"], "before": card_marker(initial_card),
             "after": card_marker(card), "actions": actions, "stop_reason": outcome,
             "elapsed_ns": perf_counter_ns() - start, "attempts": remote.attempts}
    if accepted and card is not None:
        event["accepted_card"] = card.content()
    return event, card


def run(dataset, key, emit):
    by_id = {case.id: case for case in dataset.cases}
    outcomes = {group: [] for group in GROUPS}

    def summary(cards, stop_reason):
        return {"kind": "summary", "provider": PROVIDER, "requested_model": MODEL,
                "groups": outcomes, "stop_reason": stop_reason,
                "incomplete": stop_reason != "finished",
                "final_cards": {name: card_marker(card) for name, card in cards.items()}}

    seed_event, seed_evidence = answer_case(dataset, by_id[SEED_ID], None, key)
    emit({**seed_event, "group": "seed"})
    if seed_event["stop_reason"] in SERVICE_ERRORS:
        return summary({}, seed_event["stop_reason"])
    if type(seed_event["correct"]) is not bool:
        return summary({}, seed_event["stop_reason"])
    seed_evidence.update(case_id=SEED_ID, schema=by_id[SEED_ID].schema)
    review_event, initial_card = review_case(seed_evidence, None, key)
    emit({**review_event, "group": "seed"})
    cards = {"fixed": initial_card, "revisable": initial_card}
    if review_event["stop_reason"] in SERVICE_ERRORS:
        return summary(cards, review_event["stop_reason"])
    for case_id in CASE_IDS:
        case = by_id[case_id]
        for group in GROUPS:
            card = cards.get(group)
            event, evidence = answer_case(dataset, case, card, key)
            emit({**event, "group": group})
            if event["stop_reason"] in SERVICE_ERRORS:
                return summary(cards, event["stop_reason"])
            if type(event["correct"]) is not bool:
                return summary(cards, event["stop_reason"])
            outcomes[group].append(event["correct"])
            if group == "revisable":
                evidence.update(case_id=case_id, schema=case.schema)
                review_event, cards[group] = review_case(evidence, card, key)
                emit({**review_event, "group": group})
                if review_event["stop_reason"] in SERVICE_ERRORS:
                    return summary(cards, review_event["stop_reason"])
    return summary(cards, "finished")


class Parser(argparse.ArgumentParser):
    def error(self, _message):
        raise ValueError("invalid_arguments")


def output(record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def main(argv=None):
    parser = Parser(description="M06 单轮订单经验卡实验", allow_abbrev=False)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--out", type=Path)
    try:
        args = parser.parse_args(argv)
        dataset = load_dataset(DATASET.read_text(encoding="utf-8"))
        if {case.id for case in dataset.cases} != {SEED_ID, *CASE_IDS}:
            raise ValueError
    except (ValueError, OSError):
        output({"kind": "configuration_error", "stop_reason": "invalid_configuration"})
        return 2
    plan = {"kind": "plan", "provider": PROVIDER, "requested_model": MODEL,
            "groups": GROUPS, "cases": (SEED_ID, *CASE_IDS), "live": args.live}
    if not args.live:
        output(plan)
        return 0
    if args.out is None:
        output({"kind": "configuration_error", "stop_reason": "missing_output"})
        return 2
    key = os.getenv(KEY_VARIABLE)
    if not key or not KEY_VALUE.fullmatch(key) or key in MODEL:
        output({"kind": "configuration_error", "stop_reason": "invalid_api_key"})
        return 2
    global _LIVE_MODE
    try:
        previous_timeout = order_client.TIMEOUT_SECONDS
        order_client.TIMEOUT_SECONDS = max(previous_timeout, LIVE_TIMEOUT_SECONDS)
        _LIVE_MODE = True
        try:
            with args.out.open("x", encoding="utf-8") as log:
                def emit(event):
                    log.write(json.dumps(event, ensure_ascii=False) + "\n")
                    log.flush()
                emit(plan)
                summary = run(dataset, key, emit)
                emit(summary)
        finally:
            _LIVE_MODE = False
            order_client.TIMEOUT_SECONDS = previous_timeout
    except FileExistsError:
        output({"kind": "configuration_error", "stop_reason": "output_exists"})
        return 2
    except OSError:
        output({"kind": "configuration_error", "stop_reason": "output_error"})
        return 2
    output(summary)
    return 0 if summary.get("stop_reason") == "finished" else 1


if __name__ == "__main__":
    raise SystemExit(main())
