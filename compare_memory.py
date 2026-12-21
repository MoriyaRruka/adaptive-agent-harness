"""固定的小规模订单记忆对照，默认只预览计划。"""

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import perf_counter_ns
from unicodedata import normalize

from order_client import (KEY_VALUE, MAX_STEPS, RemoteDecision, RemoteError,
                          summarize_usage)
from order_harness import parse_dataset, run_case


PROVIDER = "modelscope"
MODEL = "Qwen/Qwen4-35B-A3B"
KEY_VARIABLE = "MODELSCOPE_API_TOKEN"
DATASET = Path(__file__).with_name("memory_cases.json")
GROUPS = ("no_memory", "fixed", "revisable")
PLANS = (
    ("seed-1", ("holdout-a", "holdout-b", "holdout-c")),
    ("seed-2", ("holdout-b", "holdout-c", "holdout-a")),
)
REQUESTS_PER_ROUND = MAX_STEPS * (1 + len(GROUPS) * 3) + 1 + 2
SERVICE_ERRORS = {
    "http_status", "timeout", "transport_error", "tls_error", "provider_error",
    "invalid_response", "response_too_large", "response_truncated", "decision_error",
}
NUMERIC_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+)(?:[eE][+-]?[0-9]+)?")
CARD_NUMBER = re.compile(
    r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])|[0-9]+)(?:[.][0-9]+)?|[.][0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
)
CONVERSION_RULE = re.compile(
    r"(?:乘以?|除以?|[×÷*/])\s*100(?![0-9]|[.,][0-9]|[eE][+-]?[0-9])"
    r"|(?<![0-9.,+-])(?:100\s*分\s*(?:=|等于|折合)\s*1\s*元|1\s*元\s*(?:=|等于|折合)\s*100\s*分)"
)
CARD_SHAPE = {"condition": "<适用条件，最多80字>", "tip": "<建议，最多80字>"}
REASONS = ("supported", "conflict", "insufficient", "other")


class Decision(RemoteDecision):
    def request_action(self, view, attempt):
        try:
            return super().request_action(view, attempt)
        except RemoteError as exc:
            if exc.args[0] == "response_truncated" and attempt.get("output_limit") is True:
                raise RemoteError("output_limit") from None
            raise


@dataclass(frozen=True)
class Card:
    condition: str
    tip: str
    version: int = 1
    state: str = "active"

    def content(self):
        return {"condition": self.condition, "tip": self.tip}

    def reference(self):
        return {**self.content(), "uncertain": self.state == "uncertain"}


def echoes_amount(card, evidence):
    amount_index = evidence["columns"].index("amount")
    amounts = {Decimal(row[amount_index]) for row in evidence["rows"]}
    for action in evidence["actions"]:
        answer = str(action.get("answer"))
        if NUMERIC_TEXT.fullmatch(answer):
            try:
                amounts.add(Decimal(answer))
            except InvalidOperation:
                pass

    for field in card.values():
        text = CONVERSION_RULE.sub(" ", normalize("NFKC", field).replace("−", "-"))
        for match in CARD_NUMBER.finditer(text):
            try:
                amount = Decimal(match.group().replace(",", ""))
            except InvalidOperation:
                continue
            if amount in amounts:
                return True
    return False


def parse_card(value, key, evidence):
    if not isinstance(value, dict) or value.keys() != CARD_SHAPE.keys():
        return None, "invalid_review"
    if all(isinstance(text, str) and text == text.strip() and 1 <= len(text) <= 80
           and text.isprintable() and key not in text for text in value.values()):
        if echoes_amount(value, evidence):
            return None, "card_amount_echo"
        return Card(**value), None
    return None, "invalid_review"


def card_marker(card):
    if card is None:
        return {"version": None, "state": "absent", "digest": None}
    content = json.dumps(card.content(), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return {"version": card.version, "state": card.state,
            "digest": hashlib.sha256(content).hexdigest()}


def safe_submission(value, key):
    if value is None:
        return None, False
    if type(value) in (str, int, float, bool):
        text = str(value)
        if len(text) <= 128 and key not in text and (type(value) is bool or NUMERIC_TEXT.fullmatch(text)):
            return value, False
    return None, True


def answer_case(dataset, case, card, key):
    remote = Decision(PROVIDER, MODEL, key)
    seen = {}

    def decide(view):
        seen.update({name: view[name] for name in ("task", "rows", "columns", "observations")})
        if card is not None and card.state != "disabled":
            view["optional_reference"] = {"guidance": "仅在适用时参考，可以忽略。", **card.reference()}
        return remote(view)

    *steps, result = run_case(dataset.task, dataset.columns, case, decide, MAX_STEPS)
    answer, redacted = safe_submission(result["submitted_answer"], key)
    trace = []
    actions_seen = []
    for step, attempt in zip(steps, remote.attempts, strict=True):
        item = {"step": step["step"], **attempt}
        if "error" in step:
            item.setdefault("error", step["error"])
        if "observation" in step:
            item["action"] = step["action"]
        elif result["stop_reason"] in {"submitted", "invalid_submission"}:
            item["action"] = {"type": "submit", "answer": answer}
        if "action" in item:
            actions_seen.append(item["action"])
        trace.append(item)
    reason = trace[-1].get("error", result["stop_reason"])
    evidence = {**seen, "actions": actions_seen, "correct": result["correct"]}
    return {
        "kind": "answer", "case_id": case.id, "card": card_marker(card),
        "submitted_answer": answer, "submission_redacted": redacted,
        "correct": result["correct"], "queried_amount": any(
            step.get("observation", {}).get("field") == "amount" for step in steps),
        "elapsed_ns": result["elapsed_ns"], "stop_reason": reason, "attempts": trace,
    }, evidence


def review_view(evidence, card):
    if card is None:
        return {
            "task": "根据本题看到的资料、动作和对错写一张给未来订单使用的简短经验卡。"
                    "写明适用条件，勿把本题的订单值或提交值写入卡片；证据不足就跳过。",
            "current_experience": evidence,
            "operations": [{"type": "write", "card": CARD_SHAPE}, {"type": "skip"}],
        }
    reason = {"reason": "<" + "|".join(REASONS) + ">"}
    return {
        "task": "仅根据本题看到的资料、动作、对错和当前卡判断保留、修改、存疑或停用。"
                "修改时写明适用条件，勿把本题的订单值或提交值写入卡片。",
        "current_experience": evidence,
        "current_card": {**card.content(), "state": card.state},
        "operations": [{"type": operation, **reason} for operation in ("keep", "question", "disable")]
                      + [{"type": "revise", "card": CARD_SHAPE, **reason}],
    }


def apply_review(action, card, key, evidence):
    operation = action.get("type")
    if card is None:
        if action == {"type": "skip"}:
            return None, "skip", None
        if operation == "write" and action.keys() == {"type", "card"}:
            created, error = parse_card(action["card"], key, evidence)
            return created, error or "write", None
    elif action.get("reason") in REASONS:
        cause = action["reason"]
        if operation == "revise" and action.keys() == {"type", "card", "reason"}:
            edited, error = parse_card(action["card"], key, evidence)
            if error:
                return card, error, None
            return replace(edited, version=card.version + 1), "revise", cause
        if operation in ("keep", "question", "disable") and action.keys() == {"type", "reason"}:
            state = {"keep": card.state, "question": "uncertain", "disable": "disabled"}[operation]
            updated = replace(card, version=card.version + 1, state=state) if state != card.state else card
            return updated, operation, cause
    return card, "invalid_review", None


def review(evidence, card, key):
    start = perf_counter_ns()
    remote = Decision(PROVIDER, MODEL, key)
    try:
        action = remote(review_view(evidence, card))
        updated, outcome, cause = apply_review(action, card, key, evidence)
    except RemoteError as exc:
        updated, outcome, cause = card, exc.args[0], None
    return {
        "kind": "generation" if card is None else "revision",
        "before": card_marker(card), "after": card_marker(updated),
        "basis": {"correct": evidence["correct"], "seen_fields": sorted(evidence["observations"]),
                  "reason": cause},
        "stop_reason": outcome, "attempts": remote.attempts, "elapsed_ns": perf_counter_ns() - start,
    }, updated


def cost(events):
    attempts = [attempt for event in events for attempt in event["attempts"]]
    usage = summarize_usage(attempts)
    return {"request_count": len(attempts), "usage": usage, "tokens": usage["total_tokens"],
            "elapsed_ns": sum(event["elapsed_ns"] for event in events)}


def stats(events, planned):
    answers = [event for event in events if event["kind"] == "answer"]
    completed = sum(event["stop_reason"] not in SERVICE_ERRORS for event in answers)
    return {
        "planned": planned, "completed": completed, "incomplete": completed < planned,
        "correct": sum(event["correct"] is True for event in answers),
        "queried_amount": sum(event["queried_amount"] for event in answers),
        **cost(events),
        "answering": cost(answers),
        "generation": cost([event for event in events if event["kind"] == "generation"]),
        "revision": cost([event for event in events if event["kind"] == "revision"]),
    }


def group_stats(events, rounds):
    return {group: stats([event for event in events if event["group"] == group],
                         rounds * (1 if group == "seed" else 3)) for group in ("seed", *GROUPS)}


def run_round(dataset, by_id, plan, key, record):
    seed, heldout = plan
    event, evidence = answer_case(dataset, by_id[seed], None, key)
    if record(event, "seed"):
        return None, event["stop_reason"]
    event, initial = review(evidence, None, key)
    if record(event, "seed", seed):
        return False, event["stop_reason"]

    for group in GROUPS:
        card = None if group == "no_memory" else initial
        for index, case_id in enumerate(heldout):
            event, evidence = answer_case(dataset, by_id[case_id], card, key)
            if record(event, group):
                return initial is not None, event["stop_reason"]
            if group == "revisable" and card is not None and index < len(heldout) - 1:
                event, card = review(evidence, card, key)
                if record(event, group, case_id):
                    return True, event["stop_reason"]
    return initial is not None, "finished"


def run(dataset, plans, key, emit):
    start = perf_counter_ns()
    by_id = {case.id: case for case in dataset.cases}
    events = []
    comparable = []
    stop_reason = "finished"
    for number, plan in enumerate(plans, 1):
        round_events = []

        def record(event, group, case_id=None):
            event.update(round=number, group=group)
            if case_id is not None:
                event["case_id"] = case_id
            emit(event)
            round_events.append(event)
            return event["stop_reason"] in SERVICE_ERRORS

        has_card, stop_reason = run_round(dataset, by_id, plan, key, record)
        events.extend(round_events)
        can_compare = has_card is True and stop_reason == "finished"
        if can_compare:
            comparable.append(number)
        emit({"kind": "round_summary", "round": number, "initial_card": has_card,
              "comparison_available": can_compare, "stop_reason": stop_reason,
              "groups": group_stats(round_events, 1), **stats(round_events, 10)})
        if stop_reason != "finished":
            break
    comparable_events = [event for event in events if event["round"] in comparable]
    return {"kind": "summary", "provider": PROVIDER, "requested_model": MODEL,
            "rounds": len(plans), "comparable_rounds": comparable, "stop_reason": stop_reason,
            "comparable_groups": group_stats(comparable_events, len(comparable)) if comparable else None,
            "groups": group_stats(events, len(plans)), **stats(events, len(plans) * 10),
            "elapsed_ns": perf_counter_ns() - start}


class Parser(argparse.ArgumentParser):
    def error(self, _message):
        raise ValueError("invalid_arguments")


def report(record):
    print(json.dumps(record), flush=True)


def fail(reason):
    report({"kind": "configuration_error", "stop_reason": reason, "incomplete": True})
    return 2


def main(argv=None):
    parser = Parser(description="固定的订单经验卡纵向对照", allow_abbrev=False)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--rounds", type=int, choices=(1, 2), default=2)
    try:
        args = parser.parse_args(argv)
    except ValueError:
        return fail("invalid_arguments")
    plans = PLANS[:args.rounds]
    try:
        dataset = parse_dataset(DATASET.read_text(encoding="utf-8"))
        expected_ids = {case_id for seed, heldout in PLANS for case_id in (seed, *heldout)}
        if {case.id for case in dataset.cases} != expected_ids:
            return fail("invalid_dataset")
    except (OSError, ValueError, RecursionError):
        return fail("invalid_dataset")
    plan = {"kind": "plan", "provider": PROVIDER, "requested_model": MODEL,
            "rounds": [{"seed": seed, "heldout": heldout} for seed, heldout in plans],
            "planned": len(plans) * 10, "groups": GROUPS,
            "max_requests_per_round": REQUESTS_PER_ROUND, "live": args.live}
    if not args.live:
        report(plan)
        return 0
    if args.out is None:
        return fail("missing_output")
    key = os.getenv(KEY_VARIABLE)
    if not key:
        return fail("missing_api_key")
    if not KEY_VALUE.fullmatch(key) or key in MODEL:
        return fail("invalid_api_key")
    try:
        with args.out.open("x", encoding="utf-8") as log:
            def emit(event):
                print(json.dumps(event), file=log, flush=True)

            emit(plan)
            summary = run(dataset, plans, key, emit)
            emit(summary)
    except FileExistsError:
        return fail("output_exists")
    except OSError:
        return fail("output_error")
    report(summary)
    return int(summary["incomplete"])


if __name__ == "__main__":
    raise SystemExit(main())
