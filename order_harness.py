"""离线订单 Agent 与独立判分。"""

import argparse
import json
import re
import sys
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns
from typing import Callable


STATUS_SCHEMA = re.compile(r"([^\s,，]+)\s+为已支付[，,]\s*([^\s,，]+)\s+为已取消")
AMOUNT_UNITS = {"实付金额，单位为分": "分", "实付金额，单位为元": "元"}
INTEGER = re.compile(r"-?[0-9]+")
DECIMAL = re.compile(r"-?[0-9]+(?:\.[0-9]{1,2})?")
ANSWER = re.compile(r"-?(?:0|[1-9][0-9]*)\.[0-9]{2}")
MAX_AMOUNT_DIGITS = 100
# 给多行求和留出进位空间。
MAX_ANSWER_DIGITS = 120
OPERATIONS = [
    {"type": "lookup", "field": "<列名>"},
    {"type": "submit", "answer": "<两位小数的元金额字符串>"},
]


@dataclass
class Case:
    id: str
    rows: list
    schema: dict
    paid_status: str
    unit: str


@dataclass
class Dataset:
    task: str
    columns: list[str]
    cases: list[Case]


Decision = Callable[[dict], object]


def integer_digits(text: str) -> int:
    point = text.find(".")
    integer_length = len(text) if point == -1 else point
    return integer_length - text.startswith("-")


def parse_json_integer(value: str) -> int:
    if integer_digits(value) > MAX_AMOUNT_DIGITS:
        raise ValueError(f"题库中的 JSON 整数最多 {MAX_AMOUNT_DIGITS} 位")
    return int(value)


def parse_dataset(source: str) -> Dataset:
    # JSON 小数保留原有十进制文本，决策视图与判分均不会经过浮点。
    try:
        data = json.loads(source, parse_int=parse_json_integer, parse_float=Decimal, parse_constant=reject_constant)
    except InvalidOperation:
        raise ValueError("JSON 小数的指数超出可解析范围") from None
    if not isinstance(data, dict) or set(data) != {"task", "columns", "cases"}:
        raise ValueError("输入必须包含 task、columns 和 cases")
    task, columns, entries = data["task"], data["columns"], data["cases"]
    if not isinstance(task, str) or not task.strip():
        raise ValueError("task 必须是非空字符串")
    if columns not in (["status", "amount"], ["amount", "status"]):
        raise ValueError("columns 必须各包含一次 status 和 amount")
    if not isinstance(entries, list) or not entries:
        raise ValueError("cases 必须是非空列表")

    cases = []
    seen_ids = set()
    status_index = columns.index("status")
    amount_index = columns.index("amount")
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"id", "rows", "schema"}:
            raise ValueError("每题必须包含 id、rows 和 schema")
        case_id, rows, schema = entry["id"], entry["rows"], entry["schema"]
        if not isinstance(case_id, str) or not case_id.strip() or case_id in seen_ids:
            raise ValueError("每题的 id 必须是唯一的非空字符串")
        seen_ids.add(case_id)
        if (not isinstance(schema, dict) or set(schema) != {"status", "amount"}
                or any(not isinstance(value, str) for value in schema.values())):
            raise ValueError(f"题目 {case_id} 的 schema 必须定义 status 和 amount")
        statuses = STATUS_SCHEMA.fullmatch(schema["status"])
        if not statuses or statuses[1] == statuses[2]:
            raise ValueError(f"题目 {case_id} 的 schema.status 必须定义不同的已支付和已取消值")
        unit = AMOUNT_UNITS.get(schema["amount"])
        if unit is None:
            raise ValueError(f"题目 {case_id} 的 schema.amount 必须声明金额单位为分或元")
        if not isinstance(rows, list):
            raise ValueError(f"题目 {case_id} 的 rows 必须是列表")
        amount_pattern = INTEGER if unit == "分" else DECIMAL
        for number, row in enumerate(rows, 1):
            where = f"题目 {case_id} 第 {number} 行"
            if not isinstance(row, list) or len(row) != len(columns):
                raise ValueError(f"{where}的列数与 columns 不一致")
            if row[status_index] not in statuses.groups():
                raise ValueError(f"{where}的 status 未在 schema 中定义")
            amount = row[amount_index]
            if isinstance(amount, Decimal):
                amount = row[amount_index] = str(amount)
            if type(amount) not in (int, str):
                raise ValueError(f"{where}的 amount 不符合{unit}金额格式")
            amount_text = str(amount)
            if integer_digits(amount_text) > MAX_AMOUNT_DIGITS:
                raise ValueError(f"{where}的 amount 整数部分最多 {MAX_AMOUNT_DIGITS} 位")
            if not amount_pattern.fullmatch(amount_text):
                raise ValueError(f"{where}的 amount 不符合{unit}金额格式")
        cases.append(Case(case_id, rows, schema, statuses[1], unit))
    return Dataset(task, columns, cases)


def reject_constant(value: str) -> None:
    raise ValueError(f"不支持 JSON 数值 {value}")


def grade(columns: list[str], case: Case, answer: str) -> bool:
    """在测试端用有理数比较，不调用模拟器的换算或格式化逻辑。"""
    status_index = columns.index("status")
    amount_index = columns.index("amount")
    total = sum(
        (Fraction(row[amount_index]) for row in case.rows
         if row[status_index] == case.paid_status),
        Fraction(0),
    )
    expected = total / 100 if case.unit == "分" else total
    return Fraction(answer) == expected


def simulate(view: dict) -> dict:
    """按查询到的状态含义和单位计算，以分为单位做整数加法。"""
    observations = view["observations"]
    for field in ("status", "amount"):
        if field not in observations:
            return {"type": "lookup", "field": field}

    paid_status = observations["status"].split()[0]
    unit = observations["amount"][-1]
    status_index = view["columns"].index("status")
    amount_index = view["columns"].index("amount")
    total_cents = 0
    for row in view["rows"]:
        if row[status_index] != paid_status:
            continue
        amount = str(row[amount_index])
        if unit == "分":
            total_cents += int(amount)
        else:
            whole, _, fraction = amount.removeprefix("-").partition(".")
            cents = int(whole) * 100 + int(fraction.ljust(2, "0"))
            total_cents += -cents if amount.startswith("-") else cents

    yuan, cents = divmod(abs(total_cents), 100)
    sign = "-" if total_cents < 0 else ""
    return {"type": "submit", "answer": f"{sign}{yuan}.{cents:02d}"}


def run_case(task: str, columns: list[str], case: Case, decide: Decision, max_steps: int) -> list[dict]:
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError("步数上限必须是正整数")

    start = perf_counter_ns()
    meta = {"case_id": case.id, "simulation": True}
    observations = {}
    events = []
    submitted_answer = None
    correct = None
    queries = 0
    reason = "budget_exhausted"

    for step in range(1, max_steps + 1):
        view = deepcopy({
            "task": task,
            "columns": columns,
            "rows": case.rows,
            "operations": OPERATIONS,
            "observations": observations,
        })
        event = {**meta, "kind": "step", "step": step}
        events.append(event)
        try:
            action = decide(view)
        except Exception as exc:
            reason = "decision_error"
            event.update(error=reason, exception=type(exc).__name__)
            break
        try:
            event["action"] = json.loads(json.dumps(action, allow_nan=False))
        except (TypeError, ValueError, OverflowError, RecursionError):
            reason = "invalid_action"
            event.update(error=reason, detail="action_must_be_json")
            break

        if isinstance(action, dict) and action.get("type") == "lookup" and set(action) == {"type", "field"}:
            field = action["field"]
            if not isinstance(field, str) or field not in columns:
                reason = "invalid_action"
                event.update(error=reason, detail="unknown_field")
                break
            queries += 1
            observations[field] = case.schema[field]
            event["observation"] = {"field": field, "description": observations[field]}
        elif isinstance(action, dict) and action.get("type") == "submit" and set(action) == {"type", "answer"}:
            submitted_answer = event["action"]["answer"]
            if isinstance(submitted_answer, str) and integer_digits(submitted_answer) > MAX_ANSWER_DIGITS:
                detail = "answer_too_long"
            elif not isinstance(submitted_answer, str) or not ANSWER.fullmatch(submitted_answer):
                detail = "answer_must_be_a_two_decimal_string"
            else:
                correct = grade(columns, case, submitted_answer)
                reason = "submitted"
                break
            reason = "invalid_submission"
            correct = False
            event.update(error=reason, detail=detail)
            break
        else:
            reason = "invalid_action"
            event.update(error=reason, detail="unknown_operation_or_bad_action_shape")
            break

    events.append({
        **meta,
        "kind": "result",
        "submitted_answer": submitted_answer,
        "correct": correct,
        "steps": len(events),
        "queries": queries,
        "stop_reason": reason,
        "elapsed_ns": perf_counter_ns() - start,
        "tokens": None,
        "cost": None,
    })
    return events


def run_suite(dataset: Dataset, make_decider: Callable[[], Decision], max_steps: int):
    for case in dataset.cases:
        yield run_case(dataset.task, dataset.columns, case, make_decider(), max_steps)


def run_cli(dataset: Dataset, max_steps: int, log=None) -> int:
    all_correct = True
    for events in run_suite(dataset, lambda: simulate, max_steps):
        if log is not None:
            for event in events:
                print(json.dumps(event), file=log)
        if log is not sys.stdout:
            result = events[-1]
            verdict = {True: "正确", False: "错误", None: "未判分"}[result["correct"]]
            answer = json.dumps(result["submitted_answer"])
            print(f'{result["case_id"]}  {verdict}  提交 {answer}  '
                  f'{result["steps"]} 步 / {result["queries"]} 次查询  {result["stop_reason"]}')
        all_correct = all_correct and events[-1]["correct"] is True
    return 0 if all_correct else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="离线模拟并判分订单 Agent")
    parser.add_argument("--input", type=Path, default=Path(__file__).with_name("example.json"), help="题库 JSON")
    parser.add_argument("--max-steps", type=int, default=3, help="每题步数上限（默认 3）")
    parser.add_argument("--log", help="日志输出路径，使用 - 写到 stdout")
    args = parser.parse_args()
    if args.max_steps <= 0:
        parser.error("--max-steps 必须是正整数")

    try:
        dataset = parse_dataset(args.input.read_text(encoding="utf-8-sig"))
        if args.log == "-":
            return run_cli(dataset, args.max_steps, sys.stdout)
        if args.log is not None:
            with Path(args.log).open("x", encoding="utf-8") as log:
                return run_cli(dataset, args.max_steps, log)
        return run_cli(dataset, args.max_steps)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
