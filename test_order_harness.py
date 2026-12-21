import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from order_harness import parse_dataset, run_case, run_suite, simulate


ROOT = Path(__file__).resolve().parent


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.source = (ROOT / "example.json").read_text(encoding="utf-8")
        self.dataset = parse_dataset(self.source)

    def run_first(self, decide, max_steps=3):
        return run_case(self.dataset.task, self.dataset.columns, self.dataset.cases[0], decide, max_steps)

    def test_examples(self):
        histories = list(run_suite(self.dataset, lambda: simulate, 3))
        self.assertEqual([history[-1]["submitted_answer"] for history in histories],
                         ["20.00", "2000.00", "13.25"])
        for history in histories:
            result = history[-1]
            self.assertIs(result["correct"], True)
            self.assertEqual((result["steps"], result["queries"], result["stop_reason"]), (3, 2, "submitted"))
            self.assertGreaterEqual(result["elapsed_ns"], 0)
            self.assertIs(result["simulation"], True)
            self.assertIsNone(result["tokens"])
            self.assertIsNone(result["cost"])

    def test_views_only_contain_current_task_and_observations(self):
        recorded = []

        def factory():
            views = []
            recorded.append(views)

            def decide(view):
                views.append(view)
                return simulate(view)

            return decide

        list(run_suite(self.dataset, factory, 3))
        self.assertEqual(len(recorded), 3)
        for case, views in zip(self.dataset.cases, recorded):
            self.assertEqual(len(views), 3)
            for view in views:
                self.assertEqual(set(view), {"task", "columns", "rows", "operations", "observations"})
                self.assertEqual(view["task"], self.dataset.task)
                self.assertEqual(view["columns"], self.dataset.columns)
                self.assertEqual(view["rows"], case.rows)
                self.assertEqual([operation["type"] for operation in view["operations"]], ["lookup", "submit"])
            self.assertEqual(views[0]["observations"], {})
            self.assertEqual(views[1]["observations"], {"status": case.schema["status"]})
            self.assertEqual(views[2]["observations"], case.schema)

    def test_mutating_view_does_not_change_table_operations_or_observations(self):
        def decide(view):
            action = simulate(view)
            view["rows"][0][1] = 0
            view["columns"].clear()
            view["operations"][0].clear()
            view["observations"].clear()
            view["observations"]["amount"] = "实付金额，单位为元"
            return action

        result = self.run_first(decide)[-1]
        self.assertEqual(result["submitted_answer"], "20.00")
        self.assertIs(result["correct"], True)

    def test_direct_submission_grades_and_stops_even_for_wrong_answer(self):
        for answer, correct in [("20.00", True), ("2000.00", False)]:
            with self.subTest(answer=answer):
                views = []

                def decide(view):
                    views.append(view)
                    return {"type": "submit", "answer": answer}

                step, result = self.run_first(decide)
                self.assertEqual(len(views), 1)
                self.assertEqual(views[0]["observations"], {})
                self.assertEqual(step["action"]["answer"], answer)
                self.assertEqual(result["submitted_answer"], answer)
                self.assertIs(result["correct"], correct)
                self.assertEqual((result["steps"], result["queries"], result["stop_reason"]), (1, 0, "submitted"))
                if not correct:
                    self.assertNotIn("20.00", [value for value in result.values()])

    def test_oversized_submission_is_preserved_and_suite_continues(self):
        answer = "9" * 4301 + ".00"
        deciders = iter([lambda _: {"type": "submit", "answer": answer}, simulate, simulate])

        first, second, third = run_suite(self.dataset, lambda: next(deciders), 3)

        self.assertEqual(first[0]["action"]["answer"], answer)
        self.assertEqual(first[0]["detail"], "answer_too_long")
        self.assertEqual(first[-1]["submitted_answer"], answer)
        self.assertEqual(first[-1]["stop_reason"], "invalid_submission")
        self.assertIs(first[-1]["correct"], False)
        for history, expected in [(second, "2000.00"), (third, "13.25")]:
            self.assertEqual(history[-1]["submitted_answer"], expected)
            self.assertIs(history[-1]["correct"], True)

    def test_submission_digit_limit(self):
        for digits, reason in [(120, "submitted"), (121, "invalid_submission")]:
            answer = "-" + "9" * digits + ".99"
            with self.subTest(digits=digits):
                result = self.run_first(lambda _: {"type": "submit", "answer": answer})[-1]
                self.assertEqual(result["submitted_answer"], answer)
                self.assertEqual(result["stop_reason"], reason)
                self.assertIs(result["correct"], False)

    def test_budget_counts_all_steps_and_does_not_grade(self):
        events = self.run_first(simulate, max_steps=2)
        self.assertEqual(len(events), 3)
        result = events[-1]
        self.assertEqual((result["steps"], result["queries"], result["stop_reason"]), (2, 2, "budget_exhausted"))
        self.assertIsNone(result["correct"])
        self.assertIsNone(result["submitted_answer"])
        for limit in (0, -1, True, 1.5, "3"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.run_first(simulate, limit)

    def test_invalid_actions_stop_immediately(self):
        actions = [None, object(), {"type": "delete"}, {"type": "lookup"},
                   {"type": "lookup", "field": "other"}, {"type": "lookup", "field": []},
                   {"type": "submit"}, {"type": "submit", "answer": "20.00", "again": True}]
        for action in actions:
            with self.subTest(action=action):
                step, result = self.run_first(lambda _: action)
                self.assertEqual(step["error"], "invalid_action")
                self.assertEqual((result["steps"], result["queries"], result["stop_reason"]), (1, 0, "invalid_action"))
                self.assertIsNone(result["correct"])

    def test_malformed_answers_are_preserved(self):
        for answer in ("20", "20.0", "2e1", "20.00\n", 20, None):
            with self.subTest(answer=answer):
                step, result = self.run_first(lambda _: {"type": "submit", "answer": answer})
                self.assertEqual(step["action"]["answer"], answer)
                self.assertEqual(result["submitted_answer"], answer)
                self.assertEqual(result["stop_reason"], "invalid_submission")
                self.assertIs(result["correct"], False)

    def test_decision_error(self):
        def decide(_):
            raise RuntimeError("内部异常详情")

        step, result = self.run_first(decide)
        self.assertEqual(step["exception"], "RuntimeError")
        self.assertNotIn("内部异常详情", json.dumps(step, ensure_ascii=False))
        self.assertEqual(result["stop_reason"], "decision_error")

    def test_changed_input_and_exact_yuan_decimals(self):
        revised = json.loads(self.source)
        revised["columns"] = ["amount", "status"]
        case = revised["cases"][1]
        case.update(id="任意编号", rows=[[0.1, "settled"], [0.2, "settled"], ["-0.04", "settled"],
                                         ["500.99", "void"]])
        case["schema"]["status"] = "settled 为已支付，void 为已取消"
        revised["cases"] = [case, {**case, "id": "空表", "rows": []},
                           {**case, "id": "负额", "rows": [["-0.01", "settled"]]}]
        dataset = parse_dataset(json.dumps(revised))
        results = [history[-1] for history in run_suite(dataset, lambda: simulate, 3)]
        self.assertEqual([result["submitted_answer"] for result in results], ["0.26", "0.00", "-0.01"])
        self.assertTrue(all(result["correct"] for result in results))

    def test_total_can_have_more_digits_than_each_amount(self):
        revised = json.loads(self.source)
        case = revised["cases"][1]
        amount = "9" * 100 + ".99"
        case["rows"] = [["paid", amount], ["paid", amount]]
        revised["cases"] = [case]
        dataset = parse_dataset(json.dumps(revised))

        result = next(run_suite(dataset, lambda: simulate, 3))[-1]

        self.assertEqual(result["submitted_answer"], "1" + "9" * 100 + ".98")
        self.assertIs(result["correct"], True)

    def test_oversized_amounts_are_rejected_while_parsing(self):
        for value in ('"' + "9" * 101 + '"', "9" * 101, "9" * 4301):
            with self.subTest(quoted=value.startswith('"'), length=len(value)):
                with self.assertRaisesRegex(ValueError, "最多 100 位"):
                    parse_dataset(self.source.replace("1200", value, 1))
        for amount in ("-" + "9" * 101 + ".99", json.dumps("9" * 101 + ".99")):
            with self.subTest(quoted=amount.startswith('"')):
                yuan_only = json.loads(self.source)
                yuan_only["cases"] = [yuan_only["cases"][1]]
                with self.assertRaisesRegex(ValueError, "最多 100 位"):
                    parse_dataset(json.dumps(yuan_only).replace("1200", amount, 1))

    def test_bad_dataset_is_rejected(self):
        changes = [
            lambda data: data.update(task=1.2),
            lambda data: data.update(columns=["status", "status"]),
            lambda data: data.update(cases=[]),
            lambda data: data["cases"][0].update(id="B"),
            lambda data: data["cases"][0].update(id=0.5),
            lambda data: data["cases"][0].update(rows=[["paid"]]),
            lambda data: data["cases"][0].update(rows=[["unknown", 100]]),
            lambda data: data["cases"][0].update(rows=[["paid", True]]),
            lambda data: data["cases"][0].update(rows=[["paid", 2.5]]),
            lambda data: data["cases"][1].update(rows=[["paid", "0.001"]]),
            lambda data: data["cases"][0]["schema"].update(status="有三种状态"),
            lambda data: data["cases"][0]["schema"].update(amount="单位不明"),
        ]
        for index, change in enumerate(changes):
            with self.subTest(change=index), self.assertRaises(ValueError):
                data = json.loads(self.source)
                change(data)
                parse_dataset(json.dumps(data))
        for invalid_json in ("{", "NaN", "Infinity"):
            with self.subTest(invalid_json=invalid_json), self.assertRaises(ValueError):
                parse_dataset(invalid_json)

    def test_cli_jsonl_and_explicit_log(self):
        command = [sys.executable, "-B", str(ROOT / "order_harness.py")]
        completed = subprocess.run(command + ["--log", "-"], capture_output=True, check=True)
        events = [json.loads(line) for line in completed.stdout.splitlines()]
        self.assertEqual(len(events), 12)
        self.assertEqual(events[0]["observation"]["field"], "status")
        self.assertEqual(events[1]["observation"]["field"], "amount")
        self.assertEqual([event["submitted_answer"] for event in events if event["kind"] == "result"],
                         ["20.00", "2000.00", "13.25"])

        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            input_path = Path(directory) / "input.json"
            log_path = Path(directory) / "events.jsonl"
            input_path.write_text(self.source.replace("1200", "1201"), encoding="utf-8")
            completed = subprocess.run(command + ["--input", str(input_path), "--log", str(log_path)],
                                       capture_output=True, check=True)
            self.assertIn(b"20.01", completed.stdout)
            logged = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([event["submitted_answer"] for event in logged if event["kind"] == "result"],
                             ["20.01", "2001.00", "13.25"])

        exhausted = subprocess.run(command + ["--max-steps", "1", "--log", "-"], capture_output=True)
        self.assertEqual(exhausted.returncode, 1)
        self.assertIn(b"budget_exhausted", exhausted.stdout)


if __name__ == "__main__":
    unittest.main()
