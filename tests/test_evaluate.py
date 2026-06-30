import tempfile
import unittest
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("evaluate", ROOT / "evaluate.py")
evaluate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate)

evaluate_predictions = evaluate.evaluate_predictions
normalize_answer = evaluate.normalize_answer
read_jsonl = evaluate.read_jsonl


class EvaluateDemoTest(unittest.TestCase):
    def test_normalize_answer_trims_case_and_spaces(self):
        self.assertEqual(normalize_answer("  Paris   FRANCE "), "paris france")

    def test_read_jsonl_ignores_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "items.jsonl"
            path.write_text('{"id": "one"}\n\n{"id": "two"}\n', encoding="utf-8")

            self.assertEqual(read_jsonl(path), [{"id": "one"}, {"id": "two"}])

    def test_evaluate_predictions_reports_exact_match_metrics(self):
        tasks = [
            {"id": "math-1", "category": "math", "prompt": "2 + 2?", "expected_answer": "4"},
            {"id": "geo-1", "category": "knowledge", "prompt": "Capital of France?", "expected_answer": "Paris"},
            {"id": "code-1", "category": "coding", "prompt": "Python truth value?", "expected_answer": "True"},
        ]
        predictions = [
            {"id": "math-1", "model_answer": " 4 "},
            {"id": "geo-1", "model_answer": "Lyon"},
        ]

        metrics = evaluate_predictions(tasks, predictions)

        self.assertEqual(metrics["total"], 3)
        self.assertEqual(metrics["correct"], 1)
        self.assertEqual(metrics["missing_predictions"], 1)
        self.assertAlmostEqual(metrics["accuracy"], 1 / 3)
        self.assertEqual(metrics["exact_match"], metrics["accuracy"])
        self.assertEqual(
            [(item["id"], item["correct"]) for item in metrics["results"]],
            [("math-1", True), ("geo-1", False), ("code-1", False)],
        )


if __name__ == "__main__":
    unittest.main()
