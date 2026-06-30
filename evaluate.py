import argparse
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(item)
    return rows


def normalize_answer(answer: Any) -> str:
    return " ".join(str(answer).strip().lower().split())


def evaluate_predictions(
    tasks: list[dict[str, Any]], predictions: list[dict[str, Any]]
) -> dict[str, Any]:
    predictions_by_id = {str(item.get("id", "")): item for item in predictions}
    results: list[dict[str, Any]] = []
    missing_predictions = 0

    for task in tasks:
        task_id = str(task.get("id", ""))
        if not task_id:
            raise ValueError("Every task must include a non-empty 'id'")

        expected_answer = task.get("expected_answer", "")
        prediction = predictions_by_id.get(task_id)
        if prediction is None:
            missing_predictions += 1
            model_answer = ""
        else:
            model_answer = prediction.get("model_answer", "")

        correct = normalize_answer(model_answer) == normalize_answer(expected_answer)
        results.append(
            {
                "id": task_id,
                "category": task.get("category", ""),
                "prompt": task.get("prompt", ""),
                "expected_answer": expected_answer,
                "model_answer": model_answer,
                "correct": correct,
            }
        )

    total = len(results)
    correct_count = sum(1 for item in results if item["correct"])
    accuracy = correct_count / total if total else 0.0
    return {
        "total": total,
        "correct": correct_count,
        "accuracy": accuracy,
        "exact_match": accuracy,
        "missing_predictions": missing_predictions,
        "results": results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small offline ProEval-style exact-match demo.")
    parser.add_argument("--tasks", type=Path, required=True, help="Path to task JSONL file.")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to prediction JSONL file.")
    parser.add_argument("--output", type=Path, required=True, help="Path to write metrics JSON.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_predictions(read_jsonl(args.tasks), read_jsonl(args.predictions))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"total={metrics['total']}")
    print(f"correct={metrics['correct']}")
    print(f"exact_match={metrics['exact_match']:.3f}")
    print(f"wrote={args.output}")


if __name__ == "__main__":
    main()
