# ProEval Offline Demo

This repository is a tiny, self-contained demo of a ProEval-style evaluation workflow.
It does not call any model APIs and does not require the full benchmark suite.

The demo reads:

- `data/sample_tasks.jsonl`: toy tasks with expected answers
- `data/sample_predictions.jsonl`: sample model outputs

It writes:

- `outputs/metrics.json`: exact-match metrics and per-item results

## Run

```bash
python evaluate.py --tasks data/sample_tasks.jsonl --predictions data/sample_predictions.jsonl --output outputs/metrics.json
```

Expected console output:

```text
total=3
correct=2
exact_match=0.667
wrote=outputs/metrics.json
```

## File Format

Each task is a JSON object with:

- `id`: stable task identifier
- `category`: task group
- `prompt`: question or instruction
- `expected_answer`: reference answer

Each prediction is a JSON object with:

- `id`: matching task identifier
- `model_answer`: answer to score

Answers are compared with a simple normalized exact match: trim whitespace, lowercase text,
and collapse repeated spaces.
