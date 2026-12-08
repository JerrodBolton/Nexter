"""Train the baseline intent classifier.

Usage (from the project folder, after 'python -m src.data'):

    python train.py

Tries each baseline setting on the training split, keeps the one with the
best validation macro F1, and saves:

    models/baseline_pipeline.joblib    fitted TF-IDF + logistic regression
    models/baseline_metadata.json      settings, label order, versions
    reports/baseline_validation.json   validation scores for every setting

The test split is not touched here; evaluate.py uses it for the final comparison.
"""

from __future__ import annotations

import argparse
import json
import sys

from src.classifier import (
    BASELINE_METADATA_PATH,
    BASELINE_MODEL_PATH,
    REPORTS_DIR,
    evaluate,
    model_metadata,
    save_model,
    select_baseline,
    write_json,
)
from src.data import DEFAULT_SEED, LABELS, SPLITS_DIR, DatasetError, load_split, texts_and_labels


def read_dataset_sha256() -> str | None:
    info_path = SPLITS_DIR / "split_info.json"
    if not info_path.is_file():
        return None
    return json.loads(info_path.read_text(encoding="utf-8")).get("source_sha256")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the baseline intent classifier.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    args = parser.parse_args(argv)

    try:
        train_texts, train_labels = texts_and_labels(load_split("train"))
        val_texts, val_labels = texts_and_labels(load_split("validation"))
    except DatasetError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    pipeline, params, candidates = select_baseline(
        train_texts, train_labels, val_texts, val_labels, seed=args.seed
    )
    metrics = evaluate(pipeline, val_texts, val_labels)
    metadata = model_metadata(
        pipeline,
        model_type="tfidf_logistic_regression",
        params=params,
        seed=args.seed,
        train_examples=len(train_texts),
        dataset_sha256=read_dataset_sha256(),
    )
    save_model(pipeline, metadata)
    report_path = REPORTS_DIR / "baseline_validation.json"
    write_json(
        {"model": "baseline", "split": "validation", "selected_params": params,
         "candidates": candidates, "metrics": metrics},
        report_path,
    )

    print(f"Trained on {len(train_texts)} examples; validated on {len(val_texts)}.")
    print("Settings tried (validation macro F1):")
    for candidate in candidates:
        marker = "  <- selected" if candidate["params"] == params else ""
        print(f"  {candidate['params']}: {candidate['validation_macro_f1']:.3f}{marker}")
    print(f"Validation accuracy {metrics['accuracy']:.3f}, macro F1 {metrics['macro_f1']:.3f}")
    for label in LABELS:
        scores = metrics["per_label"][label]
        print(f"  {label:<14} precision {scores['precision']:.2f}  "
              f"recall {scores['recall']:.2f}  f1 {scores['f1']:.2f}")
    print(f"Vocabulary size: {metadata['vocabulary_size']}")
    print(f"Saved {BASELINE_MODEL_PATH.name}, {BASELINE_METADATA_PATH.name}, {report_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
