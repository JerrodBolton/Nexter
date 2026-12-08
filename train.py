"""Train the baseline and the neural-network intent classifiers.

Usage (from the project folder, after 'python -m src.data'):

    python train.py                     train both models
    python train.py --model network     train only one ('baseline' or 'network')

For each model, tries every setting in its grid on the training split, keeps
the one with the best validation macro F1, and saves:

    models/<model>_pipeline.joblib    fitted TF-IDF + classifier
    models/<model>_metadata.json      settings, label order, versions
    reports/<model>_validation.json   validation scores for every setting

The baseline is logistic regression; the network is a scikit-learn
MLPClassifier with one hidden layer. Both use the same splits and seed.

The test split is not touched here; evaluate.py uses it for the final comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.classifier import (
    BASELINE_METADATA_PATH,
    BASELINE_MODEL_PATH,
    NETWORK_METADATA_PATH,
    NETWORK_MODEL_PATH,
    REPORTS_DIR,
    evaluate,
    model_metadata,
    save_model,
    select_baseline,
    select_network,
    write_json,
)
from src.data import DEFAULT_SEED, LABELS, SPLITS_DIR, DatasetError, load_split, texts_and_labels


@dataclass(frozen=True)
class ModelSpec:
    name: str
    description: str
    model_type: str
    select: Callable[..., Any]
    model_path: Path
    metadata_path: Path


MODELS = {
    "baseline": ModelSpec(
        "baseline", "TF-IDF + logistic regression", "tfidf_logistic_regression",
        select_baseline, BASELINE_MODEL_PATH, BASELINE_METADATA_PATH,
    ),
    "network": ModelSpec(
        "network", "TF-IDF + neural network (one hidden layer)", "tfidf_mlp",
        select_network, NETWORK_MODEL_PATH, NETWORK_METADATA_PATH,
    ),
}


def read_dataset_sha256() -> str | None:
    info_path = SPLITS_DIR / "split_info.json"
    if not info_path.is_file():
        return None
    return json.loads(info_path.read_text(encoding="utf-8")).get("source_sha256")


def train_one(spec: ModelSpec, train_texts, train_labels, val_texts, val_labels,
              seed: int) -> dict[str, Any]:
    pipeline, params, candidates = spec.select(
        train_texts, train_labels, val_texts, val_labels, seed=seed
    )
    metrics = evaluate(pipeline, val_texts, val_labels)
    metadata = model_metadata(
        pipeline,
        model_type=spec.model_type,
        params=params,
        seed=seed,
        train_examples=len(train_texts),
        dataset_sha256=read_dataset_sha256(),
    )
    save_model(pipeline, metadata, spec.model_path, spec.metadata_path)
    report_path = REPORTS_DIR / f"{spec.name}_validation.json"
    write_json(
        {"model": spec.name, "split": "validation", "selected_params": params,
         "candidates": candidates, "metrics": metrics},
        report_path,
    )

    print(f"\n== {spec.name}: {spec.description} ==")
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
    print(f"Saved {spec.model_path.name}, {spec.metadata_path.name}, {report_path.name}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the intent classifiers.")
    parser.add_argument("--model", choices=[*MODELS, "both"], default="both",
                        help="which model to train (default: both)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    args = parser.parse_args(argv)

    try:
        train_texts, train_labels = texts_and_labels(load_split("train"))
        val_texts, val_labels = texts_and_labels(load_split("validation"))
    except DatasetError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print(f"Training on {len(train_texts)} examples; validating on {len(val_texts)}.")
    names = list(MODELS) if args.model == "both" else [args.model]
    results = {
        name: train_one(MODELS[name], train_texts, train_labels, val_texts, val_labels,
                        args.seed)
        for name in names
    }

    if len(results) > 1:
        print("\n== Validation comparison ==")
        print(f"  {'model':<10} {'accuracy':>8} {'macro F1':>9}")
        for name, metrics in results.items():
            print(f"  {name:<10} {metrics['accuracy']:>8.3f} {metrics['macro_f1']:>9.3f}")
        print("Validation scores guide settings only; the test split decides the comparison.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
