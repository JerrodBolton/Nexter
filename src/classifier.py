"""Build, select, evaluate, save, and load intent-classification pipelines.

A pipeline bundles the TF-IDF text processor with the classifier, so the
exact preprocessing used in training is reapplied to every new message.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.data import DEFAULT_SEED, LABELS, PROJECT_ROOT
from src.inputs import clean_message

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_pipeline.joblib"
BASELINE_METADATA_PATH = MODELS_DIR / "baseline_metadata.json"
NETWORK_MODEL_PATH = MODELS_DIR / "network_pipeline.joblib"
NETWORK_METADATA_PATH = MODELS_DIR / "network_metadata.json"

# Settings tried during baseline selection. Each is scored on validation data.
BASELINE_GRID: list[dict[str, Any]] = [
    {"ngram_range": ngram_range, "C": c}
    for ngram_range in [(1, 1), (1, 2)]
    for c in [0.1, 1.0, 10.0]
]

# Settings tried during neural-network selection: the size of the single hidden
# layer and the L2 penalty (alpha) that keeps its weights small.
NETWORK_GRID: list[dict[str, Any]] = [
    {"ngram_range": ngram_range, "hidden_units": hidden_units, "alpha": alpha}
    for ngram_range in [(1, 1), (1, 2)]
    for hidden_units in [16, 64]
    for alpha in [0.0001, 0.01, 1.0]
]


class ModelError(RuntimeError):
    """Raised when a saved model cannot be found or loaded."""


@dataclass(frozen=True)
class Prediction:
    text: str
    label: str
    # The model's estimated probability for the predicted label.
    confidence: float
    # Estimated probability for every label, in LABELS order.
    scores: dict[str, float]
    # How many distinct words or phrases the model recognized from training.
    # Zero means the prediction rests only on how common each label was.
    known_terms: int


def predict(pipeline: Pipeline, message: str) -> Prediction:
    """Classify one message. Raises MessageError for empty or overlong input."""
    text = clean_message(message)
    probabilities = pipeline.predict_proba([text])[0]
    by_class = {str(label): float(p) for label, p in zip(pipeline.classes_, probabilities)}
    scores = {label: by_class.get(label, 0.0) for label in LABELS}
    label = max(scores, key=scores.__getitem__)
    known_terms = int(pipeline.named_steps["tfidf"].transform([text]).nnz)
    return Prediction(text, label, scores[label], scores, known_terms)


def build_baseline(
    ngram_range: tuple[int, int] = (1, 2),
    C: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """TF-IDF features followed by logistic regression."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=ngram_range, sublinear_tf=True)),
            ("classifier", LogisticRegression(C=C, max_iter=1000, random_state=seed)),
        ]
    )


def build_network(
    ngram_range: tuple[int, int] = (1, 2),
    hidden_units: int = 64,
    alpha: float = 0.0001,
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """TF-IDF features followed by a neural network with one hidden layer.

    Each TF-IDF feature feeds every hidden unit; the hidden units (ReLU) feed
    four softmax outputs, one per label. Training uses the Adam optimizer to
    reduce cross-entropy loss on the training split.
    """
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=ngram_range, sublinear_tf=True)),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(hidden_units,),
                    activation="relu",
                    solver="adam",
                    alpha=alpha,
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )


def evaluate(pipeline: Pipeline, texts: list[str], labels: list[str]) -> dict[str, Any]:
    """Accuracy, macro F1, per-label scores, and a confusion matrix."""
    predicted = pipeline.predict(texts)
    label_order = list(LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=label_order, zero_division=0
    )
    matrix = confusion_matrix(labels, predicted, labels=label_order)
    return {
        "examples": len(labels),
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(
            f1_score(labels, predicted, labels=label_order, average="macro", zero_division=0)
        ),
        "per_label": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(label_order)
        },
        "confusion_matrix": {
            "labels": label_order,
            "note": "rows are true labels, columns are predicted labels",
            "matrix": matrix.tolist(),
        },
    }


def select_baseline(
    train_texts: list[str],
    train_labels: list[str],
    val_texts: list[str],
    val_labels: list[str],
    seed: int = DEFAULT_SEED,
    grid: list[dict[str, Any]] = BASELINE_GRID,
) -> tuple[Pipeline, dict[str, Any], list[dict[str, Any]]]:
    """Fit one baseline per setting and keep the best on validation macro F1."""
    return select_model(build_baseline, train_texts, train_labels, val_texts, val_labels,
                        seed=seed, grid=grid)


def select_network(
    train_texts: list[str],
    train_labels: list[str],
    val_texts: list[str],
    val_labels: list[str],
    seed: int = DEFAULT_SEED,
    grid: list[dict[str, Any]] = NETWORK_GRID,
) -> tuple[Pipeline, dict[str, Any], list[dict[str, Any]]]:
    """Fit one network per setting and keep the best on validation macro F1."""
    return select_model(build_network, train_texts, train_labels, val_texts, val_labels,
                        seed=seed, grid=grid)


def select_model(
    build: Callable[..., Pipeline],
    train_texts: list[str],
    train_labels: list[str],
    val_texts: list[str],
    val_labels: list[str],
    seed: int,
    grid: list[dict[str, Any]],
) -> tuple[Pipeline, dict[str, Any], list[dict[str, Any]]]:
    """Fit one pipeline per setting and keep the best on validation macro F1.

    Ties keep the earlier (simpler) setting. The chosen pipeline is trained on
    the training split only, so validation scores stay a fair estimate.
    """
    best: tuple[Pipeline, dict[str, Any]] | None = None
    best_score = -1.0
    candidates = []
    for params in grid:
        pipeline = build(seed=seed, **params).fit(train_texts, train_labels)
        metrics = evaluate(pipeline, val_texts, val_labels)
        candidates.append(
            {
                "params": _jsonable(params),
                "validation_accuracy": metrics["accuracy"],
                "validation_macro_f1": metrics["macro_f1"],
            }
        )
        if metrics["macro_f1"] > best_score:
            best, best_score = (pipeline, params), metrics["macro_f1"]

    assert best is not None, "grid must not be empty"
    return best[0], _jsonable(best[1]), candidates


def model_metadata(
    pipeline: Pipeline,
    *,
    model_type: str,
    params: dict[str, Any],
    seed: int,
    train_examples: int,
    dataset_sha256: str | None,
) -> dict[str, Any]:
    """Settings and versions needed to reproduce or explain a trained model."""
    return {
        "model_type": model_type,
        "params": params,
        "label_order": [str(label) for label in pipeline.classes_],
        "vocabulary_size": len(pipeline.named_steps["tfidf"].vocabulary_),
        "seed": seed,
        "train_examples": train_examples,
        "dataset_sha256": dataset_sha256,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": platform.python_version(),
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
    }


def save_model(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    model_path: Path | str = BASELINE_MODEL_PATH,
    metadata_path: Path | str = BASELINE_METADATA_PATH,
) -> None:
    model_path, metadata_path = Path(model_path), Path(metadata_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    write_json(metadata, metadata_path)


def load_model(model_path: Path | str = BASELINE_MODEL_PATH) -> Pipeline:
    model_path = Path(model_path)
    if not model_path.is_file():
        raise ModelError(f"Model not found: {model_path}. Run 'python train.py' first.")
    try:
        return joblib.load(model_path)
    except Exception as error:  # corrupted file or incompatible versions
        raise ModelError(f"Could not load model {model_path}: {error}") from error


def write_json(data: dict[str, Any], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _jsonable(params: dict[str, Any]) -> dict[str, Any]:
    """Convert tuples (such as ngram_range) to lists so params match their JSON form."""
    return {key: list(value) if isinstance(value, tuple) else value for key, value in params.items()}
