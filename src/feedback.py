"""Store user corrections separately from the training data.

Saving a correction never changes the active model. Corrections are reviewed
by hand and only added to the training data before a deliberate retraining.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

from src.data import DATA_DIR, LABELS
from src.inputs import clean_message

FEEDBACK_PATH = DATA_DIR / "feedback" / "corrections.csv"
FIELDS = ["timestamp", "text", "predicted_label", "corrected_label", "confidence", "model"]


def save_correction(
    text: str,
    predicted_label: str,
    corrected_label: str,
    confidence: float,
    model: str,
    path: Path | str = FEEDBACK_PATH,
) -> dict[str, str]:
    """Append one correction to the feedback CSV and return the saved row."""
    for name, label in (("predicted", predicted_label), ("corrected", corrected_label)):
        if label not in LABELS:
            raise ValueError(f"Unknown {name} label {label!r}")

    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "text": clean_message(text),
        "predicted_label": predicted_label,
        "corrected_label": corrected_label,
        "confidence": f"{confidence:.4f}",
        "model": model,
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.is_file() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return row


def load_corrections(path: Path | str = FEEDBACK_PATH) -> list[dict[str, str]]:
    """All saved corrections, oldest first; empty if none have been saved."""
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))
