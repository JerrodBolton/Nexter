"""Load, validate, and split the labeled intent dataset.

Uses only the Python standard library so the data can be prepared before
the machine-learning dependencies are installed.

Run from the project folder to create the train/validation/test splits:

    python -m src.data
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

LABELS: tuple[str, ...] = ("reminder", "learning_help", "planning", "motivation")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_PATH = DATA_DIR / "intents.csv"
SPLITS_DIR = DATA_DIR / "splits"

DEFAULT_SEED = 42
SPLIT_RATIOS: dict[str, float] = {"train": 0.70, "validation": 0.15, "test": 0.15}

REQUIRED_COLUMNS = ("text", "label")


class DatasetError(ValueError):
    """Raised when a dataset file is missing or contains invalid rows."""


@dataclass(frozen=True)
class Example:
    text: str
    label: str
    # Examples that share a group (for example, paraphrases of one request)
    # are always placed in the same split.
    group: str


@dataclass(frozen=True)
class LoadedDataset:
    examples: list[Example]
    duplicates_removed: int


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation, and collapse whitespace.

    Used to detect duplicates such as "Remind me!" and "remind me".
    """
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def load_dataset(path: Path | str = DATASET_PATH) -> LoadedDataset:
    """Read a CSV with ``text`` and ``label`` columns (and optionally ``group``).

    Rows are stripped of surrounding whitespace. Exact duplicates (after
    normalization) with the same label are dropped; duplicates with different
    labels are reported as errors so they can be fixed by hand.
    """
    path = Path(path)
    if not path.is_file():
        raise DatasetError(
            f"Dataset not found: {path}. Create it with 'text' and 'label' columns."
        )

    examples: list[Example] = []
    seen: dict[str, tuple[str, int]] = {}
    group_labels: dict[str, tuple[str, int]] = {}
    duplicates = 0

    # utf-8-sig accepts files saved with a byte-order mark (common on Windows).
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        missing = [c for c in REQUIRED_COLUMNS if c not in columns]
        if missing:
            raise DatasetError(f"{path}: missing column(s): {', '.join(missing)}")

        # Line 1 is the header.
        for line_no, row in enumerate(reader, start=2):
            text = (row.get("text") or "").strip()
            label = (row.get("label") or "").strip()
            key = normalize_text(text)

            if not key:
                raise DatasetError(f"{path}, line {line_no}: text is empty")
            if label not in LABELS:
                raise DatasetError(
                    f"{path}, line {line_no}: unknown label {label!r}; "
                    f"expected one of {', '.join(LABELS)}"
                )

            if key in seen:
                first_label, first_line = seen[key]
                if first_label != label:
                    raise DatasetError(
                        f"{path}, line {line_no}: same text as line {first_line} "
                        f"but labeled {label!r} instead of {first_label!r}"
                    )
                duplicates += 1
                continue
            seen[key] = (label, line_no)

            group = (row.get("group") or "").strip() or key
            if group in group_labels and group_labels[group][0] != label:
                raise DatasetError(
                    f"{path}, line {line_no}: group {group!r} mixes labels "
                    f"{group_labels[group][0]!r} (line {group_labels[group][1]}) "
                    f"and {label!r}"
                )
            group_labels.setdefault(group, (label, line_no))

            examples.append(Example(text=text, label=label, group=group))

    if not examples:
        raise DatasetError(f"{path}: no examples found")
    return LoadedDataset(examples=examples, duplicates_removed=duplicates)


def split_dataset(
    examples: list[Example],
    seed: int = DEFAULT_SEED,
    ratios: dict[str, float] = SPLIT_RATIOS,
) -> dict[str, list[Example]]:
    """Split examples into stratified, group-aware splits.

    Each label is divided separately so every split keeps roughly the same
    category balance, and whole groups are assigned together so paraphrases
    never appear on both sides of a split. The same seed always produces
    the same splits, regardless of the row order in the file.
    """
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1, got {sum(ratios.values())}")

    rng = random.Random(seed)
    splits: dict[str, list[Example]] = {name: [] for name in ratios}

    groups_by_label: dict[str, dict[str, list[Example]]] = defaultdict(dict)
    for example in examples:
        groups_by_label[example.label].setdefault(example.group, []).append(example)

    for label in LABELS:
        groups = groups_by_label.get(label, {})
        if len(groups) < len(ratios):
            raise DatasetError(
                f"Label {label!r} has {len(groups)} group(s); at least "
                f"{len(ratios)} are needed to place it in every split"
            )

        group_lists = [groups[name] for name in sorted(groups)]
        rng.shuffle(group_lists)
        # Place larger groups first so smaller ones can even out the counts.
        group_lists.sort(key=len, reverse=True)

        total = sum(len(g) for g in group_lists)
        targets = {name: ratio * total for name, ratio in ratios.items()}
        counts = {name: 0 for name in ratios}
        for group in group_lists:
            # Give the group to the split furthest below its target.
            name = max(ratios, key=lambda s: targets[s] - counts[s])
            splits[name].extend(group)
            counts[name] += len(group)

    for split in splits.values():
        rng.shuffle(split)
    return splits


def dataset_fingerprint(path: Path | str) -> str:
    """SHA-256 of the dataset file, recorded as its version."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def label_counts(examples: list[Example]) -> dict[str, int]:
    counts = Counter(example.label for example in examples)
    return {label: counts.get(label, 0) for label in LABELS}


def write_examples(examples: list[Example], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "label", "group"])
        for example in examples:
            writer.writerow([example.text, example.label, example.group])


def save_splits(
    splits: dict[str, list[Example]],
    out_dir: Path | str = SPLITS_DIR,
    *,
    seed: int,
    source: Path | str,
    duplicates_removed: int = 0,
) -> Path:
    """Write one CSV per split plus ``split_info.json`` describing them."""
    out_dir = Path(out_dir)
    for name, examples in splits.items():
        write_examples(examples, out_dir / f"{name}.csv")

    info = {
        "source": Path(source).name,
        "source_sha256": dataset_fingerprint(source),
        "seed": seed,
        "ratios": SPLIT_RATIOS,
        "labels": list(LABELS),
        "duplicates_removed": duplicates_removed,
        "counts": {
            name: {"total": len(examples), "by_label": label_counts(examples)}
            for name, examples in splits.items()
        },
    }
    info_path = out_dir / "split_info.json"
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info_path


def load_split(name: str, splits_dir: Path | str = SPLITS_DIR) -> list[Example]:
    """Load a saved split ("train", "validation" or "test")."""
    if name not in SPLIT_RATIOS:
        raise ValueError(f"Unknown split {name!r}; expected one of {', '.join(SPLIT_RATIOS)}")
    path = Path(splits_dir) / f"{name}.csv"
    if not path.is_file():
        raise DatasetError(f"Split not found: {path}. Run 'python -m src.data' first.")
    return load_dataset(path).examples


def texts_and_labels(examples: list[Example]) -> tuple[list[str], list[str]]:
    """Separate examples into the inputs and targets a model expects."""
    return [e.text for e in examples], [e.label for e in examples]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the dataset and save its splits.")
    parser.add_argument("--data", type=Path, default=DATASET_PATH, help="labeled CSV file")
    parser.add_argument("--out", type=Path, default=SPLITS_DIR, help="folder for the splits")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    args = parser.parse_args(argv)

    try:
        loaded = load_dataset(args.data)
        splits = split_dataset(loaded.examples, seed=args.seed)
    except DatasetError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    info_path = save_splits(
        splits,
        args.out,
        seed=args.seed,
        source=args.data,
        duplicates_removed=loaded.duplicates_removed,
    )

    print(f"Loaded {len(loaded.examples)} examples "
          f"({loaded.duplicates_removed} duplicate(s) removed).")
    header = f"{'split':<12}" + "".join(f"{label:>15}" for label in LABELS) + f"{'total':>8}"
    print(header)
    for name, examples in splits.items():
        counts = label_counts(examples)
        print(f"{name:<12}" + "".join(f"{counts[l]:>15}" for l in LABELS)
              + f"{len(examples):>8}")
    print(f"Saved splits and {info_path.name} to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
