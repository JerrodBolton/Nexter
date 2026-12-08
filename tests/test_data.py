import json
import tempfile
import unittest
from pathlib import Path

from src.data import (
    DATASET_PATH,
    LABELS,
    DatasetError,
    Example,
    label_counts,
    load_dataset,
    load_split,
    normalize_text,
    save_splits,
    split_dataset,
)


class TempCsvMixin:
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write_csv(self, content: str, name: str = "data.csv") -> Path:
        path = self.tmp / name
        path.write_text(content, encoding="utf-8")
        return path


class LoadDatasetTests(TempCsvMixin, unittest.TestCase):
    def test_strips_whitespace_and_removes_duplicates(self):
        path = self.write_csv(
            "text,label\n"
            "  Remind me to study  ,reminder\n"
            "remind me to STUDY!,reminder\n"
            "Explain loops,learning_help\n"
        )
        loaded = load_dataset(path)
        self.assertEqual([e.text for e in loaded.examples], ["Remind me to study", "Explain loops"])
        self.assertEqual(loaded.duplicates_removed, 1)

    def test_missing_file_gives_clear_error(self):
        with self.assertRaisesRegex(DatasetError, "Dataset not found"):
            load_dataset(self.tmp / "nope.csv")

    def test_missing_column(self):
        path = self.write_csv("message,label\nhi,reminder\n")
        with self.assertRaisesRegex(DatasetError, "missing column"):
            load_dataset(path)

    def test_unknown_label_reports_line(self):
        path = self.write_csv("text,label\nHello,reminder\nHi there,greeting\n")
        with self.assertRaisesRegex(DatasetError, "line 3: unknown label 'greeting'"):
            load_dataset(path)

    def test_whitespace_only_text_is_rejected(self):
        path = self.write_csv("text,label\n   ,reminder\n")
        with self.assertRaisesRegex(DatasetError, "line 2: text is empty"):
            load_dataset(path)

    def test_conflicting_duplicate_labels_are_rejected(self):
        path = self.write_csv("text,label\nPlan my day,planning\nplan my day,reminder\n")
        with self.assertRaisesRegex(DatasetError, "same text as line 2"):
            load_dataset(path)

    def test_group_column_is_used_when_present(self):
        path = self.write_csv(
            "text,label,group\n"
            "Remind me to study,reminder,study\n"
            "Please remind me to study,reminder,study\n"
            "Explain loops,learning_help,\n"
        )
        groups = [e.group for e in load_dataset(path).examples]
        self.assertEqual(groups, ["study", "study", "explain loops"])

    def test_group_with_mixed_labels_is_rejected(self):
        path = self.write_csv("text,label,group\nA,reminder,g\nB,planning,g\n")
        with self.assertRaisesRegex(DatasetError, "mixes labels"):
            load_dataset(path)

    def test_normalize_text(self):
        self.assertEqual(normalize_text("  What's   UP?! "), "what s up")


def make_examples(per_label: int = 20) -> list[Example]:
    return [
        Example(text=f"{label} example {i}", label=label, group=f"{label}-{i}")
        for label in LABELS
        for i in range(per_label)
    ]


class SplitDatasetTests(TempCsvMixin, unittest.TestCase):
    def test_splits_cover_every_example_once(self):
        examples = make_examples()
        splits = split_dataset(examples, seed=1)
        combined = [e for split in splits.values() for e in split]
        self.assertCountEqual(combined, examples)

    def test_splits_are_stratified(self):
        splits = split_dataset(make_examples(20), seed=1)
        for label in LABELS:
            self.assertEqual(label_counts(splits["train"])[label], 14)
            self.assertEqual(label_counts(splits["validation"])[label], 3)
            self.assertEqual(label_counts(splits["test"])[label], 3)

    def test_same_seed_gives_same_splits_regardless_of_order(self):
        examples = make_examples()
        first = split_dataset(examples, seed=7)
        second = split_dataset(list(reversed(examples)), seed=7)
        for name in first:
            self.assertCountEqual(first[name], second[name])

    def test_groups_stay_together(self):
        examples = make_examples(10) + [
            Example("Please remind me about reminder example 0", "reminder", "reminder-0"),
            Example("Reminder example 0 again", "reminder", "reminder-0"),
        ]
        splits = split_dataset(examples, seed=3)
        holders = {name for name, split in splits.items()
                   if any(e.group == "reminder-0" for e in split)}
        self.assertEqual(len(holders), 1)

    def test_too_few_groups_is_an_error(self):
        examples = [Example("a", "reminder", "a"), Example("b", "reminder", "b")]
        with self.assertRaisesRegex(DatasetError, "at least 3"):
            split_dataset(examples)

    def test_save_and_reload_splits(self):
        source = self.write_csv("text,label\nx,reminder\n", name="source.csv")
        splits = split_dataset(make_examples(), seed=5)
        info_path = save_splits(splits, self.tmp / "splits", seed=5, source=source)

        info = json.loads(info_path.read_text(encoding="utf-8"))
        self.assertEqual(info["seed"], 5)
        self.assertEqual(info["counts"]["train"]["total"], len(splits["train"]))
        self.assertEqual(load_split("test", self.tmp / "splits"), splits["test"])

    def test_missing_split_gives_clear_error(self):
        with self.assertRaisesRegex(DatasetError, "python -m src.data"):
            load_split("train", self.tmp)


class ProjectDatasetTests(unittest.TestCase):
    def test_project_dataset_meets_minimum_size(self):
        counts = label_counts(load_dataset(DATASET_PATH).examples)
        for label in LABELS:
            self.assertGreaterEqual(counts[label], 50, label)


if __name__ == "__main__":
    unittest.main()
