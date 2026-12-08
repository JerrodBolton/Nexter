import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.data import LABELS

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None

TRAIN = [
    ("Remind me to study tonight", "reminder"),
    ("Remind me to call the bank", "reminder"),
    ("Don't let me forget my appointment", "reminder"),
    ("Explain how recursion works", "learning_help"),
    ("What is a hash table", "learning_help"),
    ("Explain binary search", "learning_help"),
    ("Help me plan my week", "planning"),
    ("Organize my study schedule", "planning"),
    ("Plan my exam revision", "planning"),
    ("I need encouragement to keep going", "motivation"),
    ("I feel like giving up", "motivation"),
    ("Give me a pep talk", "motivation"),
]


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn is not installed")
class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src import classifier

        cls.classifier = classifier
        cls.texts = [text for text, _ in TRAIN]
        cls.labels = [label for _, label in TRAIN]

    def test_baseline_predicts_known_labels(self):
        pipeline = self.classifier.build_baseline().fit(self.texts, self.labels)
        predictions = pipeline.predict(["Remind me to email my teacher", "Explain recursion"])
        self.assertTrue(set(predictions) <= set(LABELS))
        self.assertEqual(sorted(pipeline.classes_), sorted(LABELS))

    def test_evaluate_reports_all_labels(self):
        pipeline = self.classifier.build_baseline().fit(self.texts, self.labels)
        metrics = self.classifier.evaluate(pipeline, self.texts, self.labels)
        self.assertEqual(set(metrics["per_label"]), set(LABELS))
        matrix = metrics["confusion_matrix"]["matrix"]
        self.assertEqual(len(matrix), len(LABELS))
        self.assertEqual(sum(map(sum, matrix)), len(self.texts))
        self.assertGreaterEqual(metrics["accuracy"], 0.0)

    def test_select_baseline_tries_every_setting(self):
        pipeline, params, candidates = self.classifier.select_baseline(
            self.texts, self.labels, self.texts, self.labels
        )
        self.assertEqual(len(candidates), len(self.classifier.BASELINE_GRID))
        self.assertIn(params, [c["params"] for c in candidates])
        self.assertIsNotNone(pipeline.predict(["Plan my day"]))

    def test_save_and_load_round_trip(self):
        pipeline = self.classifier.build_baseline().fit(self.texts, self.labels)
        metadata = self.classifier.model_metadata(
            pipeline, model_type="test", params={}, seed=1,
            train_examples=len(self.texts), dataset_sha256=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.joblib"
            self.classifier.save_model(pipeline, metadata, model_path, Path(tmp) / "meta.json")
            loaded = self.classifier.load_model(model_path)
        message = ["Help me organize my week"]
        self.assertEqual(list(loaded.predict(message)), list(pipeline.predict(message)))

    def test_predict_returns_label_and_scores(self):
        pipeline = self.classifier.build_baseline().fit(self.texts, self.labels)
        prediction = self.classifier.predict(pipeline, "  Remind me to study  ")
        self.assertEqual(prediction.text, "Remind me to study")
        self.assertEqual(list(prediction.scores), list(LABELS))
        self.assertAlmostEqual(sum(prediction.scores.values()), 1.0, places=6)
        self.assertEqual(prediction.confidence, max(prediction.scores.values()))
        self.assertEqual(prediction.label, max(prediction.scores, key=prediction.scores.get))
        self.assertGreater(prediction.known_terms, 0)

    def test_predict_flags_unknown_words(self):
        pipeline = self.classifier.build_baseline().fit(self.texts, self.labels)
        self.assertEqual(self.classifier.predict(pipeline, "zxqv blorp").known_terms, 0)

    def test_predict_rejects_empty_message(self):
        from src.inputs import MessageError

        pipeline = self.classifier.build_baseline().fit(self.texts, self.labels)
        with self.assertRaises(MessageError):
            self.classifier.predict(pipeline, "   ")

    def test_network_predicts_known_labels_with_probabilities(self):
        pipeline = self.classifier.build_network(hidden_units=8).fit(self.texts, self.labels)
        self.assertEqual(sorted(pipeline.classes_), sorted(LABELS))
        prediction = self.classifier.predict(pipeline, "Remind me to call my mom")
        self.assertIn(prediction.label, LABELS)
        self.assertAlmostEqual(sum(prediction.scores.values()), 1.0, places=6)
        self.assertEqual(pipeline.named_steps["classifier"].hidden_layer_sizes, (8,))

    def test_network_is_reproducible_with_same_seed(self):
        message = ["Help me plan my revision"]
        first = self.classifier.build_network(seed=7).fit(self.texts, self.labels)
        second = self.classifier.build_network(seed=7).fit(self.texts, self.labels)
        self.assertEqual(first.predict_proba(message).tolist(),
                         second.predict_proba(message).tolist())

    def test_select_network_tries_every_setting(self):
        grid = [
            {"ngram_range": (1, 1), "hidden_units": 8, "alpha": 0.01},
            {"ngram_range": (1, 2), "hidden_units": 8, "alpha": 0.01},
        ]
        pipeline, params, candidates = self.classifier.select_network(
            self.texts, self.labels, self.texts, self.labels, grid=grid
        )
        self.assertEqual(len(candidates), len(grid))
        self.assertIn(params, [c["params"] for c in candidates])
        self.assertIsNotNone(pipeline.predict(["Plan my day"]))

    def test_missing_model_gives_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(self.classifier.ModelError, "python train.py"):
                self.classifier.load_model(Path(tmp) / "missing.joblib")


if __name__ == "__main__":
    unittest.main()
