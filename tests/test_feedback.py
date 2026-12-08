import tempfile
import unittest
from pathlib import Path

from src.feedback import load_corrections, save_correction
from src.inputs import MessageError


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "feedback" / "corrections.csv"

    def tearDown(self):
        self._tmp.cleanup()

    def test_corrections_persist_and_append(self):
        save_correction("I'm exhausted", "planning", "motivation", 0.61234, "baseline", self.path)
        save_correction("  Plan my day ", "reminder", "planning", 0.4, "baseline", self.path)

        rows = load_corrections(self.path)  # a fresh read, as after an app restart
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["text"], "I'm exhausted")
        self.assertEqual(rows[0]["corrected_label"], "motivation")
        self.assertEqual(rows[0]["confidence"], "0.6123")
        self.assertEqual(rows[1]["text"], "Plan my day")
        self.assertTrue(rows[1]["timestamp"])

    def test_header_written_once(self):
        for _ in range(3):
            save_correction("hi", "reminder", "planning", 0.5, "baseline", self.path)
        self.assertEqual(self.path.read_text(encoding="utf-8").count("timestamp"), 1)

    def test_unknown_label_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown corrected label"):
            save_correction("hi", "reminder", "greeting", 0.5, "baseline", self.path)
        self.assertFalse(self.path.exists())

    def test_empty_text_is_rejected(self):
        with self.assertRaises(MessageError):
            save_correction("   ", "reminder", "planning", 0.5, "baseline", self.path)

    def test_no_file_means_no_corrections(self):
        self.assertEqual(load_corrections(self.path), [])


if __name__ == "__main__":
    unittest.main()
