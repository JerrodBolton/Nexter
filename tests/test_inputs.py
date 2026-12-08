import unittest

from src.inputs import MAX_MESSAGE_LENGTH, MessageError, clean_message


class CleanMessageTests(unittest.TestCase):
    def test_strips_and_collapses_whitespace(self):
        self.assertEqual(clean_message("  Remind me \n to   study  "), "Remind me to study")

    def test_empty_and_whitespace_only_are_rejected(self):
        for message in ["", "   ", "\n\t", None]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(MessageError, "type a message"):
                    clean_message(message)

    def test_overlong_message_is_rejected(self):
        with self.assertRaisesRegex(MessageError, "under 500 characters"):
            clean_message("a" * (MAX_MESSAGE_LENGTH + 1))

    def test_message_at_limit_is_accepted(self):
        self.assertEqual(len(clean_message("a" * MAX_MESSAGE_LENGTH)), MAX_MESSAGE_LENGTH)


if __name__ == "__main__":
    unittest.main()
