import unittest

from src.preprocessing import normalize_text


class TestNormalizeText(unittest.TestCase):

    def test_lowercase(self):
        self.assertEqual(normalize_text("HAPPY"), "happy")

    def test_punctuation(self):
        self.assertEqual(normalize_text("happy!!!"), "happy")

    def test_negation(self):
        self.assertEqual(normalize_text("I DON'T feel happy"), "i do not feel happy")

    def test_informal_negation(self):
        self.assertEqual(normalize_text("i didnt feel safe"), "i did not feel safe")

    def test_whitespace(self):
        self.assertEqual(normalize_text("  i    feel   happy  "), "i feel happy")

    def test_empty_text(self):
        self.assertEqual(normalize_text("!!!"), "")

    def test_idempotence(self):
        text = "I DON'T feel happy!!!"
        normalized = normalize_text(text)

        self.assertEqual(normalize_text(normalized), normalized)


if __name__ == "__main__":
    unittest.main()
