import unittest
import pandas as pd

from src.preprocessing import (
    clean_dataset,
    prevent_data_leakage,
    normalize_text
)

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

class TestDataCleaning(unittest.TestCase):

    def test_remove_duplicates(self):
        df = pd.DataFrame({
            "normalized_text": ["happy", "happy"],
            "label": [1, 1]
        })

        result = clean_dataset(df)

        self.assertEqual(len(result), 1)

    def test_remove_conflicting_labels(self):
        df = pd.DataFrame({
            "normalized_text": ["strange", "strange", "happy"],
            "label": [4, 5, 1]
        })

        result = clean_dataset(df)

        self.assertEqual(
            result["normalized_text"].tolist(),
            ["happy"]
        )

    def test_remove_invalid_messages(self):
        df = pd.DataFrame({
            "normalized_text": ["", None, "happy"],
            "label": [0, 0, 1]
        })

        result = clean_dataset(df)

        self.assertEqual(len(result), 1)

    def test_prevent_data_leakage(self):

        def make_df(texts):
            return pd.DataFrame({
                "normalized_text": texts,
                "label": [1] * len(texts)
            })

        splits = {
            "train": make_df(["a", "b", "c"]),
            "validation": make_df(["b", "d"]),
            "test": make_df(["c", "d", "e"])
        }

        result = prevent_data_leakage(splits)

        self.assertEqual(
            result["train"]["normalized_text"].tolist(),
            ["a"]
        )

        self.assertEqual(
            result["validation"]["normalized_text"].tolist(),
            ["b"]
        )

        self.assertEqual(
            result["test"]["normalized_text"].tolist(),
            ["c", "d", "e"]
        )

if __name__ == "__main__":
    unittest.main()
