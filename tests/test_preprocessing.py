import unittest
import pandas as pd
import numpy as np

from src.preprocessing import (
    clean_dataset,
    prevent_data_leakage,
    normalize_text,
    determine_max_length,
    tokenize_sentences,
    build_vectorizer,
    encode_texts,
    encode_dataset,
    get_oov_rate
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

class TestTextEncoding(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.texts = pd.Series([
            "i feel happy",
            "i feel sad",
            "i am happy"
        ])

        cls.vectorizer = build_vectorizer(
            cls.texts,
            max_length=5
        )

    def test_max_length(self):
        self.assertEqual(
            determine_max_length(self.texts), 3
        )

    def test_word_tokenization(self):
        self.assertEqual(
            tokenize_sentences(
                pd.Series(["i feel happy"])
            ),
            [["i", "feel", "happy"]]
        )

    def test_reserved_tokens(self):
        self.assertEqual(
            self.vectorizer.get_vocabulary()[:2],
            ["", "[UNK]"]
        )

    def test_sequence_shape(self):
        X = encode_texts(
            self.texts, self.vectorizer
        )

        self.assertEqual(X.shape, (3, 5))

    def test_padding(self):
        X = encode_texts(
            pd.Series(["happy"]),
            self.vectorizer
        )

        self.assertTrue(np.all(X[0, 1:] == 0))

    def test_unknown_word(self):
        X = encode_texts(
            pd.Series(["unseenword"]),
            self.vectorizer
        )

        self.assertEqual(X[0, 0], 1)

    def test_truncation(self):
        X = encode_texts(
            pd.Series(["happy " * 10]),
            self.vectorizer
        )

        self.assertEqual(X.shape, (1, 5))

        self.assertTrue(np.all(X[0] != 0))

    def test_oov_rate(self):
        X = np.array([[2, 1, 3, 0]])

        self.assertAlmostEqual(
            get_oov_rate(X), 100 / 3
        )

    def test_label_preservation(self):
        df = pd.DataFrame({
            "normalized_text": self.texts,
            "label": [1, 0, 1]
        })

        X, y = encode_dataset(
            df, self.vectorizer
        )

        self.assertEqual(y.tolist(), [1, 0, 1])
        self.assertEqual(len(X), len(y))

    def test_vocabulary_unchanged(self):
        before = self.vectorizer.get_vocabulary()

        encode_texts(
            pd.Series(["completelyunseenword"]),
            self.vectorizer
        )

        after = self.vectorizer.get_vocabulary()

        self.assertEqual(before, after)

if __name__ == "__main__":
    unittest.main()
