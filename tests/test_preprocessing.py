import unittest
import pandas as pd
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory

from src.preprocessing import (
    clean_dataset,
    prevent_data_leakage,
    normalize_text,
    determine_max_length,
    tokenize_sentences,
    build_vectorizer,
    encode_texts,
    encode_dataset,
    get_oov_rate,
    calculate_class_weights,
    save_json,
    load_json,
    get_file_hash,
    save_preprocessing_artifacts,
    load_preprocessing_artifacts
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
        df = pd.DataFrame({"normalized_text": ["happy", "happy"], "label": [1, 1]})

        result = clean_dataset(df)

        self.assertEqual(len(result), 1)

    def test_remove_conflicting_labels(self):
        df = pd.DataFrame(
            {"normalized_text": ["strange", "strange", "happy"], "label": [4, 5, 1]}
        )

        result = clean_dataset(df)

        self.assertEqual(result["normalized_text"].tolist(), ["happy"])

    def test_remove_invalid_messages(self):
        df = pd.DataFrame({"normalized_text": ["", None, "happy"], "label": [0, 0, 1]})

        result = clean_dataset(df)

        self.assertEqual(len(result), 1)

    def test_prevent_data_leakage(self):

        def make_df(texts):
            return pd.DataFrame({"normalized_text": texts, "label": [1] * len(texts)})

        splits = {
            "train": make_df(["a", "b", "c"]),
            "validation": make_df(["b", "d"]),
            "test": make_df(["c", "d", "e"]),
        }

        result = prevent_data_leakage(splits)

        self.assertEqual(result["train"]["normalized_text"].tolist(), ["a"])

        self.assertEqual(result["validation"]["normalized_text"].tolist(), ["b"])

        self.assertEqual(result["test"]["normalized_text"].tolist(), ["c", "d", "e"])


class TestTextEncoding(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.texts = pd.Series(["i feel happy", "i feel sad", "i am happy"])

        cls.vectorizer = build_vectorizer(cls.texts, max_length=5)

    def test_max_length(self):
        self.assertEqual(determine_max_length(self.texts), 3)

    def test_word_tokenization(self):
        self.assertEqual(
            tokenize_sentences(pd.Series(["i feel happy"])), [["i", "feel", "happy"]]
        )

    def test_reserved_tokens(self):
        self.assertEqual(self.vectorizer.get_vocabulary()[:2], ["", "[UNK]"])

    def test_sequence_shape(self):
        X = encode_texts(self.texts, self.vectorizer)

        self.assertEqual(X.shape, (3, 5))

    def test_padding(self):
        X = encode_texts(pd.Series(["happy"]), self.vectorizer)

        self.assertTrue(np.all(X[0, 1:] == 0))

    def test_unknown_word(self):
        X = encode_texts(pd.Series(["unseenword"]), self.vectorizer)

        self.assertEqual(X[0, 0], 1)

    def test_truncation(self):
        X = encode_texts(pd.Series(["happy " * 10]), self.vectorizer)

        self.assertEqual(X.shape, (1, 5))

        self.assertTrue(np.all(X[0] != 0))

    def test_oov_rate(self):
        X = np.array([[2, 1, 3, 0]])

        self.assertAlmostEqual(get_oov_rate(X), 100 / 3)

    def test_label_preservation(self):
        df = pd.DataFrame({"normalized_text": self.texts, "label": [1, 0, 1]})

        X, y = encode_dataset(df, self.vectorizer)

        self.assertEqual(y.tolist(), [1, 0, 1])
        self.assertEqual(len(X), len(y))

    def test_vocabulary_unchanged(self):
        before = self.vectorizer.get_vocabulary()

        encode_texts(pd.Series(["completelyunseenword"]), self.vectorizer)

        after = self.vectorizer.get_vocabulary()

        self.assertEqual(before, after)


class TestClassWeights(unittest.TestCase):

    def test_balanced_classes(self):

        labels = np.array([0, 0, 1, 1])

        weights = calculate_class_weights(
            labels,
            num_classes=2
        )

        self.assertEqual(
            weights,
            {0: 1.0, 1: 1.0}
        )

    def test_imbalanced_classes(self):

        labels = np.array([0, 0, 0, 1])

        weights = calculate_class_weights(
            labels,
            num_classes=2
        )

        self.assertAlmostEqual(
            weights[0],
            2 / 3
        )

        self.assertAlmostEqual(
            weights[1],
            2.0
        )


class TestArtifactPersistence(unittest.TestCase):

    def test_json_roundtrip_and_checksum(self):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "test.json"

            data = {
                "vocabulary": [
                    "", "[UNK]", "happy"
                ]
            }

            save_json(data, path)

            original_hash = get_file_hash(path)

            self.assertEqual(
                load_json(path),
                data
            )

            save_json({"changed": True}, path)

            self.assertNotEqual(
                original_hash,
                get_file_hash(path)
            )

    def test_preprocessing_roundtrip(self):

        df = pd.DataFrame({
            "text": ["happy", "sad"],
            "normalized_text": ["happy", "sad"],
            "label": [0, 1]
        })

        vectorizer = build_vectorizer(
            df["normalized_text"],
            max_length=3
        )

        X, y = encode_dataset(df, vectorizer)

        arrays = {
            "X_train": X,
            "y_train": y,
            "X_val": X,
            "y_val": y,
            "X_test": X,
            "y_test": y
        }

        splits = {
            "train": df,
            "validation": df,
            "test": df
        }

        with TemporaryDirectory() as directory:

            root = Path(directory)

            save_preprocessing_artifacts(
                project_root=root,
                dataframes=splits,
                arrays=arrays,
                train_tokens=[["happy"], ["sad"]],
                vectorizer=vectorizer,
                label_names=["joy", "sadness"],
                class_weights={0: 1.0, 1: 1.0}
            )

            loaded = load_preprocessing_artifacts(
                root
            )

            self.assertEqual(
                loaded["vocabulary"],
                vectorizer.get_vocabulary()
            )

            for name, original in arrays.items():

                np.testing.assert_array_equal(
                    loaded[name],
                    original
                )

            restored = encode_texts(
                df["normalized_text"],
                loaded["vectorizer"]
            )

            np.testing.assert_array_equal(
                restored,
                X
            )   

if __name__ == "__main__":
    unittest.main()
