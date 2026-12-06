import unittest

import numpy as np
import pandas as pd

from src.inference import (
    ACTIONS,
    EXPLICIT_WORRY,
    REVIEW_ACTION,
    EmotionClassifier,
    parse_messages,
)
from src.prepare_data import stratify_splits
from src.preprocessing import build_vectorizer


class TestInference(unittest.TestCase):
    def test_explicit_worry_distinguishes_affirmation_from_negation(self):
        self.assertIsNotNone(
            EXPLICIT_WORRY.search("I hope you're well. I'm a little worried about you.")
        )
        for message in (
            "I'm not worried about you.",
            "Are you worried about me?",
            "He is worried about you.",
        ):
            with self.subTest(message=message):
                self.assertIsNone(EXPLICIT_WORRY.search(message))

    def test_parse_utf8_txt_and_csv(self):
        self.assertEqual(
            parse_messages(b"first message\n\nlast message\n", "data.txt"),
            ["first message", "", "last message"],
        )
        self.assertEqual(
            parse_messages(b'\xef\xbb\xbftext,id\n"hello, world",1\n', "data.CSV"),
            ["hello, world"],
        )

    def test_reject_invalid_files(self):
        cases = [
            (b"", "data.txt"),
            (b"message\na message", "data.csv"),
            (b"text\nfirst,extra", "data.csv"),
            (b"\xff", "data.txt"),
            (b"hello", "data.json"),
        ]
        for content, name in cases:
            with self.subTest(name=name, content=content), self.assertRaises(
                ValueError
            ):
                parse_messages(content, name)

    def test_batches_keep_invalid_rows_and_inference_order(self):
        class Model:
            def predict(self, sequences, **kwargs):
                self.sequences = sequences
                return np.array([[0.1, 0.9], [0.7, 0.3]])

        classifier = EmotionClassifier.__new__(EmotionClassifier)
        classifier.config = {"padding_id": 0, "oov_id": 1, "max_length": 3}
        classifier.labels = ["sadness", "joy"]
        classifier.model = Model()
        classifier.vectorizer = build_vectorizer(
            pd.Series(["not happy today", "very sad"]), 3
        )
        results = classifier.predict(
            ["", "happy", "xx yy", "NOT happy today zz", "very zz sad"]
        )
        self.assertEqual(
            [result.get("emotion") for result in results],
            [None, None, None, "joy", "sadness"],
        )
        self.assertTrue(all("error" in result for result in results[:3]))
        self.assertTrue(results[3]["truncated"])
        self.assertEqual(results[4]["oov"], 1)
        np.testing.assert_array_equal(
            classifier.model.sequences,
            classifier.vectorizer(
                np.array(["not happy today zz", "very zz sad"])
            ).numpy(),
        )

    def test_stratified_split_preserves_sizes_and_has_no_overlap(self):
        frames = dict(
            zip(
                ("train", "validation", "test"),
                [
                    pd.DataFrame(
                        {
                            "label": [0, 1] * size,
                            "normalized_text": [f"{name}-{i}" for i in range(2 * size)],
                        }
                    )
                    for name, size in (("train", 12), ("validation", 4), ("test", 4))
                ],
            )
        )
        split = stratify_splits(frames)
        self.assertEqual(
            {key: len(value) for key, value in split.items()},
            {key: len(value) for key, value in frames.items()},
        )
        for frame in split.values():
            self.assertEqual(frame["label"].value_counts().nunique(), 1)
        self.assertTrue(pd.concat(split.values())["normalized_text"].is_unique)

    def test_uncertain_joy_is_routed_to_review(self):
        class Model:
            def predict(self, sequences, **kwargs):
                return np.array([[0.423, 0.473, 0.104], [0.2, 0.2, 0.6]])

        classifier = EmotionClassifier.__new__(EmotionClassifier)
        classifier.config = {"padding_id": 0, "oov_id": 1, "max_length": 5}
        classifier.labels = ["anger", "joy", "fear"]
        classifier.model = Model()
        classifier.vectorizer = build_vectorizer(
            pd.Series(["i am a little worried"]), 5
        )
        uncertain, clear = classifier.predict(["i am a little worried"] * 2)
        self.assertEqual(uncertain["emotion"], "joy")
        self.assertTrue(uncertain["needs_review"])
        self.assertEqual(uncertain["action"], REVIEW_ACTION)
        self.assertFalse(clear["needs_review"])
        self.assertEqual(clear["action"], ACTIONS["fear"])
