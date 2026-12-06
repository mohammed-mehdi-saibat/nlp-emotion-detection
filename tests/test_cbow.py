from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from tensorflow import keras

from src.embeddings import (
    build_embedding_matrix,
    build_pretrained_embedding,
    get_embedding_coverage,
    train_word2vec,
)
from src.models import build_lstm, build_simple_rnn


class TestCbow(unittest.TestCase):
    def test_aligned_matrix_and_classifiers(self):
        vectors = train_word2vec(
            [["happy", "today"], ["sad", "today"]],
            "cbow",
            {"vector_size": 4, "min_count": 1, "epochs": 1},
        )
        vocabulary = ["", "[UNK]", "today", "missing", "happy"]
        matrix = build_embedding_matrix(vocabulary, vectors, embedding_dim=4)
        self.assertEqual(matrix.shape, (5, 4))
        self.assertEqual(matrix.dtype, np.float32)
        np.testing.assert_array_equal(matrix[0], np.zeros(4))
        np.testing.assert_array_equal(matrix[2], vectors.wv["today"])
        np.testing.assert_array_equal(matrix[4], vectors.wv["happy"])
        np.testing.assert_array_equal(matrix, build_embedding_matrix(vocabulary, vectors, 4))
        self.assertTrue(np.any(matrix[1]))
        self.assertTrue(np.any(matrix[3]))

        inputs = np.array([[2, 1, 0], [4, 3, 0]], dtype=np.int32)
        for builder in (build_simple_rnn, build_lstm):
            with self.subTest(builder=builder.__name__), TemporaryDirectory() as directory:
                embedding = build_pretrained_embedding(matrix)
                model = builder(embedding, 3, 4, 0.2, 6)
                probabilities = model(inputs).numpy()
                self.assertTrue(embedding.trainable)
                np.testing.assert_array_equal(embedding.compute_mask(inputs), inputs != 0)
                np.testing.assert_array_equal(embedding.get_weights()[0], matrix)
                self.assertEqual(probabilities.shape, (2, 6))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
                path = Path(directory) / "model.keras"
                model.save(path)
                restored = keras.models.load_model(path, compile=False)
                np.testing.assert_allclose(restored(inputs).numpy(), probabilities, atol=1e-6)

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            train_word2vec([], "invalid")

    def test_skipgram_uses_same_matrix_and_coverage(self):
        vectors = train_word2vec(
            [["happy", "today"], ["sad", "today"]],
            "skipgram",
            {"vector_size": 4, "min_count": 1, "epochs": 1},
        )
        vocabulary = ["", "[UNK]", "today", "missing", "happy"]
        self.assertEqual(vectors.sg, 1)
        self.assertEqual(get_embedding_coverage(vocabulary, vectors), (2, 3))
        self.assertEqual(get_embedding_coverage(vocabulary[:2], vectors), (0, 0))
        matrix = build_embedding_matrix(vocabulary, vectors, embedding_dim=4)
        np.testing.assert_array_equal(matrix[2], vectors.wv["today"])
        np.testing.assert_array_equal(matrix[4], vectors.wv["happy"])
