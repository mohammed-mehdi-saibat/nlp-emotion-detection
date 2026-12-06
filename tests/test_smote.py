import unittest

import numpy as np

from src.smote import prepare_smote


class TestSmote(unittest.TestCase):
    def test_balance_uses_only_same_class_training_neighbors(self):
        train = np.array([[index, 0] for index in range(2, 8)])
        validation = np.array([[8, 0], [9, 0]])
        data = {
            "X_train": train,
            "y_train": np.array([0, 0, 0, 0, 1, 1]),
            "train_tokens": [["happy"], ["happy"], ["joy"], ["joy"], ["sad"], ["hurt"]],
            "X_val": validation,
            "y_val": np.array([0, 1]),
        }
        balanced = prepare_smote(data, seed=42)
        left, right, ratios = balanced["X_train"]
        np.testing.assert_array_equal(np.bincount(balanced["y_train"]), [4, 4])
        np.testing.assert_array_equal(left[:6], train)
        np.testing.assert_array_equal(right[:6], train)
        self.assertTrue(np.all(left[6:, 0] >= 6) and np.all(right[6:, 0] >= 6))
        self.assertTrue(np.all(left[6:, 0] != right[6:, 0]))
        self.assertTrue(np.all((ratios[6:] > 0) & (ratios[6:] < 1)))
        np.testing.assert_array_equal(balanced["X_val"][0], validation)
        np.testing.assert_array_equal(balanced["X_val"][2], 0)
        np.testing.assert_array_equal(balanced["y_val"], data["y_val"])
        self.assertIsNone(balanced["class_weights"])
