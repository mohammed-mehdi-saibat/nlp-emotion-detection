import unittest
import numpy as np
import tensorflow as tf

from pathlib import Path
from tempfile import TemporaryDirectory

from src.training import train_model, save_experiment
from src.training_config import TRAINING_CONFIG


class TestTraining(unittest.TestCase):

    def test_training_pipeline(self):

        # Synthetic data
        X = np.array([
            [2, 3, 0],
            [4, 5, 0],
            [6, 7, 0],
            [3, 2, 0],
            [5, 4, 0],
            [7, 6, 0]
        ], dtype=np.int32)

        y = np.array([0, 1, 2, 0, 1, 2])

        data = {
            "X_train": X[:3],
            "y_train": y[:3],
            "X_val": X[3:],
            "y_val": y[3:],
            "class_weights": {
                0: 1.0,
                1: 1.0,
                2: 1.0
            }
        }

        config = {
            **TRAINING_CONFIG,
            "epochs": 2,
            "batch_size": 2
        }

        def model_factory():

            return tf.keras.Sequential([
                tf.keras.Input(shape=(3,), dtype="int32"),

                tf.keras.layers.Embedding(
                    input_dim=8,
                    output_dim=4,
                    mask_zero=True
                ),

                tf.keras.layers.SimpleRNN(4),

                tf.keras.layers.Dense(
                    3,
                    activation="softmax"
                )
            ])

        model, history, metadata = train_model(
            model_factory,
            data,
            config
        )

        self.assertIn("loss", history)
        self.assertIn("val_loss", history)
        self.assertIn("accuracy", history)

        self.assertGreater(
            metadata["parameter_count"], 0
        )

        self.assertTrue(
            np.isfinite(history["val_loss"]).all()
        )

        # Test model persistence
        with TemporaryDirectory() as directory:

            root = Path(directory)

            save_experiment(
                model,
                history,
                metadata,
                "test_experiment",
                root
            )

            experiment_dir = (
                root / "artifacts" / "models"
                / "test_experiment"
            )

            for filename in [
                "model.keras",
                "history.json",
                "metadata.json"
            ]:
                self.assertTrue(
                    (experiment_dir / filename).is_file()
                )

            restored_model = tf.keras.models.load_model(
                experiment_dir / "model.keras"
            )

            np.testing.assert_allclose(
                model.predict(X, verbose=0),
                restored_model.predict(X, verbose=0),
                atol=1e-6
            )


if __name__ == "__main__":
    unittest.main()