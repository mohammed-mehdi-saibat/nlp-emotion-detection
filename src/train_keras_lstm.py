import argparse
from math import isfinite
from pathlib import Path

import numpy as np

from src.embeddings import build_keras_embedding
from src.models import build_lstm
from src.preprocessing import load_preprocessing_artifacts
from src.training import save_experiment, train_model
from src.training_config import TRAINING_CONFIG


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Keras embedding + LSTM model.")
    parser.add_argument("--smoke", action="store_true", help="Run one epoch without saving.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data = load_preprocessing_artifacts(project_root)
    preprocessing = data["config"]
    config = TRAINING_CONFIG.copy()

    def factory():
        return build_lstm(
            embedding_layer=build_keras_embedding(
                preprocessing["vocab_size"], config["embedding_dim"]
            ),
            max_length=preprocessing["max_length"],
            recurrent_units=config["recurrent_units"],
            dropout=config["dropout"],
            num_classes=preprocessing["num_classes"],
        )

    if args.smoke:
        config["epochs"] = 1
        for split in ("train", "val"):
            labels = data[f"y_{split}"]
            indices = np.concatenate(
                [np.flatnonzero(labels == label)[:32] for label in np.unique(labels)]
            )
            data[f"X_{split}"] = data[f"X_{split}"][indices]
            data[f"y_{split}"] = labels[indices]

    model, history, metadata = train_model(factory, data, config)
    if not all(isfinite(value) for metric in ("loss", "val_loss") for value in history[metric]):
        raise RuntimeError("Training or validation loss is not finite.")

    if args.smoke:
        print(f"Smoke test passed. loss={history['loss'][0]:.4f}, val_loss={history['val_loss'][0]:.4f}")
        return

    save_experiment(model, history, metadata, "keras_lstm", project_root)


if __name__ == "__main__":
    main()
