import argparse
import hashlib
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf

from src.embeddings import (
    build_embedding_matrix,
    build_pretrained_embedding,
    get_embedding_coverage,
    train_word2vec,
)
from src.models import build_lstm, build_simple_rnn
from src.preprocessing import load_preprocessing_artifacts
from src.training import save_experiment, train_model
from src.training_config import TRAINING_CONFIG, WORD2VEC_CONFIG


def run_cbow_experiments(project_root, *, smoke=False):
    data = load_preprocessing_artifacts(project_root)
    preprocessing = data["config"]
    vocabulary = data["vocabulary"]
    config = TRAINING_CONFIG.copy()
    word2vec_config = WORD2VEC_CONFIG.copy()
    if smoke:
        config["epochs"] = 1
        word2vec_config["epochs"] = 1
        for split in ("train", "val"):
            labels = data[f"y_{split}"]
            indices = np.concatenate(
                [np.flatnonzero(labels == label)[:32] for label in np.unique(labels)]
            )
            data[f"X_{split}"] = data[f"X_{split}"][indices]
            data[f"y_{split}"] = labels[indices]
            if split == "train":
                data["train_tokens"] = [data["train_tokens"][i] for i in indices]

    started = perf_counter()
    vectors = train_word2vec(data["train_tokens"], "cbow", word2vec_config)
    word2vec_seconds = perf_counter() - started
    matrix = build_embedding_matrix(
        vocabulary, vectors, config["embedding_dim"], seed=config["seed"]
    )
    covered, total = get_embedding_coverage(vocabulary, vectors)
    coverage = covered / total if total else 0.0
    print(f"CBOW coverage: {covered}/{total} ({coverage:.2%})")

    manifest = project_root / "artifacts" / "config" / "manifest.json"
    shared_metadata = {
        "word2vec_config": word2vec_config,
        "word2vec_training_seconds": word2vec_seconds,
        "embedding_coverage": coverage,
        "embedding_trainable": True,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "versions": {
            package: version(package)
            for package in ("numpy", "gensim", "tensorflow", "keras")
        },
        "tensorflow_devices": [device.name for device in tf.config.list_logical_devices()],
    }
    if not smoke:
        embedding_dir = project_root / "artifacts" / "models" / "cbow_embeddings"
        embedding_dir.mkdir(parents=True, exist_ok=True)
        vectors.save(str(embedding_dir / "word2vec.model"))
        np.save(embedding_dir / "initial_matrix.npy", matrix, allow_pickle=False)

    for name, builder in (("cbow_simple_rnn", build_simple_rnn), ("cbow_lstm", build_lstm)):
        def factory():
            return builder(
                embedding_layer=build_pretrained_embedding(matrix),
                max_length=preprocessing["max_length"],
                recurrent_units=config["recurrent_units"],
                dropout=config["dropout"],
                num_classes=preprocessing["num_classes"],
            )

        print(f"Training {name}")
        model, history, metadata = train_model(factory, data, config)
        if not np.isfinite([history["loss"], history["val_loss"]]).all():
            raise RuntimeError(f"{name}: non-finite training or validation loss.")
        if not smoke:
            save_experiment(model, history, {**metadata, **shared_metadata}, name, project_root)


def main():
    parser = argparse.ArgumentParser(description="Train both CBOW classifiers.")
    parser.add_argument("--smoke", action="store_true", help="Run one epoch without saving.")
    args = parser.parse_args()
    run_cbow_experiments(Path(__file__).resolve().parents[1], smoke=args.smoke)


if __name__ == "__main__":
    main()
