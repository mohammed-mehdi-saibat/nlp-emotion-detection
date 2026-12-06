"""Train the six classifiers and two frozen Word2Vec controls."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np

from src.embeddings import (
    build_embedding_matrix,
    build_keras_embedding,
    build_pretrained_embedding,
    get_embedding_coverage,
    train_word2vec,
)
from src.models import build_lstm, build_simple_rnn
from src.preprocessing import get_file_hash, load_json, load_preprocessing_artifacts
from src.smote import prepare_smote, training_view
from src.training import save_experiment, train_model
from src.training_config import TRAINING_CONFIG, WORD2VEC_CONFIG

ROOT = Path(__file__).resolve().parents[1]
BUILDERS = {"simple_rnn": build_simple_rnn, "lstm": build_lstm}
METHODS = ("keras", "cbow", "skipgram")
MODELS = tuple(f"{method}_{arch}" for method in METHODS for arch in BUILDERS)
CONTROLS = ("cbow_simple_rnn_frozen", "skipgram_simple_rnn_frozen")


def manifest_hash(root):
    return get_file_hash(root / "artifacts/config/manifest.json")


def train_experiments(
    root, *, force=False, methods=METHODS, balance="smote", models=None
):
    data = load_preprocessing_artifacts(root)
    config, prep = TRAINING_CONFIG, data["config"]
    fingerprint = manifest_hash(root)
    models_dir = root / "artifacts/models"
    prefix = "smote_" if balance == "smote" else ""
    fit_data = prepare_smote(data, config["seed"]) if prefix else data
    requested = models or (*MODELS, *CONTROLS)

    for method in methods:
        names = [name for name in requested if name.startswith(method + "_")]
        if not names:
            continue
        pending = []
        reused = {}
        for name in names:
            directory = models_dir / f"{prefix}{name}"
            files = [
                directory / filename
                for filename in ("model.keras", "history.json", "metadata.json")
            ]
            if not force and all(file.is_file() for file in files):
                metadata = load_json(files[-1])
                if (
                    metadata.get("manifest_sha256") == fingerprint
                    and metadata.get("training_config") == config
                    and (
                        method == "keras"
                        or metadata.get("word2vec_config") == WORD2VEC_CONFIG
                    )
                ):
                    print(f"Reusing {name}", flush=True)
                    reused[name] = metadata
                    continue
            pending.append(name)
        directory = models_dir / f"{prefix}{method}_embeddings"
        matrix_path = directory / "initial_matrix.npy"
        vectors_path = directory / "word2vec.model"
        embeddings_saved = matrix_path.is_file() and vectors_path.is_file()
        if not pending and (method == "keras" or embeddings_saved):
            continue

        shared = {"manifest_sha256": fingerprint, "balance": balance}
        if prefix:
            labels, counts = np.unique(fit_data["y_train"], return_counts=True)
            shared["resampled_class_counts"] = dict(
                zip(map(int, labels), map(int, counts))
            )
        matrix = None
        if method != "keras" and reused and embeddings_saved:
            matrix = np.load(matrix_path, allow_pickle=False)
            previous = next(iter(reused.values()))
            shared.update(
                {
                    key: previous[key]
                    for key in (
                        "word2vec_config",
                        "word2vec_training_seconds",
                        "embedding_coverage",
                    )
                }
            )
        elif method != "keras":
            pending = names
            start = perf_counter()
            vectors = train_word2vec(data["train_tokens"], method)
            shared["word2vec_training_seconds"] = perf_counter() - start
            covered, total = get_embedding_coverage(data["vocabulary"], vectors)
            shared.update(
                word2vec_config=WORD2VEC_CONFIG,
                embedding_coverage=covered / max(total, 1),
            )
            matrix = build_embedding_matrix(
                data["vocabulary"], vectors, config["embedding_dim"], config["seed"]
            )
            directory.mkdir(parents=True, exist_ok=True)
            vectors.save(str(vectors_path))
            np.save(matrix_path, matrix, allow_pickle=False)

        for name in pending:
            arch = name.removeprefix(method + "_").removesuffix("_frozen")
            trainable = name not in CONTROLS

            def factory():
                embedding = (
                    build_keras_embedding(prep["vocab_size"], config["embedding_dim"])
                    if matrix is None
                    else build_pretrained_embedding(matrix, trainable=trainable)
                )
                return BUILDERS[arch](
                    embedding,
                    prep["max_length"],
                    config["recurrent_units"],
                    config["dropout"],
                    prep["num_classes"],
                )

            print(f"Training {prefix}{name}", flush=True)
            model, history, metadata = train_model(
                factory,
                fit_data,
                config,
                training_view=training_view if prefix else None,
            )
            if not np.isfinite([history["loss"], history["val_loss"]]).all():
                raise RuntimeError(f"{name}: non-finite loss")
            save_experiment(
                model,
                history,
                {**metadata, **shared, "embedding_trainable": trainable},
                f"{prefix}{name}",
                root,
            )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Retrain every model")
    parser.add_argument(
        "--method",
        choices=METHODS,
        action="append",
        help="Train only this embedding method",
    )
    parser.add_argument(
        "--balance", choices=("class_weights", "smote"), default="smote"
    )
    parser.add_argument(
        "--model",
        choices=MODELS,
        action="append",
        help="Train only these named classifiers",
    )
    args = parser.parse_args()
    train_experiments(
        ROOT,
        force=args.force,
        methods=args.method or METHODS,
        balance=args.balance,
        models=args.model,
    )
