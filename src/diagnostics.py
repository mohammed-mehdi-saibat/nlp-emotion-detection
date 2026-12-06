"""Export the class distribution, learning curves and embedding illustrations."""

from argparse import ArgumentParser

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.decomposition import PCA

from src.preprocessing import load_json, load_preprocessing_artifacts
from src.train_experiments import MODELS, ROOT

ANCHORS = ("sad", "happy", "love", "angry", "afraid", "surprised")


def write_diagnostics(root, *, balance="smote"):
    prefix = "smote_" if balance == "smote" else ""
    output = root / ("reports/evaluation_smote" if prefix else "reports/evaluation")
    output.mkdir(parents=True, exist_ok=True)
    models = root / "artifacts/models"
    data = load_preprocessing_artifacts(root)
    labels = data["config"]["label_names"]
    distribution = []
    for split in ("train", "val", "test"):
        counts = np.bincount(data[f"y_{split}"], minlength=len(labels))
        distribution.extend(
            {
                "split": split,
                "emotion": label,
                "count": count,
                "share": count / counts.sum(),
            }
            for label, count in zip(labels, counts)
        )
    pd.DataFrame(distribution).to_csv(output / "class_distribution.csv", index=False)

    for name in MODELS:
        history = load_json(models / f"{prefix}{name}" / "history.json")
        figure, axes = plt.subplots(1, 2, figsize=(8, 3))
        epochs = range(1, len(history["loss"]) + 1)
        for axis, metric in zip(axes, ("loss", "accuracy")):
            axis.plot(epochs, history[metric], label="Entraînement")
            axis.plot(epochs, history[f"val_{metric}"], label="Validation")
            axis.set(xlabel="Époque", ylabel=metric)
            axis.legend()
        figure.suptitle(name)
        figure.tight_layout()
        figure.savefig(output / f"{name}_learning.png", dpi=135)
        plt.close(figure)

    for method in ("cbow", "skipgram"):
        vectors = Word2Vec.load(
            str(models / f"{prefix}{method}_embeddings/word2vec.model")
        ).wv
        nearest = {
            anchor: vectors.most_similar(anchor, topn=3)
            for anchor in ANCHORS
            if anchor in vectors
        }
        neighbors = [
            (anchor, neighbor, similarity)
            for anchor, matches in nearest.items()
            for neighbor, similarity in matches
        ]
        pd.DataFrame(
            neighbors, columns=["word", "neighbor", "cosine_similarity"]
        ).to_csv(output / f"{method}_neighbors.csv", index=False)
        words = list(
            dict.fromkeys([*nearest, *(matches[0][0] for matches in nearest.values())])
        )
        points = PCA(n_components=2).fit_transform(vectors[words])
        figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        anchors = np.isin(words, list(nearest))
        axis.scatter(*points[anchors].T, color="#176454", label="Mot de référence")
        axis.scatter(
            *points[~anchors].T, color="#bc8138", label="Voisin le plus proche"
        )
        axis.legend(loc="best")
        for word, point in zip(words, points):
            axis.annotate(
                word, point, xytext=(4, 4), textcoords="offset points", fontsize=8
            )
        axis.margins(0.18)
        axis.set(
            title=f"Word2Vec {method} · PCA",
            xlabel="Composante 1",
            ylabel="Composante 2",
        )
        figure.savefig(output / f"{method}_pca.png", dpi=150)
        plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--balance", choices=("class_weights", "smote"), default="smote"
    )
    write_diagnostics(ROOT, balance=parser.parse_args().balance)
