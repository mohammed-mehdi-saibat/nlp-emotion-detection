"""Choose same-class neighbors and interpolate their sequence embeddings."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from tensorflow import keras


def prepare_smote(data, seed):
    """Balance training classes with reproducible SMOTE pairs."""
    labels = data["y_train"]
    classes, counts = np.unique(labels, return_counts=True)
    documents = (" ".join(tokens) for tokens in data["train_tokens"])
    features = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b").fit_transform(documents)
    rng = np.random.default_rng(seed)
    start = [np.arange(len(labels))]
    end = start.copy()
    ratios = [np.zeros(len(labels), dtype=np.float32)]
    for label, count in zip(classes, counts):
        needed = counts.max() - count
        if not needed:
            continue
        if count < 2:
            raise ValueError(
                f"SMOTE needs at least two training examples for class {label}."
            )
        indices = np.flatnonzero(labels == label)
        k = min(5, count - 1)
        neighbors = NearestNeighbors(n_neighbors=k, metric="cosine")
        neighbors.fit(features[indices])
        closest = neighbors.kneighbors(return_distance=False)
        anchors = rng.integers(count, size=needed)
        start.append(indices[anchors])
        end.append(indices[closest[anchors, rng.integers(k, size=needed)]])
        ratios.append(rng.random(needed, dtype=np.float32))

    start = np.concatenate(start)
    end = np.concatenate(end)
    x_train = data["X_train"]
    x_val = data["X_val"]
    return {
        "X_train": (
            x_train[start],
            x_train[end],
            np.concatenate(ratios)[:, None, None],
        ),
        "y_train": labels[start],
        "X_val": (x_val, x_val, np.zeros((len(x_val), 1, 1), dtype=np.float32)),
        "y_val": data["y_val"],
        "class_weights": None,
    }


def training_view(classifier):
    """Share the classifier's weights with a training-only interpolation graph."""
    ops = keras.ops
    shape = classifier.input_shape[1:]
    left = keras.Input(shape=shape, dtype="int32")
    right = keras.Input(shape=shape, dtype="int32")
    ratio = keras.Input(shape=(1, 1))
    _, embedding, recurrent, dropout, output = classifier.layers
    left_mask, right_mask = ops.not_equal(left, 0), ops.not_equal(right, 0)
    left_vectors = ops.where(left_mask[..., None], embedding(left), 0.0)
    right_vectors = ops.where(right_mask[..., None], embedding(right), 0.0)
    encoded = (1.0 - ratio) * left_vectors + ratio * right_vectors
    mask = ops.logical_or(left_mask, right_mask)
    states = recurrent(encoded, mask=mask)
    return keras.Model((left, right, ratio), output(dropout(states)))
