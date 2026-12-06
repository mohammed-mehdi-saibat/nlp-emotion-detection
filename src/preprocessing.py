import re
import pandas as pd
from itertools import combinations
import math
import numpy as np
import tensorflow as tf
from keras.layers import TextVectorization
import json
import hashlib
from pathlib import Path
from importlib.metadata import version


def expand_negations(text: str) -> str:
    """Expand common negative contractions."""

    contractions = {
        "can't": "can not",
        "cant": "can not",
        "cannot": "can not",
        "won't": "will not",
        "wont": "will not",
        "don't": "do not",
        "dont": "do not",
        "doesn't": "does not",
        "doesnt": "does not",
        "didn't": "did not",
        "didnt": "did not",
        "isn't": "is not",
        "isnt": "is not",
        "wasn't": "was not",
        "wasnt": "was not",
        "couldn't": "could not",
        "couldnt": "could not",
        "wouldn't": "would not",
        "wouldnt": "would not",
        "shouldn't": "should not",
        "shouldnt": "should not",
    }

    pattern = r"\b(" + "|".join(re.escape(word) for word in contractions) + r")\b"

    return re.sub(pattern, lambda match: contractions[match.group()], text)


def normalize_text(text: str) -> str:
    """Normalize text while preserving word order and negations."""

    text = text.lower()

    text = text.replace("’", "'")

    text = expand_negations(text)

    # Standardize remaining internal apostrophes
    text = re.sub(r"(?<=[a-z])'(?=[a-z])", "", text)

    # Replace unsupported characters with spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with normalized messages."""

    result = df.copy()

    result["normalized_text"] = result["text"].map(normalize_text)

    return result


def remove_invalid_messages(df: pd.DataFrame) -> pd.DataFrame:
    """Remove missing and empty normalized messages."""

    result = df.dropna(subset=["normalized_text", "label"])

    result = result[result["normalized_text"].str.strip().ne("")]

    return result.copy()


def remove_conflicting_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Remove normalized texts associated with multiple labels."""

    label_counts = df.groupby("normalized_text")["label"].nunique()

    conflicting_texts = label_counts[label_counts > 1].index

    result = df[~df["normalized_text"].isin(conflicting_texts)]

    return result.copy()


def remove_duplicate_messages(df: pd.DataFrame) -> pd.DataFrame:
    """Remove redundant normalized text-label pairs."""

    return df.drop_duplicates(subset=["normalized_text", "label"], keep="first").copy()


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all within-split cleaning operations."""

    result = remove_invalid_messages(df)

    result = remove_conflicting_labels(result)

    result = remove_duplicate_messages(result)

    return result.reset_index(drop=True)


def remove_overlapping_messages(
    df: pd.DataFrame, reference_df: pd.DataFrame
) -> pd.DataFrame:
    """Remove messages also present in a reference split."""

    reference_texts = set(reference_df["normalized_text"])

    result = df[~df["normalized_text"].isin(reference_texts)]

    return result.reset_index(drop=True)


def prevent_data_leakage(
    dataframes: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Ensure normalized texts are disjoint across splits."""

    test = dataframes["test"].copy()

    validation = remove_overlapping_messages(dataframes["validation"], test)

    train = remove_overlapping_messages(dataframes["train"], test)

    train = remove_overlapping_messages(train, validation)

    return {"train": train, "validation": validation, "test": test}


def get_cleaning_report(
    before: dict[str, pd.DataFrame], after: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Compare dataset sizes before and after cleaning."""

    records = []

    for split_name in before:

        original_count = len(before[split_name])
        final_count = len(after[split_name])

        removed_count = original_count - final_count

        records.append(
            {
                "split": split_name,
                "before": original_count,
                "after": final_count,
                "removed": removed_count,
                "removed_percentage": (
                    removed_count / original_count * 100 if original_count else 0
                ),
            }
        )

    return pd.DataFrame(records).set_index("split")


def validate_cleaned_splits(dataframes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Verify data quality and normalized text separation."""

    records = []

    for split_name, df in dataframes.items():

        records.append(
            {
                "check": f"{split_name}: missing values",
                "passed": bool(df[["normalized_text", "label"]].notna().all().all()),
            }
        )

        records.append(
            {
                "check": f"{split_name}: empty texts",
                "passed": not df["normalized_text"].str.strip().eq("").any(),
            }
        )

        records.append(
            {
                "check": f"{split_name}: duplicate texts",
                "passed": not df["normalized_text"].duplicated().any(),
            }
        )

        records.append(
            {
                "check": f"{split_name}: all six labels",
                "passed": set(df["label"]) == set(range(6)),
            }
        )

    for first, second in combinations(dataframes, 2):

        first_texts = set(dataframes[first]["normalized_text"])

        second_texts = set(dataframes[second]["normalized_text"])

        records.append(
            {
                "check": f"{first} / {second}: no overlap",
                "passed": first_texts.isdisjoint(second_texts),
            }
        )

    return pd.DataFrame(records)


def determine_max_length(texts: pd.Series, percentile: float = 0.95) -> int:
    """Determine sequence length from training texts."""

    lengths = texts.str.split().str.len()

    return math.ceil(lengths.quantile(percentile))


def tokenize_sentences(texts: pd.Series) -> list[list[str]]:
    """Convert normalized messages into lists of words."""

    return [text.split() for text in texts]


def build_vectorizer(
    train_texts: pd.Series, max_length: int, max_tokens: int | None = None
) -> TextVectorization:
    """Build a vectorizer adapted on training texts."""

    vectorizer = TextVectorization(
        max_tokens=max_tokens,
        standardize=None,
        split="whitespace",
        output_mode="int",
        output_sequence_length=max_length,
    )

    dataset = tf.data.Dataset.from_tensor_slices(train_texts.tolist()).batch(256)

    vectorizer.adapt(dataset)

    return vectorizer


def get_vocabulary_report(vectorizer: TextVectorization) -> pd.DataFrame:
    """Return tokens and their corresponding IDs."""

    vocabulary = vectorizer.get_vocabulary()

    return pd.DataFrame({"token_id": range(len(vocabulary)), "token": vocabulary})


def encode_texts(texts: pd.Series, vectorizer: TextVectorization) -> np.ndarray:
    """Convert texts into padded integer sequences."""

    text_tensor = tf.constant(texts.tolist(), dtype=tf.string)

    sequences = vectorizer(text_tensor)

    return sequences.numpy().astype(np.int32)


def encode_dataset(
    df: pd.DataFrame, vectorizer: TextVectorization
) -> tuple[np.ndarray, np.ndarray]:
    """Encode features and extract integer labels."""

    X = encode_texts(df["normalized_text"], vectorizer)

    y = df["label"].to_numpy(dtype=np.int32)

    return X, y


def get_oov_rate(sequences: np.ndarray) -> float:
    """Calculate OOV percentage, excluding padding."""

    total_tokens = np.count_nonzero(sequences)

    unknown_tokens = np.count_nonzero(sequences == 1)

    if total_tokens == 0:
        return 0.0

    return float(unknown_tokens / total_tokens * 100)


def get_sequence_report(
    texts: pd.Series, sequences: np.ndarray
) -> dict[str, float | int]:
    """Summarize padding, truncation and OOV rates."""

    original_lengths = texts.str.split().str.len()

    max_length = sequences.shape[1]

    truncated = original_lengths > max_length

    return {
        "samples": len(texts),
        "max_length": max_length,
        "truncated_messages": int(truncated.sum()),
        "truncation_rate": float(truncated.mean() * 100),
        "padding_rate": float((sequences == 0).mean() * 100),
        "oov_rate": get_oov_rate(sequences),
    }


def validate_encoded_dataset(
    X: np.ndarray, y: np.ndarray, max_length: int, vocab_size: int, num_classes: int = 6
) -> dict[str, bool]:
    """Validate numerical sequences and labels."""

    correct_dimensions = X.ndim == 2 and X.shape[1] == max_length

    return {
        "matching_samples": X.shape[0] == len(y),
        "correct_dimensions": correct_dimensions,
        "correct_label_dimensions": y.ndim == 1,
        "integer_inputs": bool(np.issubdtype(X.dtype, np.integer)),
        "valid_token_ids": bool(((X >= 0) & (X < vocab_size)).all()),
        "integer_labels": bool(np.issubdtype(y.dtype, np.integer)),
        "valid_labels": bool(((y >= 0) & (y < num_classes)).all()),
        "no_empty_sequences": (correct_dimensions and bool((X != 0).any(axis=1).all())),
    }

def calculate_class_weights(
    y_train: np.ndarray,
    num_classes: int = 6
) -> dict[int, float]:
    """Calculate balanced weights from training labels."""

    if not np.array_equal(
        np.unique(y_train),
        np.arange(num_classes)
    ):
        raise ValueError(
            "Training data must contain all expected classes."
        )

    counts = np.bincount(
        y_train,
        minlength=num_classes
    )

    total_samples = len(y_train)

    return {
        class_id: float(
            total_samples / (
                num_classes * counts[class_id]
            )
        )
        for class_id in range(num_classes)
    }

def get_class_weight_report(
    y_train: np.ndarray,
    label_names: list[str],
    class_weights: dict[int, float]
) -> pd.DataFrame:
    """Summarize training class counts and weights."""

    counts = np.bincount(
        y_train,
        minlength=len(label_names)
    )

    return pd.DataFrame({
        "label_id": range(len(label_names)),
        "emotion": label_names,
        "samples": counts,
        "percentage": counts / len(y_train) * 100,
        "class_weight": [
            class_weights[i]
            for i in range(len(label_names))
        ]
    })

def save_json(
    data,
    path: Path
) -> None:
    """Save data as a JSON file."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

def load_json(path: Path):
    """Load data from a JSON file."""

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)

def get_file_hash(path: Path) -> str:
    """Calculate a SHA-256 file checksum."""

    hasher = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(65536),
            b""
        ):
            hasher.update(chunk)

    return hasher.hexdigest()

def save_preprocessing_artifacts(
    project_root: Path,
    dataframes: dict[str, pd.DataFrame],
    arrays: dict[str, np.ndarray],
    train_tokens: list[list[str]],
    vectorizer: TextVectorization,
    label_names: list[str],
    class_weights: dict[int, float],
    *,
    split_strategy: str = "official",
) -> None:
    """Persist the shared preprocessing outputs."""

    processed_dir = project_root / "data" / "processed"

    tokenizer_dir = (
        project_root / "artifacts" / "tokenizer"
    )

    config_dir = (
        project_root / "artifacts" / "config"
    )

    for directory in [
        processed_dir,
        tokenizer_dir,
        config_dir
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # 1. Save cleaned datasets
    for split_name, df in dataframes.items():

        df.to_csv(
            processed_dir / f"{split_name}.csv",
            index=False,
            encoding="utf-8",
            lineterminator="\n"
        )

    # 2. Save numerical arrays
    np.savez_compressed(
        processed_dir / "sequences.npz",
        **arrays
    )

    # 3. Save Word2Vec training corpus
    save_json(
        train_tokens,
        processed_dir / "train_tokens.json"
    )

    # 4. Save exact vocabulary ordering
    vocabulary = vectorizer.get_vocabulary()

    save_json(
        vocabulary,
        tokenizer_dir / "vocabulary.json"
    )

    # 5. Save preprocessing configuration
    vectorizer_config = vectorizer.get_config()

    config = {
        "dataset": "dair-ai/emotion",
        "dataset_config": "split",
        "split_strategy": split_strategy,

        "max_length": vectorizer_config[
            "output_sequence_length"
        ],

        "vocab_size": len(vocabulary),
        "num_classes": len(label_names),

        "padding_id": 0,
        "oov_id": 1,

        "label_names": label_names,
        "class_weights": class_weights,

        "vectorizer_settings": {
            key: vectorizer_config[key]
            for key in [
                "max_tokens",
                "standardize",
                "split",
                "output_mode",
                "output_sequence_length"
            ]
        },

        "split_sizes": {
            name: len(df)
            for name, df in dataframes.items()
        },

        "versions": {
            package: version(package)
            for package in [
                "tensorflow",
                "keras",
                "numpy",
                "pandas",
                "datasets"
            ]
        }
    }

    save_json(
        config,
        config_dir / "preprocessing.json"
    )

    # 6. Generate file integrity manifest
    artifact_paths = [
        processed_dir / "train.csv",
        processed_dir / "validation.csv",
        processed_dir / "test.csv",
        processed_dir / "sequences.npz",
        processed_dir / "train_tokens.json",
        tokenizer_dir / "vocabulary.json",
        config_dir / "preprocessing.json"
    ]

    manifest = {
        path.relative_to(project_root).as_posix():
            get_file_hash(path)
        for path in artifact_paths
    }

    save_json(
        manifest,
        config_dir / "manifest.json"
    )

def verify_artifact_integrity(
    project_root: Path
) -> None:
    """Verify persisted files against their checksums."""

    manifest = load_json(
        project_root
        / "artifacts"
        / "config"
        / "manifest.json"
    )

    for relative_path, expected_hash in manifest.items():

        path = project_root / relative_path

        if not path.is_file():
            raise FileNotFoundError(path)

        actual_hash = get_file_hash(path)

        if actual_hash != expected_hash:
            raise ValueError(
                f"Artifact checksum mismatch: {relative_path}"
            )

def load_preprocessing_artifacts(
    project_root: Path
) -> dict:
    """Load and reconstruct preprocessing outputs."""

    verify_artifact_integrity(project_root)

    processed_dir = project_root / "data" / "processed"

    config = load_json(
        project_root
        / "artifacts"
        / "config"
        / "preprocessing.json"
    )

    vocabulary = load_json(
        project_root
        / "artifacts"
        / "tokenizer"
        / "vocabulary.json"
    )

    train_tokens = load_json(
        processed_dir / "train_tokens.json"
    )

    with np.load(
        processed_dir / "sequences.npz",
        allow_pickle=False
    ) as saved_arrays:

        arrays = {
            name: saved_arrays[name]
            for name in saved_arrays.files
        }

    # JSON converts integer dictionary keys to strings
    class_weights = {
        int(key): float(value)
        for key, value
        in config["class_weights"].items()
    }

    return {
        "config": config,
        "vocabulary": vocabulary,
        "vectorizer": restore_vectorizer(config, vocabulary),
        "train_tokens": train_tokens,
        "class_weights": class_weights,
        **arrays
    }


def restore_vectorizer(config, vocabulary):
    """Reconstruct the fitted Keras vectorizer from its persisted vocabulary."""
    if vocabulary[:2] != ["", "[UNK]"]:
        raise ValueError("Invalid reserved vocabulary tokens.")
    vectorizer = TextVectorization(**config["vectorizer_settings"], vocabulary=vocabulary[2:])
    if vectorizer.get_vocabulary() != vocabulary:
        raise ValueError("Vocabulary restoration failed.")
    return vectorizer
