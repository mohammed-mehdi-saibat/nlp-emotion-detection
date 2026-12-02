import re
import pandas as pd
from itertools import combinations
import math
import numpy as np
import tensorflow as tf
from keras.layers import TextVectorization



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

def remove_invalid_messages(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Remove missing and empty normalized messages."""

    result = df.dropna(
        subset=["normalized_text", "label"]
    )

    result = result[
        result["normalized_text"].str.strip().ne("")
    ]

    return result.copy()

def remove_conflicting_labels(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Remove normalized texts associated with multiple labels."""

    label_counts = (
        df.groupby("normalized_text")["label"]
        .nunique()
    )

    conflicting_texts = label_counts[
        label_counts > 1
    ].index

    result = df[
        ~df["normalized_text"].isin(conflicting_texts)
    ]

    return result.copy()

def remove_duplicate_messages(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Remove redundant normalized text-label pairs."""

    return df.drop_duplicates(
        subset=["normalized_text", "label"],
        keep="first"
    ).copy()

def clean_dataset(
    df: pd.DataFrame
) -> pd.DataFrame:
    """Apply all within-split cleaning operations."""

    result = remove_invalid_messages(df)

    result = remove_conflicting_labels(result)

    result = remove_duplicate_messages(result)

    return result.reset_index(drop=True)

def remove_overlapping_messages(
    df: pd.DataFrame,
    reference_df: pd.DataFrame
) -> pd.DataFrame:
    """Remove messages also present in a reference split."""

    reference_texts = set(
        reference_df["normalized_text"]
    )

    result = df[
        ~df["normalized_text"].isin(reference_texts)
    ]

    return result.reset_index(drop=True)

def prevent_data_leakage(
    dataframes: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Ensure normalized texts are disjoint across splits."""

    test = dataframes["test"].copy()

    validation = remove_overlapping_messages(
        dataframes["validation"],
        test
    )

    train = remove_overlapping_messages(
        dataframes["train"],
        test
    )

    train = remove_overlapping_messages(
        train,
        validation
    )

    return {
        "train": train,
        "validation": validation,
        "test": test
    }

def get_cleaning_report(
    before: dict[str, pd.DataFrame],
    after: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Compare dataset sizes before and after cleaning."""

    records = []

    for split_name in before:

        original_count = len(before[split_name])
        final_count = len(after[split_name])

        removed_count = original_count - final_count

        records.append({
            "split": split_name,
            "before": original_count,
            "after": final_count,
            "removed": removed_count,
            "removed_percentage": (
                removed_count / original_count * 100
                if original_count else 0
            )
        })

    return pd.DataFrame(records).set_index("split")



def validate_cleaned_splits(
    dataframes: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Verify data quality and normalized text separation."""

    records = []

    for split_name, df in dataframes.items():

        records.append({
            "check": f"{split_name}: missing values",
            "passed": bool(
                df[["normalized_text", "label"]]
                .notna().all().all()
            )
        })

        records.append({
            "check": f"{split_name}: empty texts",
            "passed": not df[
                "normalized_text"
            ].str.strip().eq("").any()
        })

        records.append({
            "check": f"{split_name}: duplicate texts",
            "passed": not df[
                "normalized_text"
            ].duplicated().any()
        })

        records.append({
            "check": f"{split_name}: all six labels",
            "passed": set(df["label"]) == set(range(6))
        })

    for first, second in combinations(dataframes, 2):

        first_texts = set(
            dataframes[first]["normalized_text"]
        )

        second_texts = set(
            dataframes[second]["normalized_text"]
        )

        records.append({
            "check": f"{first} / {second}: no overlap",
            "passed": first_texts.isdisjoint(second_texts)
        })

    return pd.DataFrame(records)

def determine_max_length(
    texts: pd.Series,
    percentile: float = 0.95
) -> int:
    """Determine sequence length from training texts."""

    lengths = texts.str.split().str.len()

    return math.ceil(lengths.quantile(percentile))

def tokenize_sentences(
    texts: pd.Series
) -> list[list[str]]:
    """Convert normalized messages into lists of words."""

    return [
        text.split()
        for text in texts
    ]

def build_vectorizer(
    train_texts: pd.Series,
    max_length: int,
    max_tokens: int | None = None
) -> TextVectorization:
    """Build a vectorizer adapted on training texts."""

    vectorizer = TextVectorization(
        max_tokens=max_tokens,
        standardize=None,
        split="whitespace",
        output_mode="int",
        output_sequence_length=max_length
    )

    dataset = tf.data.Dataset.from_tensor_slices(
        train_texts.tolist()
    ).batch(256)

    vectorizer.adapt(dataset)

    return vectorizer

def get_vocabulary_report(
    vectorizer: TextVectorization
) -> pd.DataFrame:
    """Return tokens and their corresponding IDs."""

    vocabulary = vectorizer.get_vocabulary()

    return pd.DataFrame({
        "token_id": range(len(vocabulary)),
        "token": vocabulary
    })

def encode_texts(
    texts: pd.Series,
    vectorizer: TextVectorization
) -> np.ndarray:
    """Convert texts into padded integer sequences."""

    text_tensor = tf.constant(
        texts.tolist(),
        dtype=tf.string
    )

    sequences = vectorizer(text_tensor)

    return sequences.numpy().astype(np.int32)

def encode_dataset(
    df: pd.DataFrame,
    vectorizer: TextVectorization
) -> tuple[np.ndarray, np.ndarray]:
    """Encode features and extract integer labels."""

    X = encode_texts(
        df["normalized_text"],
        vectorizer
    )

    y = df["label"].to_numpy(dtype=np.int32)

    return X, y

def get_oov_rate(
    sequences: np.ndarray
) -> float:
    """Calculate OOV percentage, excluding padding."""

    total_tokens = np.count_nonzero(sequences)

    unknown_tokens = np.count_nonzero(
        sequences == 1
    )

    if total_tokens == 0:
        return 0.0

    return float(
        unknown_tokens / total_tokens * 100
    )

def get_sequence_report(
    texts: pd.Series,
    sequences: np.ndarray
) -> dict[str, float | int]:
    """Summarize padding, truncation and OOV rates."""

    original_lengths = texts.str.split().str.len()

    max_length = sequences.shape[1]

    truncated = original_lengths > max_length

    return {
        "samples": len(texts),
        "max_length": max_length,
        "truncated_messages": int(truncated.sum()),
        "truncation_rate": float(
            truncated.mean() * 100
        ),
        "padding_rate": float(
            (sequences == 0).mean() * 100
        ),
        "oov_rate": get_oov_rate(sequences)
    }

def validate_encoded_dataset(
    X: np.ndarray,
    y: np.ndarray,
    max_length: int,
    vocab_size: int,
    num_classes: int = 6
) -> dict[str, bool]:
    """Validate numerical sequences and labels."""

    correct_dimensions = (
        X.ndim == 2
        and X.shape[1] == max_length
    )

    return {
        "matching_samples": X.shape[0] == len(y),

        "correct_dimensions": correct_dimensions,

        "correct_label_dimensions": y.ndim == 1,

        "integer_inputs": bool(
            np.issubdtype(X.dtype, np.integer)
        ),

        "valid_token_ids": bool(
            ((X >= 0) & (X < vocab_size)).all()
        ),

        "integer_labels": bool(
            np.issubdtype(y.dtype, np.integer)
        ),

        "valid_labels": bool(
            ((y >= 0) & (y < num_classes)).all()
        ),

        "no_empty_sequences": (
            correct_dimensions
            and bool((X != 0).any(axis=1).all())
        )
    }