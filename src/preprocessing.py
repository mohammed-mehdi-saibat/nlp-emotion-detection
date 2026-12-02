import re
import pandas as pd
from itertools import combinations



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