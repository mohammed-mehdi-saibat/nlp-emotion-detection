import pandas as pd


def get_dimensions(df: pd.DataFrame) -> dict[str, int]:
    """Return the number of rows and columns."""
    return {
        "rows": df.shape[0],
        "columns": df.shape[1]
    }


def get_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing value counts and percentages."""
    return pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percentage": df.isna().mean() * 100
    })

def get_empty_messages(df: pd.DataFrame) -> pd.DataFrame:
    """Identify empty or whitespace-only messages."""
    return df[df["text"].str.strip().eq("").fillna(False)]

def get_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return all occurrences of duplicated rows."""
    return df[df.duplicated(keep=False)]

def get_contradictory_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Identify identical messages with different labels."""
    label_counts = df.groupby("text")["label"].nunique()

    contradictory_texts = label_counts[label_counts > 1].index

    return df[df["text"].isin(contradictory_texts)].sort_values("text")

def get_overlapping_texts(
    df1: pd.DataFrame,
    df2: pd.DataFrame
) -> set[str]:
    """Return identical messages shared by two datasets."""
    texts1 = set(df1["text"].dropna())
    texts2 = set(df2["text"].dropna())

    return texts1.intersection(texts2)

def get_data_quality_report(
    dataframes: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Generate a data quality summary for each split."""
    records = []

    for split_name, df in dataframes.items():
        dimensions = get_dimensions(df)

        records.append({
            "split": split_name,
            "rows": dimensions["rows"],
            "columns": dimensions["columns"],
            "missing_values": df.isna().sum().sum(),
            "empty_messages": len(get_empty_messages(df)),
            "duplicate_rows": len(get_duplicate_rows(df)),
            "contradictory_texts": (
                get_contradictory_labels(df)["text"].nunique()
            )
        })

    return pd.DataFrame(records).set_index("split")