import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math
import re
from collections import Counter
from wordcloud import WordCloud, STOPWORDS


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

def get_class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return the count and percentage of each class."""
    return pd.DataFrame({
        "count": df["label"].value_counts(),
        "percentage": df["label"].value_counts(normalize=True) * 100
    }).sort_index()

def plot_class_distribution(
    df: pd.DataFrame,
    label_names: list[str]
):
    """Visualize the number of observations per emotion."""
    distribution = get_class_distribution(df)

    emotions = [
        label_names[label]
        for label in distribution.index
    ]

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        x=emotions,
        y=distribution["count"].values,
        ax=ax
    )

    ax.set_title("Emotion Class Distribution")
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Number of messages")

    fig.tight_layout()

    return fig

def get_imbalance_ratio(df: pd.DataFrame) -> float:
    """Calculate the majority-to-minority class ratio."""
    counts = df["label"].value_counts()

    return float(counts.max() / counts.min())

def compare_class_distributions(
    dataframes: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """Compare class percentages across dataset splits."""
    distributions = {
        split_name: get_class_distribution(df)["percentage"]
        for split_name, df in dataframes.items()
    }

    return pd.DataFrame(distributions).fillna(0)

def get_text_lengths(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate message lengths in words and characters."""
    return pd.DataFrame({
        "word_count": df["text"].str.split().str.len(),
        "character_count": df["text"].str.len()
    })

def get_length_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for message lengths."""
    lengths = get_text_lengths(df)

    return lengths.describe(
        percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    )

def plot_text_lengths(df: pd.DataFrame):
    """Visualize word and character length distributions."""
    lengths = get_text_lengths(df)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.histplot(
        data=lengths,
        x="word_count",
        bins=30,
        kde=True,
        ax=axes[0]
    )

    axes[0].set_title("Distribution of Word Counts")

    sns.histplot(
        data=lengths,
        x="character_count",
        bins=30,
        kde=True,
        ax=axes[1]
    )

    axes[1].set_title("Distribution of Character Counts")

    fig.tight_layout()

    return fig

def get_recommended_max_length(
    df: pd.DataFrame,
    percentile: float = 0.95
) -> int:
    """Estimate a candidate sequence length from word counts."""
    lengths = get_text_lengths(df)["word_count"]

    return math.ceil(lengths.quantile(percentile))

def extract_words(text: str) -> list[str]:
    """Extract English words for exploratory analysis."""
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())

def get_word_frequencies(
    df: pd.DataFrame,
    remove_stopwords: bool = False
) -> pd.Series:
    """Calculate word frequencies across a corpus."""
    counter = Counter()

    stopwords = set(STOPWORDS) - {
        "not", "no", "never", "nor"
    }

    for text in df["text"].dropna():
        words = extract_words(text)

        if remove_stopwords:
            words = [
                word for word in words
                if word not in stopwords
            ]

        counter.update(words)

    return pd.Series(
        dict(counter),
        dtype="int64"
    ).sort_values(ascending=False)

def plot_word_frequencies(
    frequencies: pd.Series,
    top_n: int = 20,
    title: str = "Most Frequent Words"
):
    """Visualize the most frequent words."""
    top_words = frequencies.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.barplot(
        x=top_words.values,
        y=top_words.index,
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("Frequency")
    ax.set_ylabel("Word")

    fig.tight_layout()

    return fig

def get_word_frequencies_by_emotion(
    df: pd.DataFrame,
    label_names: list[str],
    remove_stopwords: bool = True
) -> dict[str, pd.Series]:
    """Calculate word frequencies for each emotion."""
    return {
        label_names[label]: get_word_frequencies(
            group,
            remove_stopwords=remove_stopwords
        )
        for label, group in df.groupby("label")
    }

def plot_emotion_wordclouds(
    emotion_frequencies: dict[str, pd.Series]
):
    """Generate one word cloud for each emotion."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    for ax, (emotion, frequencies) in zip(
        axes.flat,
        emotion_frequencies.items()
    ):
        cloud = WordCloud(
            width=800,
            height=400,
            background_color="white",
            max_words=100,
            random_state=42
        ).generate_from_frequencies(
            frequencies.to_dict()
        )

        ax.imshow(cloud, interpolation="bilinear")
        ax.set_title(emotion.capitalize())
        ax.axis("off")

    fig.tight_layout()

    return fig

def get_document_frequencies(
    df: pd.DataFrame
) -> Counter:
    """Count how many messages contain each word."""
    counter = Counter()

    for text in df["text"].dropna():
        unique_words = set(extract_words(text))
        counter.update(unique_words)

    return counter

def get_associated_words(
    df: pd.DataFrame,
    label: int,
    min_count: int = 10,
    top_n: int = 15
) -> pd.DataFrame:
    """Identify words strongly associated with an emotion."""
    target = df[df["label"] == label]
    others = df[df["label"] != label]

    target_freq = get_document_frequencies(target)
    other_freq = get_document_frequencies(others)

    records = []

    for word, count in target_freq.items():
        if count < min_count:
            continue

        p_target = (count + 1) / (len(target) + 2)

        p_other = (
            other_freq.get(word, 0) + 1
        ) / (len(others) + 2)

        score = math.log2(p_target / p_other)

        records.append({
            "word": word,
            "target_count": count,
            "other_count": other_freq.get(word, 0),
            "association_score": score
        })

    return pd.DataFrame(
        records,
        columns=[
            "word",
            "target_count",
            "other_count",
            "association_score"
        ]
    ).sort_values(
        "association_score",
        ascending=False
    ).head(top_n)