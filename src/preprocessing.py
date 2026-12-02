import re
import pandas as pd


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
