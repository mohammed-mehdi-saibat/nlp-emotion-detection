import pandas as pd

from datasets import load_dataset, DatasetDict


DATASET_NAME = "dair-ai/emotion"
DATASET_CONFIG = "split"
DATASET_REVISION = "cab853a1dbdf4c42c2b3ef2173804746df8825fe"


def fetch_dataset() -> DatasetDict:
    """Load the Emotion dataset from a fixed revision."""

    return load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        revision=DATASET_REVISION
    )


def convert_to_dataframes(
    dataset: DatasetDict
) -> dict[str, pd.DataFrame]:
    """Convert each dataset split into a pandas DataFrame."""

    return {
        split_name: split_data.to_pandas()
        for split_name, split_data in dataset.items()
    }