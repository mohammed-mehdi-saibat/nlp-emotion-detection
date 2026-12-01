import pandas as pd
from datasets import load_dataset, DatasetDict


def fetch_dataset() -> DatasetDict:
    """Load the Emotion dataset with its original splits."""
    return load_dataset("dair-ai/emotion", "split")


def convert_to_dataframes(dataset: DatasetDict) -> dict[str, pd.DataFrame]:
    """Convert each dataset split into a pandas DataFrame."""
    return {
        split_name: split_data.to_pandas() for split_name, split_data in dataset.items()
    }
