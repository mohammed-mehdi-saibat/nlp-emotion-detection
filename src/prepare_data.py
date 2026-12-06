from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import (
    fetch_dataset,
    convert_to_dataframes
)

from src.preprocessing import (
    normalize_dataframe,
    clean_dataset,
    prevent_data_leakage,
    validate_cleaned_splits,
    determine_max_length,
    tokenize_sentences,
    build_vectorizer,
    encode_dataset,
    calculate_class_weights,
    save_preprocessing_artifacts
)


def stratify_splits(splits, seed=42):
    """Repartition the deduplicated corpus while keeping each split's size."""
    sizes = {name: len(frame) for name, frame in splits.items()}
    corpus = pd.concat(splits.values(), ignore_index=True)
    train, holdout = train_test_split(
        corpus, train_size=sizes["train"], stratify=corpus["label"], random_state=seed,
    )
    validation, test = train_test_split(
        holdout, train_size=sizes["validation"], stratify=holdout["label"], random_state=seed,
    )
    return {
        name: frame.reset_index(drop=True)
        for name, frame in (("train", train), ("validation", validation), ("test", test))
    }


def main():
    parser = ArgumentParser(description="Build the preprocessing release.")
    parser.add_argument(
        "--stratified", action="store_true",
        help="Create new stratified splits instead of retaining the original benchmark splits.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    dataset = fetch_dataset()

    label_names = dataset["train"].features["label"].names

    dataframes = convert_to_dataframes(dataset)

    cleaned = {
        name: clean_dataset(normalize_dataframe(df))
        for name, df in dataframes.items()
    }

    final_dataframes = prevent_data_leakage(cleaned)
    if args.stratified:
        final_dataframes = stratify_splits(final_dataframes)

    validation = validate_cleaned_splits(
        final_dataframes
    )

    if not validation["passed"].all():
        raise ValueError("Dataset validation failed.")

    train_texts = final_dataframes[
        "train"
    ]["normalized_text"]

    max_length = determine_max_length(train_texts)

    train_tokens = tokenize_sentences(train_texts)

    vectorizer = build_vectorizer(
        train_texts,
        max_length
    )

    arrays = {}

    for split_name, suffix in [
        ("train", "train"),
        ("validation", "val"),
        ("test", "test")
    ]:

        X, y = encode_dataset(
            final_dataframes[split_name],
            vectorizer
        )

        arrays[f"X_{suffix}"] = X
        arrays[f"y_{suffix}"] = y

    class_weights = calculate_class_weights(
        arrays["y_train"]
    )

    save_preprocessing_artifacts(
        project_root=project_root,
        dataframes=final_dataframes,
        arrays=arrays,
        train_tokens=train_tokens,
        vectorizer=vectorizer,
        label_names=label_names,
        class_weights=class_weights,
        split_strategy="stratified_seed_42" if args.stratified else "official",
    )

    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()
