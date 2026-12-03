from pathlib import Path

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


def main():

    project_root = Path(__file__).resolve().parent.parent

    dataset = fetch_dataset()

    label_names = dataset["train"].features["label"].names

    dataframes = convert_to_dataframes(dataset)

    cleaned = {
        name: clean_dataset(normalize_dataframe(df))
        for name, df in dataframes.items()
    }

    final_dataframes = prevent_data_leakage(cleaned)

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
        class_weights=class_weights
    )

    print("Preprocessing completed successfully.")


if __name__ == "__main__":
    main()