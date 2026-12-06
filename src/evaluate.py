"""Compare saved classifiers on the shared release and select on validation."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from tensorflow import keras

from src.preprocessing import (
    get_file_hash,
    load_json,
    load_preprocessing_artifacts,
    save_json,
)
from src.train_experiments import CONTROLS, MODELS, ROOT, manifest_hash


def evaluate(root: Path, *, balance="smote", model_names=None):
    data = load_preprocessing_artifacts(root)
    labels = data["config"]["label_names"]
    indices = list(range(len(labels)))
    fingerprint = manifest_hash(root)
    models_dir = root / "artifacts/models"
    prefix = "smote_" if balance == "smote" else ""
    candidates = tuple(f"{prefix}{name}" for name in (model_names or MODELS))
    controls = () if model_names else (f"{prefix}{name}" for name in CONTROLS)
    names = [
        *candidates,
        *(name for name in controls if (models_dir / name / "model.keras").is_file()),
    ]
    metadata = {}
    for name in names:
        directory = models_dir / name
        if not (directory / "model.keras").is_file():
            raise FileNotFoundError(
                f"Modèle manquant : {name}. Lance python -m src.train_experiments --balance {balance}."
            )
        metadata[name] = load_json(directory / "metadata.json")
        if metadata[name].get("manifest_sha256") != fingerprint:
            raise ValueError(
                f"{name} ne correspond pas au prétraitement. Relance l’entraînement."
            )

    output = root / ("reports/evaluation_smote" if prefix else "reports/evaluation")
    if model_names:
        output = output / "_vs_".join(model_names)
    output.mkdir(parents=True, exist_ok=True)
    counts = np.bincount(data["y_train"], minlength=len(labels))
    resampled = metadata[candidates[0]].get("resampled_class_counts")
    pd.DataFrame(
        {
            "emotion": labels,
            "original_train": counts,
            "effective_train": (
                [resampled[str(index)] for index in indices] if resampled else counts
            ),
        }
    ).to_csv(output / "training_distribution.csv", index=False)
    validation_rows = []
    for name in names:
        model = keras.models.load_model(
            models_dir / name / "model.keras", compile=False
        )
        val_scores = model.predict(data["X_val"], batch_size=128, verbose=0)
        report = classification_report(
            data["y_val"],
            val_scores.argmax(axis=1),
            labels=indices,
            target_names=labels,
            output_dict=True,
            zero_division=0,
        )
        macro = report["macro avg"]["f1-score"]
        critical = (report["anger"]["recall"] + report["fear"]["recall"]) / 2
        validation_rows.append(
            {
                "model": name,
                "macro_f1": macro,
                "critical_recall": critical,
                "selection_score": (macro + critical) / 2,
            }
        )
        keras.backend.clear_session()

    validation = pd.DataFrame(validation_rows).sort_values(
        ["selection_score", "macro_f1", "model"], ascending=[False, False, True]
    )
    selected = validation.loc[validation["model"].isin(candidates), "model"].iloc[0]
    validation.to_csv(output / "validation.csv", index=False)

    rows = []
    y = data["y_test"]
    test_frame = pd.read_csv(root / "data/processed/test.csv")
    if not np.array_equal(test_frame["label"].to_numpy(), y):
        raise ValueError("Les labels du CSV de test diffèrent des labels encodés.")
    messages = test_frame["text"]
    for name in names:
        model = keras.models.load_model(
            models_dir / name / "model.keras", compile=False
        )
        scores = model.predict(data["X_test"], batch_size=128, verbose=0)
        keras.backend.clear_session()
        predicted = scores.argmax(axis=1)
        if name == selected:
            selected_scores = scores
        report = classification_report(
            y,
            predicted,
            labels=indices,
            target_names=labels,
            output_dict=True,
            zero_division=0,
        )
        class_rows = {
            label: report[label] for label in (*labels, "macro avg", "weighted avg")
        }
        pd.DataFrame.from_dict(class_rows, orient="index").to_csv(
            output / f"{name}_classes.csv", index_label="label"
        )
        rows.append(
            {
                "model": name,
                "accuracy": report["accuracy"],
                "macro_f1": report["macro avg"]["f1-score"],
                "weighted_f1": report["weighted avg"]["f1-score"],
                "anger_recall": report["anger"]["recall"],
                "fear_recall": report["fear"]["recall"],
                "training_seconds": metadata[name]["training_time_seconds"],
                "word2vec_seconds": metadata[name].get("word2vec_training_seconds", 0),
                "epochs": metadata[name]["epochs_completed"],
                "parameters": metadata[name]["parameter_count"],
                "model_bytes": (models_dir / name / "model.keras").stat().st_size,
            }
        )
        display = ConfusionMatrixDisplay.from_predictions(
            y,
            predicted,
            labels=indices,
            display_labels=labels,
            cmap="Blues",
            xticks_rotation=35,
            colorbar=False,
        )
        display.ax_.set_title(name)
        display.figure_.tight_layout()
        display.figure_.savefig(output / f"{name}_confusion.png", dpi=135)
        plt.close(display.figure_)

    pd.DataFrame(rows).to_csv(output / "test_summary.csv", index=False)
    scores = selected_scores
    predicted = scores.argmax(axis=1)
    wrong = np.flatnonzero(y != predicted)
    errors = pd.DataFrame(
        {
            "text": messages.iloc[wrong].to_numpy(),
            "actual": np.array(labels)[y[wrong]],
            "predicted": np.array(labels)[predicted[wrong]],
            "score": scores[wrong].max(axis=1),
        }
    )
    errors.to_csv(output / "selected_errors.csv", index=False)
    errors.groupby(["actual", "predicted"]).size().sort_values(ascending=False).rename(
        "count"
    ).to_csv(output / "selected_confusions.csv")
    save_json(
        {
            "model": selected,
            "manifest_sha256": fingerprint,
            "model_sha256": get_file_hash(models_dir / selected / "model.keras"),
        },
        models_dir / "selection.json",
    )
    print(f"Selected on validation: {selected}\nReports: {output}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--balance", choices=("class_weights", "smote"), default="smote"
    )
    parser.add_argument(
        "--model",
        choices=MODELS,
        action="append",
        help="Evaluate only these named classifiers",
    )
    args = parser.parse_args()
    evaluate(ROOT, balance=args.balance, model_names=args.model)
