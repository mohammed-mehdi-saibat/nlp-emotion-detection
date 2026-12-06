import time
import json
from pathlib import Path

import tensorflow as tf

from src.training_config import TRAINING_CONFIG


def set_random_seed(seed: int = 42) -> None:
    """Set Python, NumPy and TensorFlow seeds."""

    tf.keras.utils.set_random_seed(seed)

def compile_model(model, config=None):
    """Compile a multiclass classification model."""

    config = config or TRAINING_CONFIG

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config["learning_rate"]
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

def get_callbacks(config=None):
    """Create fresh training callbacks."""

    config = config or TRAINING_CONFIG

    return [
        tf.keras.callbacks.EarlyStopping(
            monitor=config["monitor"],
            mode="min",
            patience=config["patience"],
            restore_best_weights=True
        )
    ]

def train_model(
    model_factory,
    data: dict,
    config=None,
    *,
    training_view=None,
):
    """Build and train a fresh classifier."""

    config = config or TRAINING_CONFIG

    tf.keras.backend.clear_session()

    set_random_seed(config["seed"])

    model = model_factory()

    fit_model = model if training_view is None else training_view(model)
    compile_model(fit_model, config)

    start_time = time.perf_counter()

    history = fit_model.fit(
        data["X_train"],
        data["y_train"],

        validation_data=(
            data["X_val"],
            data["y_val"]
        ),

        class_weight=data["class_weights"],

        batch_size=config["batch_size"],
        epochs=config["epochs"],
        callbacks=get_callbacks(config),
        shuffle=True,
        verbose=1
    )

    training_time = time.perf_counter() - start_time

    metadata = {
        "training_time_seconds": training_time,
        "parameter_count": model.count_params(),
        "epochs_completed": len(history.epoch),
        "best_val_loss": float(
            min(history.history["val_loss"])
        ),
        "training_config": dict(config)
    }

    return model, history.history, metadata

def save_experiment(
    model,
    history: dict,
    metadata: dict,
    experiment_name: str,
    project_root: Path
) -> None:
    """Persist model, history and experiment metadata."""

    experiment_dir = (
        project_root
        / "artifacts"
        / "models"
        / experiment_name
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model.save(experiment_dir / "model.keras")

    with (experiment_dir / "history.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(history, file, indent=4)

    with (experiment_dir / "metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)
