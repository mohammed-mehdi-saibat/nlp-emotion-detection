TRAINING_CONFIG = {
    "seed": 42,
    "embedding_dim": 100,
    "recurrent_units": 64,
    "dropout": 0.2,
    "batch_size": 64,
    "epochs": 20,
    "patience": 3,
    "learning_rate": 0.001,
    "monitor": "val_loss"
}


WORD2VEC_CONFIG = {
    "vector_size": TRAINING_CONFIG["embedding_dim"],
    "window": 5,
    "min_count": 2,
    "epochs": 10,
    "seed": TRAINING_CONFIG["seed"],
    "workers": 1
}