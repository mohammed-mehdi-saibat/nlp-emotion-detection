from tensorflow import keras


def build_simple_rnn(
    embedding_layer: keras.layers.Embedding,
    max_length: int,
    recurrent_units: int,
    dropout: float,
    num_classes: int,
) -> keras.Model:
    """Build an uncompiled SimpleRNN classifier."""
    inputs = keras.Input(shape=(max_length,), dtype="int32")
    encoded = embedding_layer(inputs)
    encoded = keras.layers.SimpleRNN(recurrent_units)(encoded)
    encoded = keras.layers.Dropout(dropout)(encoded)
    probabilities = keras.layers.Dense(num_classes, activation="softmax")(encoded)
    return keras.Model(inputs, probabilities, name="simple_rnn")


def build_lstm(
    embedding_layer: keras.layers.Embedding,
    max_length: int,
    recurrent_units: int,
    dropout: float,
    num_classes: int,
) -> keras.Model:
    """Build an uncompiled emotion classifier."""
    inputs = keras.Input(shape=(max_length,), dtype="int32")
    encoded = embedding_layer(inputs)
    encoded = keras.layers.LSTM(recurrent_units)(encoded)
    encoded = keras.layers.Dropout(dropout)(encoded)
    probabilities = keras.layers.Dense(num_classes, activation="softmax")(encoded)
    return keras.Model(inputs, probabilities, name="keras_lstm")
