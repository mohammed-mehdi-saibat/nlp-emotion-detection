from tensorflow.keras.layers import Embedding


def build_keras_embedding(vocab_size: int, embedding_dim: int) -> Embedding:
    """Create a trainable embedding that masks the padding ID 0."""
    return Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True)
