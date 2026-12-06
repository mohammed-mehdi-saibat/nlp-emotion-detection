import numpy as np
from tensorflow.keras.layers import Embedding

from src.training_config import WORD2VEC_CONFIG


def build_keras_embedding(vocab_size: int, embedding_dim: int) -> Embedding:
    """Create a trainable embedding that masks the padding ID 0."""
    return Embedding(input_dim=vocab_size, output_dim=embedding_dim, mask_zero=True)


def train_word2vec(train_tokens, method, config=None):
    """Learn vectors from the tokenized training split."""
    methods = {"cbow": 0, "skipgram": 1}
    if method not in methods:
        raise ValueError("method must be 'cbow' or 'skipgram'")

    from gensim.models import Word2Vec

    settings = {**WORD2VEC_CONFIG, **(config or {})}
    return Word2Vec(sentences=train_tokens, sg=methods[method], **settings)


def build_embedding_matrix(vocabulary, word2vec, embedding_dim, seed=42):
    """Align pretrained vectors with Keras IDs and initialize missing words."""
    if vocabulary[:2] != ["", "[UNK]"]:
        raise ValueError("Expected padding and OOV at vocabulary indices 0 and 1.")
    if word2vec.wv.vector_size != embedding_dim:
        raise ValueError("The Word2Vec dimension must match embedding_dim.")

    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, 0.05, (len(vocabulary), embedding_dim)).astype(np.float32)
    matrix[0] = 0
    for index, word in enumerate(vocabulary[2:], start=2):
        if word in word2vec.wv:
            matrix[index] = word2vec.wv[word]
    return matrix


def get_embedding_coverage(vocabulary, word2vec):
    """Return the number of covered words and the total, excluding padding and OOV."""
    words = vocabulary[2:]
    return sum(word in word2vec.wv for word in words), len(words)


def build_pretrained_embedding(matrix, trainable=True):
    """Create an independent Keras embedding initialized from the matrix."""
    return Embedding(
        input_dim=matrix.shape[0],
        output_dim=matrix.shape[1],
        weights=[matrix.copy()],
        mask_zero=True,
        trainable=trainable,
    )
