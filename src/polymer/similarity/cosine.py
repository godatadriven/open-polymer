import numpy as np
from polymer.similarity.lower_triangular import vectorize_lower_triangular


def cosine_distance_matrix(m: np.ndarray) -> np.ndarray:
    d = m @ m.T
    norm = (m.T * m.T).sum(0, keepdims=True) ** 0.5
    return 1 - d / norm / norm.T


def cosine_distances(embeddings: np.ndarray) -> np.ndarray:
    cosine_matrix = cosine_distance_matrix(embeddings)
    return vectorize_lower_triangular(cosine_matrix)
