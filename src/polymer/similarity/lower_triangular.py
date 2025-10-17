import numpy as np


def vectorize_lower_triangular(m):
    """Convert a square, symmetric matrix to a vector by taking the lower triangular part.

    Args:
        m (np.ndarray): Square, symmetric matrix.

    Returns:
        np.ndarray: Vectorized lower triangular part of the matrix.
    """
    assert m.ndim == 2
    assert m.shape[0] == m.shape[1]
    # assert np.allclose(m, m.T), "Matrix must be symmetric"

    return m[np.tril_indices(m.shape[0], k=-1)]
