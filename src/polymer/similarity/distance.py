import numpy as np


def pairwise_abs_distance(v: np.ndarray) -> np.ndarray:
    """Compute the absolute distance matrix for a given 2D array.

    Args:
        v (np.ndarray): 2D array where each row is a vector.

    Returns:
        np.ndarray: Absolute distance matrix.
    """
    return np.abs(np.subtract.outer(v, v))
