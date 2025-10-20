import numpy as np
import pandas as pd
from polymer.similarity.cosine import cosine_distances
from polymer.similarity.distance import pairwise_abs_distance
from polymer.similarity.lower_triangular import vectorize_lower_triangular
from sklearn.feature_selection import r_regression


def run_r_regression(df: pd.DataFrame, col: str, embedding: np.ndarray) -> pd.DataFrame:
    cos = cosine_distances(embedding)

    prop = df[col].to_numpy()
    abs_prop = pairwise_abs_distance(prop)
    pad_prop = vectorize_lower_triangular(abs_prop)
    mask_prop = ~np.isnan(pad_prop)

    return r_regression(cos[mask_prop].reshape(-1, 1), pad_prop[mask_prop].reshape(-1, 1))[0]


# TODO(jetze): Test if correlation is significantly different from zero.
# def run_f_regression():
# ...
