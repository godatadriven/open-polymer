import numpy as np
import pandas as pd
import seaborn as sns

from polymer.similarity.cosine import cosine_distances
from polymer.similarity.distance import pairwise_abs_distance
from polymer.similarity.lower_triangular import vectorize_lower_triangular


def make_df(data: pd.DataFrame, emb_dict: dict[str, np.ndarray], properties=list[str]):
    emb_names = list(emb_dict.keys())
    columns = properties + emb_names
    df = pd.DataFrame(columns=columns)

    for prop in properties:
        prop_array = data[prop].to_numpy()
        abs_prop = pairwise_abs_distance(prop_array)
        df[prop] = vectorize_lower_triangular(abs_prop)

    for emb_name, emb in emb_dict.items():
        df[emb_name] = cosine_distances(emb)


def make_lm_plot(df, emb_names: list[str], properties=list[str]):
    g = sns.PairGrid(df, x_vars=properties, y_vars=emb_names, height=4, aspect=1, dropna=True)
    g.map(sns.regplot)

    # g = sns.regplot(data=df, x=properties[0], y=emb_names[0], dropna=True)
