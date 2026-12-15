"""Pick out the blobs that look like nodules.

Like the original MATLAB project, we use k-means to split the candidates into
two groups without telling it the answers. K-means just looks at the numbers
we measured and puts blobs that look alike in the same group.

Then we decide which group is the "nodule" group: it is the one whose blobs
have the higher nodule score on average (see nodule_score below).

The score also lets us sort the blobs, with the most nodule-like first.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# The measurements k-means gets to look at.
FEATURES = ["diameter_mm", "roundness", "fill", "mean_hu"]


def nodule_score(table: pd.DataFrame) -> pd.Series:
    """A simple 0 to 1 score. Round and bigger means more nodule-like.

    Roundness counts the most: a ball scores high, a stretched-out piece of
    blood vessel scores low. Size helps too: a blob of 5 mm gets half its
    roundness as its score, and a blob of 10 mm or more gets all of it,
    because the small round blobs are very often just a vessel cut across.

    It is not a probability. It is just a handy way to sort the blobs.
    """
    size = np.clip((table["diameter_mm"] - 5) / 5, 0, 1)
    return (table["roundness"] * (0.5 + 0.5 * size)).round(3)


def pick_nodules(table: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Return a copy of the table, best first, with new columns group, score and is_nodule."""
    table = table.copy()
    table["score"] = nodule_score(table) if len(table) else pd.Series(dtype=float)
    if len(table) < 2:
        table["group"] = 0
        table["is_nodule"] = len(table) == 1
        return table.reset_index(drop=True)

    # Put every measurement on the same scale, so a big number like HU
    # doesn't drown out a small one like roundness.
    numbers = StandardScaler().fit_transform(table[FEATURES])
    groups = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(numbers)
    table["group"] = groups

    # The nodule group is the one with the higher average score.
    average = table.groupby("group")["score"].mean()
    nodule_group = int(average.idxmax())
    table["is_nodule"] = table["group"] == nodule_group
    return table.sort_values("score", ascending=False).reset_index(drop=True)
