"""Pick out the blobs that look like nodules.

There are two ways to do this here.

"forest" (the default) learns from examples. We ran the earlier steps on 63
scans that have an expert tumour outline, and saved every candidate blob's
measurements in data/training_blobs.csv, marked "tumour" or "not tumour".
A random forest is a few hundred small yes/no question trees, each trained on
a random part of those examples. To judge a new blob, every tree votes, and
the share of "tumour" votes is the blob's score. Blobs with at least a quarter
of the votes (PICK_LEVEL) are picked as nodules.

To keep the results honest, when the scan you are looking at is one of the 63
training scans, we leave that scan out and train on the other 62. So the
forest never gets to see the answer for the scan it is judging.

"kmeans" is the original MATLAB project's way, kept so you can compare.
K-means splits the blobs into two groups without being told any answers, and
the group whose blobs are rounder and bigger on average is called nodules.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

TRAINING_FILE = Path(__file__).resolve().parent.parent / "data" / "training_blobs.csv"

# The measurements the forest gets to look at.
# Every one is in mm or HU, never in pixels or slices, so it means the same
# thing on scans with different voxel sizes.
FOREST_FEATURES = ["diameter_mm", "roundness", "fill", "mean_hu", "spread_hu", "height_mm",
                   "wall_touch", "depth_mm"]
# A blob needs at least this share of the trees' votes to be picked.
PICK_LEVEL = 0.25

# The measurements k-means gets to look at.
KMEANS_FEATURES = ["diameter_mm", "roundness", "fill", "mean_hu"]


def shape_score(table: pd.DataFrame) -> pd.Series:
    """The simple score used with k-means. Round and bigger means more nodule-like.

    Roundness counts the most: a ball scores high, a stretched-out piece of
    blood vessel scores low. Size helps too: a blob of 5 mm gets half its
    roundness as its score, and a blob of 10 mm or more gets all of it.
    """
    size = np.clip((table["diameter_mm"] - 5) / 5, 0, 1)
    return table["roundness"] * (0.5 + 0.5 * size)


@lru_cache(maxsize=4)
def trained_forest(leave_out: str | None = None) -> RandomForestClassifier:
    """Train the forest on the saved examples, leaving one scan out if asked.

    Training takes about a second, so we keep the last few forests around.
    """
    if not TRAINING_FILE.exists():
        raise FileNotFoundError(
            f"{TRAINING_FILE} is missing. Make it with scripts/train.py, or use method='kmeans'.")
    examples = pd.read_csv(TRAINING_FILE)
    if leave_out is not None:
        examples = examples[examples["scan"] != leave_out]
    labels = examples["is_tumour"].astype(bool)
    if labels.nunique() < 2:
        raise ValueError(
            f"{TRAINING_FILE.name} needs examples of both tumours and non-tumours from other scans. "
            "Rebuild it from more scans with scripts/train.py.")
    forest = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,              # each answer must be backed by at least 3 examples
        class_weight="balanced_subsample",  # tumours are rare, so give them extra weight
        random_state=0,                  # same forest every time
    )
    forest.fit(examples[FOREST_FEATURES], labels)
    return forest


def pick_nodules(table: pd.DataFrame, method: str = "forest", scan_name: str | None = None,
                 seed: int = 0) -> pd.DataFrame:
    """Return a copy of the table, best first, with new columns score and is_nodule.

    method is "forest" or "kmeans". scan_name is the scan the blobs came from.
    The forest leaves that scan out of its training examples.
    """
    table = table.copy()
    if method == "forest":
        table["group"] = 0
        if len(table):
            forest = trained_forest(scan_name)
            votes = forest.predict_proba(table[FOREST_FEATURES])
            table["score"] = votes[:, list(forest.classes_).index(True)]
        else:
            table["score"] = pd.Series(dtype=float)
        table["is_nodule"] = table["score"] >= PICK_LEVEL
    elif method == "kmeans":
        table = _pick_with_kmeans(table, seed)
    else:
        raise ValueError(f"method must be 'forest' or 'kmeans', not {method!r}")
    # Sort on the full score first, and only then round it for showing.
    table = table.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    table["score"] = table["score"].round(3)
    return table


def _pick_with_kmeans(table, seed):
    table["score"] = shape_score(table) if len(table) else pd.Series(dtype=float)
    if len(table) < 2:
        table["group"] = 0
        table["is_nodule"] = len(table) == 1
        return table

    # Put every measurement on the same scale, so a big number like HU
    # doesn't drown out a small one like roundness.
    numbers = StandardScaler().fit_transform(table[KMEANS_FEATURES])
    table["group"] = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(numbers)

    # The nodule group is the one with the higher average score.
    nodule_group = int(table.groupby("group")["score"].mean().idxmax())
    table["is_nodule"] = table["group"] == nodule_group
    return table
