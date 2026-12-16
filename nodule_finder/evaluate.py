"""Compare what we found with the experts' outline.

A blob counts as being on the tumour if a fair part of it is inside the
outline (at least a quarter of the blob), or if it holds at least half of the
tumour. Just touching the outline is not enough: a long, winding vessel blob
can brush past a tumour without really being it.
"""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi


MIN_SHARE_OF_BLOB = 0.25
MIN_SHARE_OF_TUMOUR = 0.5


def blobs_on_tumour(blob_map, tumour):
    """Return the set of blob numbers that count as being on this tumour."""
    inside = blob_map[tumour & (blob_map > 0)]
    if inside.size == 0:
        return set()
    ids, overlap = np.unique(inside, return_counts=True)
    blob_sizes = ndi.sum(blob_map > 0, blob_map, index=ids)
    good = (overlap >= MIN_SHARE_OF_BLOB * blob_sizes) | (overlap >= MIN_SHARE_OF_TUMOUR * tumour.sum())
    return set(ids[good].tolist())


def check_against_truth(blob_map, truth, table):
    """Add a column "is_tumour" to the table and return a short summary.

    The summary says how many outlined tumours there are, how many of them
    were among the candidates, and how many were picked as nodules.
    """
    table = table.copy()
    if truth is None:
        table["is_tumour"] = False
        return table, None

    tumours, count = ndi.label(truth)
    on_tumour = [blobs_on_tumour(blob_map, tumours == t) for t in range(1, count + 1)]
    table["is_tumour"] = table["id"].isin(set().union(*on_tumour))

    found_as_candidate = 0
    found_as_nodule = 0
    # If the blobs haven't been through pick_nodules yet, nothing is picked.
    if "is_nodule" in table.columns:
        is_picked = table["is_nodule"].astype(bool)
    else:
        is_picked = pd.Series(False, index=table.index)
    picked = set(table.loc[is_picked, "id"].tolist())
    for ids in on_tumour:
        found_as_candidate += bool(ids)
        found_as_nodule += bool(ids & picked)

    summary = {
        "tumours": count,
        "found_as_candidate": found_as_candidate,
        "found_as_nodule": found_as_nodule,
        "candidates": int(len(table)),
        "picked": int(len(picked)),
    }
    return table, summary
