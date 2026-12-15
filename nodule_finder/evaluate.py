"""Compare what we found with the doctors' outline.

A blob counts as a hit if it touches the outlined tumour at all.
"""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi


def check_against_truth(blob_map, truth, table):
    """Add a column "is_tumour" to the table and return a short summary.

    The summary says how many outlined tumours there are, how many of them
    were among the candidates, and how many were picked as nodules.
    """
    table = table.copy()
    if truth is None:
        table["is_tumour"] = False
        return table, None

    touched = set(np.unique(blob_map[truth & (blob_map > 0)]).tolist())
    table["is_tumour"] = table["id"].isin(touched)

    tumours, count = ndi.label(truth)
    found_as_candidate = 0
    found_as_nodule = 0
    # If the blobs haven't been through pick_nodules yet, nothing is picked.
    if "is_nodule" in table.columns:
        is_picked = table["is_nodule"].astype(bool)
    else:
        is_picked = pd.Series(False, index=table.index)
    picked = set(table.loc[is_picked, "id"].tolist())
    for t in range(1, count + 1):
        ids = set(np.unique(blob_map[(tumours == t) & (blob_map > 0)]).tolist())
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
