"""Run every step in order."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .candidates import find_candidates
from .classify import pick_nodules
from .evaluate import check_against_truth
from .features import measure_candidates
from .lungs import segment_lungs
from .scan import Scan


@dataclass
class Result:
    scan: Scan
    lungs: np.ndarray      # True inside the lungs
    blob_map: np.ndarray   # each voxel holds its candidate number, or 0
    table: pd.DataFrame    # one row per candidate, best first
    summary: dict | None   # how we did against the doctors' outline, if we have it

    @property
    def nodules(self) -> pd.DataFrame:
        """Only the candidates we picked as nodules."""
        return self.table[self.table["is_nodule"]]


def find_nodules(scan: Scan, method: str = "forest") -> Result:
    """Run every step. method is "forest" (the default) or "kmeans" (the original way)."""
    lungs = segment_lungs(scan.hu, scan.spacing)
    blob_map, _ = find_candidates(scan.hu, lungs, scan.spacing)
    table = measure_candidates(scan.hu, blob_map, scan.spacing, lungs)
    table = pick_nodules(table, method=method, scan_name=scan.name)
    table, summary = check_against_truth(blob_map, scan.truth, table)
    return Result(scan=scan, lungs=lungs, blob_map=blob_map, table=table, summary=summary)
