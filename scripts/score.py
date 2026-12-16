"""Score the nodule finder on many scans at once.

For each scan we check where the experts' tumour ended up:
- was it one of the candidate blobs at all?
- was it picked as a nodule?
- what rank did it get? (1 means it was our most nodule-like blob)

With the forest, each scan is judged by a forest trained on the other scans,
so this is a fair test even on the scans the forest learned from.

Then we add it all up so you can see how good the finder is overall.

Example:
    python scripts/get_scan.py lung_001 --out scans/       # get a few scans first
    python scripts/get_scan.py lung_003 --out scans/
    python scripts/score.py scans/
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nodule_finder import find_nodules, load_scan  # noqa: E402


def score_scan(path, method):
    result = find_nodules(load_scan(path), method=method)
    table, summary = result.table, result.summary or {}
    # The table is sorted best first, so the first tumour row's position is its rank.
    on_tumour = table.index[table["is_tumour"]]
    rank = int(on_tumour[0]) + 1 if len(on_tumour) else None
    return {
        "scan": Path(path).stem,
        "tumours": summary.get("tumours", 0),
        "candidates": len(table),
        "picked": int(table["is_nodule"].sum()),
        "found": rank is not None,
        "picked_tumour": bool(table.loc[table["is_tumour"], "is_nodule"].any()),
        "rank": rank,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="a folder of .npz scans")
    parser.add_argument("--method", default="forest", choices=["forest", "kmeans"])
    args = parser.parse_args()

    paths = sorted(args.folder.glob("*.npz"))
    if not paths:
        sys.exit(f"No .npz scans in {args.folder}")
    from functools import partial
    from multiprocessing import Pool

    with Pool() as pool:  # several scans at once, one per processor core
        rows = pool.map(partial(score_scan, method=args.method), paths)
    for row in rows:
        print(row)

    table = pd.DataFrame(rows)
    table = table[table["tumours"] > 0]
    n = len(table)
    rank = table["rank"]
    print()
    print(f"Scans with a tumour outline: {n}")
    print(f"Tumour among the candidates: {table['found'].sum()} of {n}")
    print(f"Tumour picked as a nodule:   {table['picked_tumour'].sum()} of {n}")
    print(f"Tumour is our #1 blob:       {(rank == 1).sum()} of {n}")
    print(f"Tumour in our top 3 blobs:   {(rank <= 3).sum()} of {n}")
    print(f"Average picks per scan:      {table['picked'].mean():.1f}")


if __name__ == "__main__":
    main()
