"""Make the forest's training examples: data/training_blobs.csv.

We run the first steps of the pipeline (lungs, candidate blobs, measurements)
on every scan in a folder, and mark each blob "tumour" if it touches the
experts' tumour outline (the same rule as nodule_finder/evaluate.py). The forest in nodule_finder/classify.py learns from
this file.

Example:
    for each scan you want:  python scripts/get_scan.py lung_001 --out scans/
    python scripts/train.py scans/
    python scripts/score.py scans/      # then see how well it does
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nodule_finder import find_candidates, load_scan, measure_candidates, segment_lungs  # noqa: E402
from nodule_finder.evaluate import blobs_on_tumour  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
from nodule_finder.classify import FOREST_FEATURES, TRAINING_FILE  # noqa: E402


def examples_from(path):
    scan = load_scan(path)
    if scan.truth is None:
        return None
    lungs = segment_lungs(scan.hu, scan.spacing)
    blob_map, _ = find_candidates(scan.hu, lungs, scan.spacing)
    table = measure_candidates(scan.hu, blob_map, scan.spacing, lungs)
    tumours, count = ndi.label(scan.truth)
    on_tumour = set().union(set(), *(blobs_on_tumour(blob_map, tumours == t) for t in range(1, count + 1)))
    table["is_tumour"] = table["id"].isin(on_tumour)
    table.insert(0, "scan", scan.name)
    return table[["scan", *FOREST_FEATURES, "is_tumour"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="a folder of .npz scans with tumour outlines")
    parser.add_argument("--out", type=Path, default=TRAINING_FILE)
    parser.add_argument("--force", action="store_true",
                        help="replace the shipped training file even with fewer than 20 scans")
    args = parser.parse_args()

    paths = sorted(args.folder.glob("*.npz"))
    if not paths:
        sys.exit(f"No .npz scans in {args.folder}")
    with Pool() as pool:  # several scans at once, one per processor core
        tables = [t for t in pool.map(examples_from, paths) if t is not None]
    if not tables:
        sys.exit("None of these scans has a tumour outline, so there is nothing to learn from.")
    if len(tables) < 20 and args.out == TRAINING_FILE and not args.force:
        sys.exit(f"Only {len(tables)} scans. That would replace the shipped training file "
                 f"(made from 63 scans) with a much weaker one. Use --out to save it somewhere "
                 f"else, or --force if you really mean it.")
    examples = pd.concat(tables, ignore_index=True).round(4)
    if not examples["is_tumour"].any():
        sys.exit("No blob in these scans lands on a tumour, so there is nothing to learn from.")
    examples.to_csv(args.out, index=False)
    print(f"Saved {len(examples)} blobs from {len(tables)} scans to {args.out} "
          f"({int(examples['is_tumour'].sum())} touch a tumour)")


if __name__ == "__main__":
    main()
