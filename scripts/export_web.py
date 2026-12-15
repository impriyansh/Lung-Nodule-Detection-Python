"""Run the nodule finder on a scan and save the results for the web viewer.

It writes three files into web/data/:
- ct.jpg       every slice of the scan, laid out side by side like a contact sheet
- masks.png    the same layout (PNG, so no colour is changed even a little), with the results hidden in the colours:
                 red   = 255 inside the lungs
                 green = the candidate's rank (1 is the most nodule-like), 0 if none
                 blue  = 255 inside the doctors' tumour outline
- results.json the size of the scan and the table of candidates

Example:
    python scripts/export_web.py data/lung_057.npz
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nodule_finder import find_nodules, load_scan  # noqa: E402

# The "lung window": the range of CT numbers we stretch from black to white.
# It makes the lungs and anything inside them easy to see.
WINDOW_LOW, WINDOW_HIGH = -1000, 400


def contact_sheet(stack, columns):
    """Lay a stack of slices out in a grid, left to right, then top to bottom."""
    count, rows, cols = stack.shape[:3]
    grid_rows = math.ceil(count / columns)
    sheet = np.zeros((grid_rows * rows, columns * cols) + stack.shape[3:], dtype=stack.dtype)
    for i in range(count):
        r, c = divmod(i, columns)
        sheet[r * rows:(r + 1) * rows, c * cols:(c + 1) * cols] = stack[i]
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scan", type=Path, help="a .npz or .nii.gz scan")
    parser.add_argument("--out", type=Path, default=ROOT / "web" / "data")
    parser.add_argument("--columns", type=int, default=8, help="slices per row in the contact sheet")
    args = parser.parse_args()

    scan = load_scan(args.scan)
    result = find_nodules(scan)
    table = result.table

    # Check everything and build all three files in memory first, and only
    # then write them. That way a problem never leaves web/data half updated.
    if len(table) > 255:
        sys.exit(f"{len(table)} candidates is too many to fit in one colour channel (255 at most).")

    # The picture of the scan itself.
    gray = (np.clip(scan.hu, WINDOW_LOW, WINDOW_HIGH) - WINDOW_LOW) / (WINDOW_HIGH - WINDOW_LOW) * 255
    ct_sheet = Image.fromarray(contact_sheet(gray.round().astype(np.uint8), args.columns))

    # The results, hidden in the colours. Rank 1 is the top row of the table.
    rank_of = np.zeros(int(result.blob_map.max()) + 1, dtype=np.uint8)
    rank_of[table["id"].to_numpy(dtype=np.intp)] = np.arange(1, len(table) + 1)
    masks = np.zeros(scan.hu.shape + (3,), dtype=np.uint8)
    masks[..., 0] = result.lungs * 255
    masks[..., 1] = rank_of[result.blob_map]
    if scan.truth is not None:
        masks[..., 2] = scan.truth * 255
    mask_sheet = Image.fromarray(contact_sheet(masks, args.columns))

    # Which slices each candidate shows up on.
    candidates = []
    for rank, row in enumerate(table.itertuples(), start=1):
        on_slices = np.flatnonzero((result.blob_map == row.id).any(axis=(1, 2)))
        candidates.append({
            "rank": rank,
            "diameter_mm": round(row.diameter_mm, 1),
            "roundness": round(row.roundness, 2),
            "fill": round(row.fill, 2),
            "mean_hu": round(row.mean_hu),
            "score": round(float(row.score), 3),
            "group": int(row.group),
            "is_nodule": bool(row.is_nodule),
            "is_tumour": bool(row.is_tumour),
            "slice": int(round(row.z)),
            "row": round(row.y, 1),
            "col": round(row.x, 1),
            "first_slice": int(on_slices.min()),
            "last_slice": int(on_slices.max()),
        })

    slices, rows, cols = scan.hu.shape
    info = {
        "name": scan.name,
        "slices": slices,
        "rows": rows,
        "cols": cols,
        "columns": args.columns,
        "spacing_mm": [round(s, 3) for s in scan.spacing],
        "window_hu": [WINDOW_LOW, WINDOW_HIGH],
        "summary": result.summary,
        "candidates": candidates,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    # JPEG keeps the scan picture small enough to load quickly on a phone.
    ct_sheet.save(args.out / "ct.jpg", quality=88, optimize=True)
    mask_sheet.save(args.out / "masks.png", optimize=True)
    (args.out / "results.json").write_text(json.dumps(info, indent=1))
    print(f"Saved web data for {scan.name} to {args.out}")
    print(result.summary)


if __name__ == "__main__":
    main()
