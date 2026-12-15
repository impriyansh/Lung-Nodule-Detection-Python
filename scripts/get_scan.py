"""Download one lung CT scan from the Medical Segmentation Decathlon and shrink it.

The Decathlon keeps all 63 lung scans in one big 8.5 GB file. We don't want
all of that, so we ask the server for just the bytes of the one scan we need
(and its tumour outline). Our index file says where each scan sits inside the
big file.

Then we make it smaller so it is quick to work with:
- every 2 x 2 block of pixels in a slice becomes 1 pixel (slices stay as they are)
- we cut away the empty space around the body
- we round CT numbers to steps of 4 HU, which you can't see but makes the file smaller

Examples:
    python scripts/get_scan.py lung_057                 # saves data/lung_057.npz
    python scripts/get_scan.py lung_043 --keep-full     # also keeps the original .nii.gz files
    python scripts/get_scan.py --list                   # shows which scans you can get
"""

import argparse
import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "data" / "msd_lung_index.json"


def download_part(url, start, length, out_path):
    """Download only bytes start .. start+length-1 of a file on the web."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(request) as response, open(out_path, "wb") as out:
        shutil.copyfileobj(response, out)
    if Path(out_path).stat().st_size != length:
        sys.exit(f"Download of {out_path} came back the wrong size. Please try again.")


def make_index(url):
    """Walk through the big tar file header by header and note where each file is.

    You only need this if the index file in data/ ever goes missing.
    """
    import tarfile

    files, offset = {}, 0
    while True:
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{offset + 511}"})
        header = urllib.request.urlopen(request).read()
        if len(header) < 512 or header == b"\0" * 512:
            break
        info = tarfile.TarInfo.frombuf(header, "utf-8", "surrogateescape")
        name = info.name.split("Task06_Lung/")[-1]
        if name.endswith(".nii.gz") and not Path(name).name.startswith("._"):
            files[name] = [offset + 512, info.size]
            print(name, flush=True)
        offset += 512 + (info.size + 511) // 512 * 512
    return files


def shrink(image_path, label_path):
    """Turn a full size scan into our small .npz format."""
    sys.path.insert(0, str(ROOT))
    from nodule_finder.scan import load_scan

    scan = load_scan(image_path)
    truth = load_scan(label_path).hu > 0  # the outline file opens the same way as a scan

    hu, z, y, x = scan.hu, *scan.hu.shape
    y, x = y // 2 * 2, x // 2 * 2
    small = hu[:, :y, :x].reshape(z, y // 2, 2, x // 2, 2).mean(axis=(2, 4))
    small_truth = truth[:, :y, :x].reshape(z, y // 2, 2, x // 2, 2).mean(axis=(2, 4)) >= 0.5

    # Cut away the empty space around the body.
    body = (small > -500).any(axis=0)
    rows, cols = np.where(body)
    r0, r1 = max(rows.min() - 2, 0), rows.max() + 3
    c0, c1 = max(cols.min() - 2, 0), cols.max() + 3
    small = small[:, r0:r1, c0:c1]
    small_truth = small_truth[:, r0:r1, c0:c1]

    small = (np.round(np.clip(small, -1000, 1000) / 4) * 4).astype(np.int16)
    spacing = np.array([scan.spacing[0], scan.spacing[1] * 2, scan.spacing[2] * 2], dtype=np.float32)
    return small, spacing, small_truth


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", nargs="?", help="which scan, for example lung_057")
    parser.add_argument("--out", help="a .npz file name or a folder (default data/<case>.npz)")
    parser.add_argument("--keep-full", action="store_true", help="also keep the full size .nii.gz files next to the .npz")
    parser.add_argument("--list", action="store_true", help="list the scans you can download")
    parser.add_argument("--make-index", action="store_true", help="rebuild data/msd_lung_index.json")
    args = parser.parse_args()

    index = json.loads(INDEX.read_text())
    url = index["source"]

    if args.make_index:
        index["files"] = dict(sorted(make_index(url).items()))
        INDEX.write_text(json.dumps(index, indent=1))
        print(f"Saved {INDEX}")
        return

    cases = sorted(Path(n).name.replace(".nii.gz", "") for n in index["files"] if n.startswith("imagesTr/"))
    if args.list or not args.case:
        print("You can download these scans. The number is how much it downloads:")
        for case in cases:
            size = sum(index["files"].get(f"{kind}/{case}.nii.gz", [0, 0])[1]
                       for kind in ("imagesTr", "labelsTr"))
            print(f"  {case}  {size / 1e6:4.0f} MB")
        return
    if args.case not in cases:
        sys.exit(f"I can't find {args.case}. Run with --list to see the names.")

    # Work out where to save. A folder gets <case>.npz inside it, and the
    # name always ends in .npz (numpy would add it anyway).
    out = Path(args.out) if args.out else ROOT / "data"
    if out.is_dir() or (args.out or "").endswith(("/", "\\")):
        out = out / f"{args.case}.npz"
    if out.suffix != ".npz":
        out = out.with_name(out.name + ".npz")
    out.parent.mkdir(parents=True, exist_ok=True)

    # Download into a temporary folder that is always cleaned up, even if
    # something goes wrong halfway.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        paths = {}
        for kind in ("imagesTr", "labelsTr"):
            start, length = index["files"][f"{kind}/{args.case}.nii.gz"]
            paths[kind] = folder / f"{args.case}_{kind}.nii.gz"
            print(f"Downloading {kind}/{args.case}.nii.gz ({length / 1e6:.0f} MB)...", flush=True)
            download_part(url, start, length, paths[kind])

        hu, spacing, truth = shrink(paths["imagesTr"], paths["labelsTr"])
        np.savez_compressed(out, hu=hu, spacing=spacing, truth=truth)
        print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB, {hu.shape[0]} slices)")

        if args.keep_full:
            for path in paths.values():
                shutil.move(str(path), out.parent / path.name)


if __name__ == "__main__":
    main()
