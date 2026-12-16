"""Open a CT scan.

A CT scan is a stack of slices. Each slice is a picture of the chest seen
from the feet up. Every pixel holds a number in Hounsfield units (HU):
air is about -1000, fat about -100, water 0, and bone a few hundred or more.
Lungs are mostly air, so they look dark. Nodules are soft tissue, so they
look bright inside the dark lungs.

We keep the scan as a 3D numpy array shaped (slices, rows, columns), plus the
size of one voxel (one 3D pixel) in millimetres, in the same order.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Scan:
    hu: np.ndarray  # the CT numbers, shape (slices, rows, columns)
    spacing: tuple  # size of one voxel in mm: (between slices, row, column)
    truth: np.ndarray | None = None  # the doctors' tumour outline, if we have one
    name: str = "scan"

    @property
    def voxel_volume(self) -> float:
        """How many cubic millimetres one voxel takes up."""
        return float(np.prod(self.spacing))


def shrink(hu, spacing, truth=None):
    """Make a full size scan half as wide and half as tall, like our samples.

    - every 2 x 2 block of pixels in a slice becomes 1 pixel (slices stay as they are)
    - we cut away the empty space around the body
    - we round CT numbers to steps of 4 HU, which you can't see but makes files smaller

    The forest learned from scans shrunk this way, so new scans must be shrunk
    the same way before it judges them. Returns (hu, spacing, truth).
    """
    z, y, x = hu.shape
    y, x = y // 2 * 2, x // 2 * 2
    small = hu[:, :y, :x].reshape(z, y // 2, 2, x // 2, 2).mean(axis=(2, 4))
    if truth is not None:
        truth = truth[:, :y, :x].reshape(z, y // 2, 2, x // 2, 2).mean(axis=(2, 4)) >= 0.5

    # Cut away the empty space around the body.
    body = (small > -500).any(axis=0)
    if body.any():
        rows, cols = np.where(body)
        r0, r1 = max(rows.min() - 2, 0), rows.max() + 3
        c0, c1 = max(cols.min() - 2, 0), cols.max() + 3
        small = small[:, r0:r1, c0:c1]
        if truth is not None:
            truth = truth[:, r0:r1, c0:c1]

    small = (np.round(np.clip(small, -1000, 1000) / 4) * 4).astype(np.int16)
    spacing = (float(spacing[0]), float(spacing[1]) * 2, float(spacing[2]) * 2)
    return small, spacing, truth


def load_scan(path, truth_path=None) -> Scan:
    """Open a scan saved as .npz (our sample format) or .nii / .nii.gz.

    .npz files are already in our shrunk format. A .nii scan is full size, so
    we turn it so the front of the chest is at the top of each slice (the way
    doctors usually look at it), and shrink it like our samples. You can also
    give the .nii file of a tumour outline as truth_path.

    The scan's name comes from the "name" saved inside a .npz file, or else
    from the file name. The forest uses it to leave this scan out of training.
    """
    path = Path(path)
    if path.suffix == ".npz":
        data = np.load(path)
        truth = data["truth"].astype(bool) if "truth" in data.files else None
        name = str(data["name"]) if "name" in data.files else path.stem
        return Scan(
            hu=data["hu"].astype(np.int16),
            spacing=tuple(float(s) for s in data["spacing"]),
            truth=truth,
            name=name,
        )

    if path.name.endswith(".nii") or path.name.endswith(".nii.gz"):
        hu, spacing = _read_nifti(path)
        truth = _read_nifti(truth_path)[0] > 0 if truth_path else None
        hu, spacing, truth = shrink(hu, spacing, truth)
        return Scan(hu=hu, spacing=spacing, truth=truth, name=path.name.split(".")[0])

    raise ValueError(f"I don't know how to open {path.name}. Use .npz, .nii or .nii.gz.")


def _read_nifti(path):
    import nibabel as nib

    image = nib.as_closest_canonical(nib.load(str(path)))  # now x=right, y=front, z=up
    hu = np.asarray(image.dataobj).astype(np.int16)
    sx, sy, sz = image.header.get_zooms()[:3]
    # Change the order to (slices, rows, columns), then flip so the front
    # of the chest is at the top and the patient's right is on our left.
    hu = np.transpose(hu, (2, 1, 0))[:, ::-1, ::-1]
    return np.ascontiguousarray(hu), (float(sz), float(sy), float(sx))
