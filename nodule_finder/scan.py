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


def load_scan(path) -> Scan:
    """Open a scan saved as .npz (our small sample format) or .nii / .nii.gz.

    For .nii files we turn the picture so the front of the chest is at the
    top of each slice, the way doctors usually look at it.
    """
    path = Path(path)
    if path.suffix == ".npz":
        data = np.load(path)
        truth = data["truth"].astype(bool) if "truth" in data.files else None
        return Scan(
            hu=data["hu"].astype(np.int16),
            spacing=tuple(float(s) for s in data["spacing"]),
            truth=truth,
            name=path.stem,
        )

    if path.name.endswith(".nii") or path.name.endswith(".nii.gz"):
        import nibabel as nib

        image = nib.as_closest_canonical(nib.load(str(path)))  # now x=right, y=front, z=up
        hu = np.asarray(image.dataobj).astype(np.int16)
        sx, sy, sz = image.header.get_zooms()[:3]
        # Change the order to (slices, rows, columns), then flip so the front
        # of the chest is at the top and the patient's right is on our left.
        hu = np.transpose(hu, (2, 1, 0))[:, ::-1, ::-1]
        return Scan(hu=np.ascontiguousarray(hu), spacing=(float(sz), float(sy), float(sx)),
                    name=path.name.split(".")[0])

    raise ValueError(f"I don't know how to open {path.name}. Use .npz, .nii or .nii.gz.")
