"""Measure each candidate blob.

For every blob we write down a few simple numbers that help tell a nodule
apart from a cut piece of blood vessel:

- diameter_mm: how wide a ball with the same volume would be
- roundness:   shortest width divided by longest width. A ball is close to 1,
               a long thin vessel is close to 0
- fill:        how much of its bounding box the blob fills. Round blobs fill
               about half of it, twisty vessel bits fill much less
- mean_hu:     how bright it is on average
- spread_hu:   how much the brightness changes inside it
- slices:      how many slices it shows up on
- height_mm:   how tall it is from top to bottom, in mm
- wall_touch:  how much of the blob sits right against the edge of the lung.
               The heart and chest wall bulge into the lung area, and those
               bits hug the edge. A tumour usually has lung all around it
- depth_mm:    how far the deepest part of the blob is from the lung edge
- z, y, x:     where its middle is (slice, row, column)
"""

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import regionprops

COLUMNS = ["id", "diameter_mm", "roundness", "fill", "mean_hu", "spread_hu", "slices",
           "height_mm", "wall_touch", "depth_mm", "z", "y", "x"]
TOUCHING_MM = 2.0  # this close to the lung edge counts as touching it


def measure_candidates(hu, blob_map, spacing, lungs) -> pd.DataFrame:
    # For every voxel inside the lungs: how many mm to the nearest edge of the lung.
    to_edge = ndi.distance_transform_edt(lungs, sampling=spacing)

    rows = []
    for blob in regionprops(blob_map, intensity_image=hu, spacing=spacing):
        z0, y0, x0, z1, y1, x1 = blob.bbox
        voxels = blob.num_pixels
        volume_mm3 = voxels * float(np.prod(spacing))
        longest = blob.axis_major_length
        shortest = blob.axis_minor_length
        # A blob only one slice thick has no real depth, so its shortest
        # width is just one slice thickness.
        if z1 - z0 == 1:
            shortest = spacing[0]
        values = hu[blob.slice][blob.image]
        edge = to_edge[blob.slice][blob.image]
        cz, cy, cx = (np.array(blob.centroid) / np.array(spacing))
        rows.append({
            "id": blob.label,
            "diameter_mm": (6 * volume_mm3 / np.pi) ** (1 / 3),
            "roundness": float(shortest / longest) if longest > 0 else 0.0,
            "fill": voxels / float((z1 - z0) * (y1 - y0) * (x1 - x0)),
            "mean_hu": float(values.mean()),
            "spread_hu": float(values.std()),
            "slices": z1 - z0,
            "height_mm": (z1 - z0) * spacing[0],
            "wall_touch": float((edge <= TOUCHING_MM).mean()),
            "depth_mm": float(edge.max()),
            "z": float(cz), "y": float(cy), "x": float(cx),
        })
    # Give every column a proper number type, even when there are no rows.
    types = {name: float for name in COLUMNS}
    types.update({"id": int, "slices": int})
    return pd.DataFrame(rows, columns=COLUMNS).astype(types)
