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
- z, y, x:     where its middle is (slice, row, column)
"""

import numpy as np
import pandas as pd
from skimage.measure import regionprops


def measure_candidates(hu, blob_map, spacing) -> pd.DataFrame:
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
        cz, cy, cx = (np.array(blob.centroid) / np.array(spacing))
        rows.append({
            "id": blob.label,
            "diameter_mm": (6 * volume_mm3 / np.pi) ** (1 / 3),
            "roundness": float(shortest / longest) if longest > 0 else 0.0,
            "fill": voxels / float((z1 - z0) * (y1 - y0) * (x1 - x0)),
            "mean_hu": float(values.mean()),
            "spread_hu": float(values.std()),
            "slices": z1 - z0,
            "z": float(cz), "y": float(cy), "x": float(cx),
        })
    columns = ["id", "diameter_mm", "roundness", "fill", "mean_hu", "spread_hu",
               "slices", "z", "y", "x"]
    # Give every column a proper number type, even when there are no rows.
    types = {name: float for name in columns}
    types.update({"id": int, "slices": int})
    return pd.DataFrame(rows, columns=columns).astype(types)
