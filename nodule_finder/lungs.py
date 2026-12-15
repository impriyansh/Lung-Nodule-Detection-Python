"""Find the lungs.

The idea is simple:
1. Everything darker than -320 HU is air.
2. Air that touches the edge of the picture is the air around the body,
   so we throw it away. What is left is air inside the body.
3. The two biggest pockets of air inside the body are the lungs.
4. The lungs have bright things inside them (blood vessels, and nodules),
   and nodules can also sit right against the lung wall. So on each slice we
   smooth the outline a little and fill in the holes, so those bright bits
   count as "inside the lungs" too.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk

AIR_LEVEL = -320  # HU. Darker than this counts as air.


def segment_lungs(hu: np.ndarray, spacing, smooth_mm: float = 10.0) -> np.ndarray:
    """Return a True/False array, the same shape as the scan, that is True inside the lungs."""
    air = hu < AIR_LEVEL

    # Give every separate pocket of air its own number.
    pockets, count = ndi.label(air)
    if count == 0:
        return np.zeros_like(air)

    # Pockets that touch the sides of the picture are outside the body.
    edges = np.concatenate([
        pockets[:, 0, :].ravel(), pockets[:, -1, :].ravel(),
        pockets[:, :, 0].ravel(), pockets[:, :, -1].ravel(),
    ])
    outside = set(np.unique(edges).tolist())

    # Keep the two biggest pockets that are inside the body.
    sizes = ndi.sum(air, pockets, index=np.arange(1, count + 1))
    biggest_first = np.argsort(sizes)[::-1] + 1
    inside = [p for p in biggest_first if p not in outside]
    if not inside:
        return np.zeros_like(air)
    keep = [inside[0]]
    # The second lung only counts if it is a decent size. If both lungs are
    # joined together they show up as one pocket, and that is fine too.
    if len(inside) > 1 and sizes[inside[1] - 1] > 0.1 * sizes[inside[0] - 1]:
        keep.append(inside[1])
    lungs = np.isin(pockets, keep)

    # Smooth each slice and fill holes, so vessels and nodules (even ones
    # stuck to the lung wall) end up inside the lung area.
    radius = max(1, int(round(smooth_mm / spacing[1])))
    ball = disk(radius)
    filled = np.zeros_like(lungs)
    for i in range(lungs.shape[0]):
        if lungs[i].any():
            padded = np.pad(lungs[i], radius)
            closed = ndi.binary_closing(padded, structure=ball)[radius:-radius, radius:-radius]
            filled[i] = ndi.binary_fill_holes(closed)
    return filled
