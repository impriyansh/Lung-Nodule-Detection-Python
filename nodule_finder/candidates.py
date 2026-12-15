"""Find candidate blobs inside the lungs.

Inside the lungs almost everything is dark air. The bright things are blood
vessels, airway walls, and nodules. We:
1. Keep only the bright voxels (brighter than -400 HU) inside the lungs.
2. Gently "open" the picture. This rubs away thin lines, which cuts thin
   blood vessels off from round blobs that touch them.
3. Group the bright voxels that touch each other into blobs.
4. Keep blobs that are between 5 mm and 35 mm across and show up on at
   least 2 slices. Smaller ones are mostly noise or slices through a vessel
   (doctors also don't usually worry about nodules under about 5 mm).
   Bigger ones are usually the heart edge or big vessels joined together.
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk

TISSUE_LEVEL = -400  # HU. Brighter than this counts as tissue.
MIN_SIZE_MM = 5.0
MIN_SLICES = 2
MAX_SIZE_MM = 35.0


def find_candidates(hu, lungs, spacing, open_mm: float = 1.5,
                    min_mm: float = MIN_SIZE_MM, max_mm: float = MAX_SIZE_MM,
                    min_slices: int = MIN_SLICES):
    """Return (blob_map, blob_ids).

    blob_map has the same shape as the scan. Each voxel holds the number of
    the blob it belongs to, or 0 if it is not part of any blob.
    blob_ids lists the blob numbers we kept.
    """
    bright = (hu > TISSUE_LEVEL) & lungs

    # Open each slice with a small disk to cut off thin vessels.
    radius = max(1, int(round(open_mm / spacing[1])))
    bright = ndi.binary_opening(bright, structure=disk(radius)[None, :, :])

    blobs, count = ndi.label(bright)
    if count == 0:
        return blobs, []

    voxels = ndi.sum(bright, blobs, index=np.arange(1, count + 1))
    volume_mm3 = voxels * float(np.prod(spacing))
    diameter_mm = (6 * volume_mm3 / np.pi) ** (1 / 3)  # width of a ball with the same volume

    # Count how many slices each blob shows up on.
    slices = np.array([sl[0].stop - sl[0].start for sl in ndi.find_objects(blobs)])

    good = (diameter_mm >= min_mm) & (diameter_mm <= max_mm) & (slices >= min_slices)
    keep = np.flatnonzero(good) + 1
    # Wipe out blobs we don't keep, so the map only shows candidates.
    blobs[~np.isin(blobs, keep)] = 0
    return blobs, keep.tolist()
