"""Find candidate blobs inside the lungs.

Inside the lungs almost everything is dark air. The bright things are blood
vessels, airway walls, and nodules. We:
1. Keep only the bright voxels (brighter than -400 HU) inside the lungs.
2. "Open" each slice with a small disk, 5 mm wide. Picture rolling that
   disk around inside the bright areas: anything too thin for it to fit in
   gets rubbed away. Most blood vessels are thinner than that, so this cuts
   them off from the tumours they touch. Tumours are wider, so they stay.
   We do this one slice at a time, so a nodule that only shows up on two
   slices is not rubbed away just for being thin from top to bottom.
3. Group the bright voxels that touch each other into blobs.
4. Keep blobs that are between 5 mm and 80 mm across and show up on at
   least 2 slices. Smaller ones are mostly noise (doctors also don't usually
   worry about nodules under about 5 mm). We allow big blobs because lung
   tumours can grow well past 30 mm, and the next steps sort out which big
   blobs are just the heart edge or big vessels.
"""

import numpy as np
from scipy import ndimage as ndi

TISSUE_LEVEL = -400  # HU. Brighter than this counts as tissue.
OPEN_MM = 2.5        # radius of the rolling disk, in mm
MIN_SIZE_MM = 5.0
MAX_SIZE_MM = 80.0
MIN_SLICES = 2


def disk(radius_mm, spacing):
    """A flat round disk of the given radius, as True/False voxels, one slice thick.

    It always reaches at least one pixel out from the middle, so the
    opening step never quietly does nothing.
    """
    reach = [max(1, int(radius_mm // s)) for s in spacing[1:]]
    y, x = np.ogrid[-reach[0]:reach[0] + 1, -reach[1]:reach[1] + 1]
    radius = max(radius_mm, spacing[1], spacing[2])
    return ((y * spacing[1]) ** 2 + (x * spacing[2]) ** 2 <= radius ** 2)[None, :, :]


def find_candidates(hu, lungs, spacing, open_mm: float = OPEN_MM,
                    min_mm: float = MIN_SIZE_MM, max_mm: float = MAX_SIZE_MM,
                    min_slices: int = MIN_SLICES, tissue_level: float = TISSUE_LEVEL):
    """Return (blob_map, blob_ids).

    blob_map has the same shape as the scan. Each voxel holds the number of
    the blob it belongs to, or 0 if it is not part of any blob.
    blob_ids lists the blob numbers we kept.
    """
    bright = (hu > tissue_level) & lungs
    bright = ndi.binary_opening(bright, structure=disk(open_mm, spacing))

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
