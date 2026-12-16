"""Find lung nodules in a chest CT scan, one simple step at a time.

The steps are:
1. scan       - open a CT scan and get its numbers in Hounsfield units (HU)
2. lungs      - find where the lungs are
3. candidates - find bright blobs inside the lungs that might be nodules
4. features   - measure each blob (size, roundness, brightness...)
5. classify   - score each blob with a random forest trained on 63 scans
                (or split them with k-means, the original way)
6. evaluate   - compare what we found with the doctors' outline, if we have it

You can run each step on its own, or use find_nodules() to run them all.
"""

from .scan import Scan, load_scan
from .lungs import segment_lungs
from .candidates import find_candidates
from .features import measure_candidates
from .classify import pick_nodules
from .evaluate import check_against_truth
from .pipeline import find_nodules, Result

__all__ = [
    "Scan",
    "load_scan",
    "segment_lungs",
    "find_candidates",
    "measure_candidates",
    "pick_nodules",
    "check_against_truth",
    "find_nodules",
    "Result",
]
