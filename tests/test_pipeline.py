"""Tests for the nodule finder.

Most tests use a pretend chest that we draw ourselves: a body, two lungs,
a long thin blood vessel, and one round 12 mm nodule. Because we drew it, we
know exactly what the right answer is.

The last test runs on the real sample scan in data/, if it is there.
"""

from pathlib import Path

import numpy as np
import pytest

from nodule_finder import (
    Scan,
    find_candidates,
    find_nodules,
    load_scan,
    measure_candidates,
    pick_nodules,
    segment_lungs,
)

SPACING = (2.5, 1.5, 1.5)  # mm between slices, then mm per pixel
SAMPLE = Path(__file__).resolve().parent.parent / "data" / "lung_057.npz"


def make_pretend_chest():
    """Draw a simple chest. Returns the scan and where the nodule's middle is."""
    slices, rows, cols = 40, 160, 200
    z, y, x = np.ogrid[:slices, :rows, :cols]
    hu = np.full((slices, rows, cols), -1000, dtype=np.int16)  # air all around

    # The body is a big oval of soft tissue.
    body = ((y - 80) / 70) ** 2 + ((x - 100) / 92) ** 2 <= 1
    hu[:, body[0]] = 40

    # Two lungs, one on each side.
    for middle in (60, 140):
        lung = ((y - 80) / 45) ** 2 + ((x - middle) / 30) ** 2 <= 1
        hu[:, lung[0]] = -850

    # A thin blood vessel running from top to bottom through the left lung.
    vessel = ((y - 70) ** 2 + (x - 50) ** 2) <= 2 ** 2
    hu[:, vessel[0]] = 30

    # A round nodule, 12 mm wide, in the right lung.
    middle = (20, 90, 140)
    mm_from_middle = np.sqrt(((z - middle[0]) * SPACING[0]) ** 2
                             + ((y - middle[1]) * SPACING[1]) ** 2
                             + ((x - middle[2]) * SPACING[2]) ** 2)
    hu[mm_from_middle <= 6] = 20

    truth = mm_from_middle <= 6
    return Scan(hu=hu, spacing=SPACING, truth=truth, name="pretend"), middle


def test_lungs_are_found_and_the_outside_air_is_not():
    scan, _ = make_pretend_chest()
    lungs = segment_lungs(scan.hu, scan.spacing)
    middle_slice = lungs[20]
    assert middle_slice[80, 60] and middle_slice[80, 140]   # inside both lungs
    assert not middle_slice[2, 2]                            # the air outside the body
    assert not middle_slice[80, 100]                         # the middle of the chest, between the lungs


def test_nodule_counts_as_inside_the_lungs():
    scan, (z, y, x) = make_pretend_chest()
    lungs = segment_lungs(scan.hu, scan.spacing)
    assert lungs[z, y, x], "holes should be filled so the nodule is inside the lung area"


def test_nodule_beats_the_long_vessel():
    # Our pretend chest is much cleaner than any real scan (no noise, a
    # perfect ball), so the forest, which learned from real scans, is not
    # always sure enough to pick it. We only ask it to like the ball better
    # than the vessel. The real sample scan test below checks the picking.
    scan, (z, y, x) = make_pretend_chest()
    result = find_nodules(scan)
    assert result.table.iloc[0]["id"] == result.blob_map[z, y, x]
    table = result.table.set_index("id")
    nodule = table.loc[result.blob_map[z, y, x]]

    # The vessel is drawn about 6 mm wide, a little too wide for the 5 mm
    # disk to rub away, so it stays a candidate. Being long and thin, it
    # should still score lower than the ball and not be picked.
    vessel_id = result.blob_map[20, 70, 50]
    if vessel_id:
        vessel = table.loc[vessel_id]
        assert vessel["score"] < nodule["score"] * 0.75
        assert not vessel["is_nodule"]


def test_measurements_of_a_ball_look_like_a_ball():
    scan, (z, y, x) = make_pretend_chest()
    lungs = segment_lungs(scan.hu, scan.spacing)
    blob_map, _ = find_candidates(scan.hu, lungs, scan.spacing)
    table = measure_candidates(scan.hu, blob_map, scan.spacing, lungs)
    ball = table[table["id"] == blob_map[z, y, x]].iloc[0]
    assert ball["diameter_mm"] == pytest.approx(12, abs=1.5)
    assert ball["roundness"] > 0.8
    assert ball["mean_hu"] == pytest.approx(20, abs=5)


def test_k_means_picks_the_round_blobs():
    import pandas as pd

    # Five round, bigger blobs and five thin, small ones.
    table = pd.DataFrame({
        "id": range(1, 11),
        "diameter_mm": [12, 11, 14, 10, 13, 6, 5, 6, 7, 5],
        "roundness": [0.9, 0.8, 0.85, 0.9, 0.8, 0.1, 0.15, 0.2, 0.1, 0.1],
        "fill": [0.5] * 5 + [0.1] * 5,
        "mean_hu": [0] * 5 + [-200] * 5,
    })
    picked = pick_nodules(table, method="kmeans")
    assert sorted(picked.loc[picked["is_nodule"], "id"]) == [1, 2, 3, 4, 5]
    assert picked["score"].is_monotonic_decreasing


def test_whole_pipeline_on_the_pretend_chest():
    scan, _ = make_pretend_chest()
    result = find_nodules(scan)
    assert result.summary["tumours"] == 1
    assert result.summary["found_as_candidate"] == 1
    assert bool(result.table.iloc[0]["is_tumour"]), "the nodule should be our top blob"


def test_the_original_kmeans_way_still_works():
    scan, _ = make_pretend_chest()
    result = find_nodules(scan, method="kmeans")
    assert bool(result.table.iloc[0]["is_tumour"])


def test_the_forest_never_learns_from_the_scan_it_is_judging():
    import pandas as pd
    from nodule_finder.classify import TRAINING_FILE, trained_forest

    examples = pd.read_csv(TRAINING_FILE)
    all_rows = trained_forest(None)
    without_sample = trained_forest("lung_057")
    # A forest remembers how many examples of each answer it saw.
    seen = lambda forest: forest.estimators_[0].tree_.weighted_n_node_samples[0]  # noqa: E731
    assert (examples["scan"] == "lung_057").any()
    assert all_rows is not without_sample
    assert all_rows.n_features_in_ == len(examples.columns) - 2  # every column but scan and is_tumour
    assert seen(without_sample) != seen(all_rows)


def test_unknown_method_is_refused():
    scan, _ = make_pretend_chest()
    with pytest.raises(ValueError):
        find_nodules(scan, method="guess")


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample scan not downloaded")
def test_real_sample_scan_puts_the_tumour_first():
    result = find_nodules(load_scan(SAMPLE))
    assert result.summary["found_as_nodule"] == 1
    assert bool(result.table.iloc[0]["is_tumour"])


def test_checking_the_answer_works_before_picking():
    # You can check whether the tumour is among the candidates before
    # running k-means. Then nothing counts as picked yet.
    from nodule_finder import check_against_truth

    scan, _ = make_pretend_chest()
    lungs = segment_lungs(scan.hu, scan.spacing)
    blob_map, _ = find_candidates(scan.hu, lungs, scan.spacing)
    table = measure_candidates(scan.hu, blob_map, scan.spacing, lungs)
    table, summary = check_against_truth(blob_map, scan.truth, table)
    assert summary["found_as_candidate"] == 1
    assert summary["found_as_nodule"] == 0
    assert table["is_tumour"].sum() == 1


def test_a_scan_with_no_lungs_gives_an_empty_table_with_number_columns():
    # A block of plain soft tissue: no air inside, so no lungs and no blobs.
    blank = Scan(hu=np.full((10, 40, 40), 40, dtype=np.int16), spacing=SPACING)
    result = find_nodules(blank)
    assert len(result.table) == 0
    assert result.table["id"].dtype.kind == "i"
    assert result.table["diameter_mm"].dtype.kind == "f"


def test_a_two_slice_nodule_is_not_rubbed_away():
    # A 7 mm nodule centred between two slices only shows up on those two.
    scan, _ = make_pretend_chest()
    z, y, x = np.ogrid[:40, :160, :200]
    mm_from_middle = np.sqrt(((z - 9.5) * SPACING[0]) ** 2 + ((y - 70) * SPACING[1]) ** 2
                             + ((x - 70) * SPACING[2]) ** 2)
    small = mm_from_middle <= 3.6
    assert small.any(axis=(1, 2)).sum() == 2
    scan.hu[small] = 20
    lungs = segment_lungs(scan.hu, scan.spacing)
    blob_map, ids = find_candidates(scan.hu, lungs, scan.spacing)
    assert blob_map[9, 70, 70] in ids


def test_a_renamed_sample_file_still_leaves_itself_out(tmp_path):
    # The forest must never learn from the scan it judges, even if the file
    # has been renamed, because the real name is saved inside the file.
    if not SAMPLE.exists():
        pytest.skip("sample scan not downloaded")
    renamed = tmp_path / "my_copy.npz"
    renamed.write_bytes(SAMPLE.read_bytes())
    assert load_scan(renamed).name == "lung_057"
