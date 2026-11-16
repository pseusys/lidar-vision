"""`JRDB_Dataset`: JRDB's merged 2D laser as `utils/extract_jrdb.py` writes it, read the way DR-SPAAM reads it.

Three things are DR-SPAAM's and pinned here because the published numbers depend on them: the beam grid
(`linspace(-pi, pi, 1091)`), the split (its 10 test recordings, and 3 of its 17 training ones as val -- the owner's
2026-11-14 call), and the ground truth (a label counts only with more than five returns within 0.4 m).
"""

import json

import numpy as np
import pytest

from takheliped.datasets.jrdb_dataset import (
    JRDB_RANGE_LIMIT_M, JRDB_SPLITS, N_BEAMS, VISIBLE_MIN_RETURNS, VISIBLE_RADIUS_M, JRDB_Dataset, jrdb_laser_angles,
    returns_near, visible_people,
)

ANGLES = np.linspace(-np.pi, np.pi, 1091, dtype=np.float32)
EMPTY_M = 26.0          # how `scan_multi` writes a missing return


def _beam(bearing: float) -> int:
    return int(np.argmin(np.abs(ANGLES - bearing)))


def _scan_with_returns(*clusters):
    """A scan of missing returns, except `count` beams centred on each `(bearing, range, count)`."""
    ranges = np.full(N_BEAMS, EMPTY_M)
    for bearing, rng, count in clusters:
        start = _beam(bearing) - count // 2
        ranges[start:start + count] = rng
    return ranges


class TestTheGridAndTheSplitAreDrSpaams:
    def test_the_grid_is_a_full_circle_of_1091_beams(self):
        assert np.array_equal(jrdb_laser_angles(), ANGLES)

    def test_the_grid_is_float32_like_every_other_datasets(self):
        """A float64 grid makes stage 1's features float64 and the first convolution refuses them: the first JRDB
        stage 2 died on exactly this, 2026-11-14. DR-SPAAM builds its grid as float32 too."""
        assert jrdb_laser_angles().dtype == np.float32
        assert (JRDB_Dataset.N_BEAMS, JRDB_Dataset.LASER_MIN_ANGLE, JRDB_Dataset.LASER_MAX_ANGLE) == (1091, -np.pi, np.pi)
        assert JRDB_Dataset.LASER_INCREMENT == pytest.approx(2 * np.pi / 1090)

    def test_test_is_dr_spaams_ten_and_val_three_of_its_seventeen(self):
        assert len(JRDB_SPLITS["test"]) == 10 and len(JRDB_SPLITS["val"]) == 3 and len(JRDB_SPLITS["train"]) == 14
        assert set(JRDB_SPLITS["val"]) == {"memorial-court-2019-03-16_0", "forbes-cafe-2019-01-22_0",
                                           "svl-meeting-gates-2-2019-04-08_0"}
        assert "meyer-green-2019-03-16_0" in JRDB_SPLITS["test"] and "bytes-cafe-2019-02-07_0" in JRDB_SPLITS["train"]

    def test_no_recording_is_in_two_splits_and_all_27_are_placed(self):
        names = [n for split in JRDB_SPLITS.values() for n in split]
        assert len(names) == len(set(names)) == 27


class TestALabelCountsOnlyIfTheLaserSeesIt:
    def test_the_defaults_are_dr_spaams(self):
        assert (VISIBLE_RADIUS_M, VISIBLE_MIN_RETURNS) == (0.4, 5)

    def test_six_returns_keep_a_label_five_drop_it_and_empty_space_drops_it(self):
        seen, borderline, unseen = (5.0, 0.0), (5.0, np.pi / 2), (5.0, -np.pi / 2)
        ranges = _scan_with_returns((0.0, 4.85, 6), (np.pi / 2, 4.85, 5))
        kept = visible_people(ranges, ANGLES, np.array([seen, borderline, unseen]))
        assert kept.tolist() == [list(seen)]

    def test_the_threshold_is_an_argument(self):
        ranges = _scan_with_returns((0.0, 4.85, 6), (np.pi / 2, 4.85, 5))
        people = np.array([(5.0, 0.0), (5.0, np.pi / 2), (5.0, -np.pi / 2)])
        assert len(visible_people(ranges, ANGLES, people, min_returns=0)) == 2

    def test_no_people_is_no_people(self):
        assert visible_people(np.full(N_BEAMS, EMPTY_M), ANGLES, np.zeros((0, 2))).shape == (0, 2)

    def test_a_missing_return_is_not_a_return(self):
        """`scan_multi` writes a missing return as 26.0 m, past the driver's 25 m, so a label near 26 m sits on a ring of
        markers. Counted as returns they made 25 test labels past 25 m "seen" (2026-11-14), which the TAKHeLiPeD trainer's
        rated-range filter then dropped and `evaluate.py` would have kept."""
        far = np.array([(26.0, 0.0)])
        assert returns_near(np.full(N_BEAMS, EMPTY_M), ANGLES, far).tolist() == [0]
        assert len(visible_people(np.full(N_BEAMS, EMPTY_M), ANGLES, far)) == 0
        assert JRDB_RANGE_LIMIT_M == 25.0

    def test_the_count_behind_the_rule_is_returned_per_label(self):
        """How many returns each label has is what sorts a dropped label into "nothing there" and "glimpsed"."""
        ranges = _scan_with_returns((0.0, 4.85, 6), (np.pi / 2, 4.85, 5))
        people = np.array([(5.0, 0.0), (5.0, np.pi / 2), (5.0, -np.pi / 2)])
        assert returns_near(ranges, ANGLES, people).tolist() == [6, 5, 0]
        assert returns_near(ranges, ANGLES, np.zeros((0, 2))).shape == (0,)


def _write_recording(directory, name, scans, people_by_scan):
    """One recording in DROW's per-recording format, as the extractor writes it."""
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / f"{name}.bag.csv", "w") as f:
        for i, ranges in enumerate(scans):
            f.write(",".join([str(i), f"{i / 15:.4f}"] + [f"{r:.3f}" for r in ranges]) + "\n")
    with open(directory / f"{name}.bag.odom2", "w") as f:
        for i in range(len(scans)):
            f.write(f"{i},{i / 15:.4f},{0.1 * i:.4f},0.0000,{0.01 * i:.5f}\n")
    with open(directory / f"{name}.bag.wp", "w") as f:
        for i, people in sorted(people_by_scan.items()):
            f.write(f"{i},{json.dumps([list(p) for p in people])}\n")


class TestTheLoader:
    @pytest.fixture()
    def root(self, tmp_path):
        seen = _scan_with_returns((0.0, 4.85, 6))
        empty = np.full(N_BEAMS, EMPTY_M)
        _write_recording(tmp_path / "test", "a-2019-01-01_0", [seen, empty, seen],
                         {0: [(5.0, 0.0), (5.0, np.pi / 2)], 2: []})
        return tmp_path

    def test_it_reads_scans_times_and_odometry_one_row_per_scan(self, root):
        ds = JRDB_Dataset(root, split="test", verbose=False)
        assert ds.scans[0].shape == (3, N_BEAMS)
        assert np.allclose(ds.scan_time[0], [0.0, 1 / 15, 2 / 15], atol=1e-4)
        assert np.allclose(ds.odoms[0]["xya"][2], [0.2, 0.0, 0.02], atol=1e-4)

    def test_only_the_label_the_laser_sees_is_ground_truth(self, root):
        ds = JRDB_Dataset(root, split="test", verbose=False)
        assert [len(people) for people in ds.det_wp[0]] == [1, 0]
        assert np.allclose(ds.det_wp[0][0], [[5.0, 0.0]])

    def test_each_annotation_maps_to_its_scan(self, root):
        ds = JRDB_Dataset(root, split="test", verbose=False)
        assert ds.idet2iscan[0] == {0: 0, 1: 2}

    def test_it_has_no_other_class(self, root):
        ds = JRDB_Dataset(root, split="test", verbose=False)
        assert all(len(d) == 0 for d in ds.det_wc[0]) and all(len(d) == 0 for d in ds.det_wa[0])

    def test_the_labels_the_rule_drops_are_kept_apart(self, root):
        """Not ground truth, but DR-SPAAM's training ignores the beams beside them, and the visibility-rule analysis
        needs to know where they were."""
        ds = JRDB_Dataset(root, split="test", verbose=False)
        assert [len(people) for people in ds.det_hidden[0]] == [1, 0]
        assert np.allclose(ds.det_hidden[0][0], [[5.0, np.pi / 2]])

    def test_the_window_is_drow_s_strided_and_clamped_at_the_start(self, root):
        """`train.py` and `evaluate.py` ask every dataset for `time_frame` scans `dtime` apart, as `DROW_Dataset` gives them."""
        ds = JRDB_Dataset(root, split="test", verbose=False, time_frame_size=2)
        assert ds.time_frame == 2
        scans, odoms = ds.get_scan(0, 2, 2, dtime=2)
        assert np.array_equal(scans, ds.scans[0][[0, 2]]) and np.array_equal(odoms["xya"], ds.odoms[0]["xya"][[0, 2]])
        scans, _ = ds.get_scan(0, 0, 3)
        assert np.array_equal(scans, ds.scans[0][[0, 0, 0]])

    def test_a_split_that_was_never_extracted_names_the_extractor(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="extract_jrdb.py"):
            JRDB_Dataset(tmp_path, split="val", verbose=False)
