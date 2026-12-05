"""A stalled laser on Sixth-Sense (found 2026-12-05; owner: "Do you think we could try to 'sanitize' the dataset instead
(remove the faulty records)? Also let's try your proposal").

The test recording's front laser repeats one scan for its first 140 s while the robot drives. A stall is a raw laser
repeating the row before exactly, on over half its valid beams, for `STALL_S` or more -- a condition a robot can
measure on itself. Every partition has two variants keyed to it:

- `<partition>-sanitized` (the owner's): the stalled rows are dropped from the data, and a stall in mid-recording is
  refused, since dropping it would join the rows either side across a time gap;
- `<partition>-stall-unscored` (the agent's): the stalled rows stay as input and are left unscored, as DROW's
  unannotated scans are, so a memory still carries what it saw there into the live rows.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from takheliped.datasets.sixth_sense_dataset import (  # noqa: E402
    RATE_HZ, SIXTH_SENSE_PARTITIONS, SIXTH_SENSE_SPLITS, STALL_S, SixthSense_Dataset, partition_stall, recordings_of,
    stalled_rows,
)
from test_sixth_sense_dataset import recordings  # noqa: E402,F401

STALL_ROWS = int(round(STALL_S * RATE_HZ))
TEST = SIXTH_SENSE_SPLITS["test"][0]


def _live(rows, beams=8, seed=0):
    """A laser whose every row differs from the one before."""
    return np.random.default_rng(seed).uniform(1.0, 5.0, (rows, beams)).astype(np.float32)


def _stall(scans, first, repeats):
    """`scans` with rows `first + 1 .. first + repeats` repeating row `first` exactly."""
    scans = scans.copy()
    scans[first + 1:first + 1 + repeats] = scans[first]
    return scans


class TestAStalledLaser:
    def test_a_live_laser_has_no_stall(self):
        assert not stalled_rows(_live(60), 0.05, 10.0, STALL_ROWS).any()

    def test_repeats_as_long_as_the_limit_are_a_stall_with_the_row_they_repeat(self):
        stalled = stalled_rows(_stall(_live(60), 10, STALL_ROWS), 0.05, 10.0, STALL_ROWS)
        assert np.flatnonzero(stalled).tolist() == list(range(10, 10 + STALL_ROWS + 1))

    def test_one_repeat_short_of_the_limit_is_not(self):
        assert not stalled_rows(_stall(_live(60), 10, STALL_ROWS - 1), 0.05, 10.0, STALL_ROWS).any()

    def test_a_row_repeats_on_over_half_its_valid_beams(self):
        frozen = _stall(_live(60, beams=10), 5, STALL_ROWS)
        six = frozen.copy()
        six[6:6 + STALL_ROWS, :4] = _live(STALL_ROWS, beams=4, seed=1)            # 6 of 10 beams still repeat
        five = frozen.copy()
        five[6:6 + STALL_ROWS, :5] = _live(STALL_ROWS, beams=5, seed=1)           # 5 of 10: half is not over half
        assert stalled_rows(six, 0.05, 10.0, STALL_ROWS)[5:6 + STALL_ROWS].all()
        assert not stalled_rows(five, 0.05, 10.0, STALL_ROWS).any()

    def test_beams_without_a_return_are_not_counted(self):
        scans = _live(60, beams=10)
        scans[:, :4], scans[:, 4:7] = np.nan, 20.0                                # no return: NaN, or past the range
        assert not stalled_rows(scans, 0.05, 10.0, STALL_ROWS).any()              # the 3 valid beams are live
        assert not stalled_rows(np.zeros((60, 4), np.float32), 0.05, 10.0, STALL_ROWS).any()


class TestThePartitions:
    def test_every_partition_has_a_sanitized_and_an_unscored_variant(self):
        for base in SIXTH_SENSE_PARTITIONS:
            assert partition_stall(base) == (base, "keep")
            assert partition_stall(f"{base}-sanitized") == (base, "drop")
            assert partition_stall(f"{base}-stall-unscored") == (base, "unscore")
            for split in ("train", "val", "test"):
                assert recordings_of(f"{base}-sanitized", split) == recordings_of(base, split) == SIXTH_SENSE_PARTITIONS[base][split]

    def test_an_unknown_one_is_refused(self):
        for name in ("official-cleaned", "sanitized", "nowhere-sanitized"):
            with pytest.raises(ValueError, match="partition"):
                partition_stall(name)

    def test_every_sixth_sense_reader_takes_them_and_caches_them_apart(self):
        from train_takheliped import DATASETS, PARTITIONS, SIXTH_SENSE, partition_tag
        variants = {f"{p}-{s}" for p in SIXTH_SENSE_PARTITIONS for s in ("sanitized", "stall-unscored")}
        assert variants <= set(PARTITIONS)
        for spec in DATASETS.values():
            if spec.name.startswith("sixth-sense"):
                assert variants <= set(spec.partitions) and spec.partitions[0] == "official"
        assert len({partition_tag(SIXTH_SENSE, m) for m in SIXTH_SENSE.partitions}) == len(SIXTH_SENSE.partitions)
        assert partition_tag(SIXTH_SENSE, "official") == "sixth-sense"          # the released partition's caches keep their names


def _lasers(path, front, back):
    """Overwrite a synthetic recording's raw lasers, with the range limits the real files carry as attributes."""
    with h5py.File(path, "a") as f:
        for key in ("scan_raw", "scan_raw_back"):
            if key in f:
                del f[key]
        f["scan_raw"], f["scan_raw_back"] = front, back
        f.attrs["scan_raw_range_min"], f.attrs["scan_raw_range_max"] = 0.05, 10.0
        f.attrs["scan_raw_back_range_min"], f.attrs["scan_raw_back_range_max"] = 0.01, 15.0


@pytest.fixture
def stalled(recordings):  # noqa: F811
    """Every recording with live lasers on its raw rows, but the test recording (30 rows, no offset), whose front laser
    is stalled on rows 0-24, as the real one's first 140 s."""
    for split, names in SIXTH_SENSE_SPLITS.items():
        for k, name in enumerate(names):
            raw = 33 if split == "train" else 30                                  # the fixture's training recordings drop 3
            _lasers(recordings / name.split("_20")[0] / f"{name}.h5", _live(raw, seed=10 + k), _live(raw, seed=40 + k))
    _lasers(recordings / "lab" / f"{TEST}.h5", _stall(_live(30), 0, 24), _live(30, seed=2))
    return recordings


class TestSanitized:
    def test_the_stalled_rows_are_gone_and_everything_else_stays_aligned(self, stalled):
        full = SixthSense_Dataset(stalled, split="test", view="window", verbose=False)
        clean = SixthSense_Dataset(stalled, split="test", view="window", partition="official-sanitized", verbose=False)
        assert clean.rows[0].tolist() == list(range(25, 30)) and clean.stalled == [25]
        np.testing.assert_array_equal(clean.scans[0], full.scans[0][25:])
        np.testing.assert_array_equal(clean.odoms[0]["xya"], full.odoms[0]["xya"][25:])
        np.testing.assert_array_equal(clean.windows[0], full.windows[0][25:])
        np.testing.assert_array_equal(clean.camera_masks[0], full.camera_masks[0][25:])
        np.testing.assert_allclose(clean.scan_time[0], np.arange(25, 30) / RATE_HZ, atol=1e-6)
        assert list(clean.det_id[0]) == list(range(5)) and clean.idet2iscan[0] == {d: d for d in range(5)}
        for d in range(5):
            np.testing.assert_array_equal(clean.det_wp[0][d], full.det_wp[0][25 + d])

    def test_a_stall_in_mid_recording_is_refused(self, recordings):  # noqa: F811
        _lasers(recordings / "lab" / f"{TEST}.h5", _stall(_live(30), 4, 22), _live(30, seed=2))
        with pytest.raises(ValueError, match="time gap"):
            SixthSense_Dataset(recordings, split="test", partition="official-sanitized", verbose=False)

    def test_a_stall_on_the_rear_laser_counts_too(self, recordings):  # noqa: F811
        _lasers(recordings / "lab" / f"{TEST}.h5", _live(30), _stall(_live(30, seed=2), 8, 21))   # rows 8-29, to the end
        clean = SixthSense_Dataset(recordings, split="test", partition="official-sanitized", verbose=False)
        assert clean.rows[0].tolist() == list(range(8)) and clean.stalled == [22]

    def test_a_recording_without_a_stall_is_unchanged(self, stalled):
        for split in ("train", "val"):
            full = SixthSense_Dataset(stalled, split=split, verbose=False)
            clean = SixthSense_Dataset(stalled, split=split, partition="official-sanitized", verbose=False)
            assert clean.stalled == [0] * len(full.scans)
            for a, b in zip(full.scans, clean.scans):
                np.testing.assert_array_equal(a, b)
            assert [list(d) for d in full.det_id] == [list(d) for d in clean.det_id]


class TestStallUnscored:
    def test_the_stalled_rows_are_read_and_not_scored(self, stalled):
        full = SixthSense_Dataset(stalled, split="test", partition="official", verbose=False)
        kept = SixthSense_Dataset(stalled, split="test", partition="official-stall-unscored", verbose=False)
        np.testing.assert_array_equal(kept.scans[0], full.scans[0])
        assert kept.rows[0].tolist() == list(range(30)) and kept.stalled == [25]
        assert list(kept.det_id[0]) == list(range(25, 30))
        assert kept.idet2iscan[0] == {d: 25 + d for d in range(5)}
        for d in range(5):
            np.testing.assert_array_equal(kept.det_wp[0][d], full.det_wp[0][25 + d])
        assert kept.scored_rows(0).tolist() == list(range(25, 30))

    def test_the_trainer_runs_them_and_scores_the_rest(self, stalled):
        from train_takheliped import SIXTH_SENSE, frames_from_dataset
        kept = SixthSense_Dataset(stalled, split="test", partition="official-stall-unscored", verbose=False)
        frames = frames_from_dataset(kept, SIXTH_SENSE)
        assert len(frames.scans) == 30 and frames.annotated.tolist() == list(range(25, 30))

    def test_a_stall_in_mid_recording_is_kept_unscored(self, recordings):  # noqa: F811
        _lasers(recordings / "lab" / f"{TEST}.h5", _stall(_live(30), 4, 22), _live(30, seed=2))
        kept = SixthSense_Dataset(recordings, split="test", partition="official-stall-unscored", verbose=False)
        assert list(kept.det_id[0]) == [0, 1, 2, 3, 27, 28, 29]

    def test_the_stall_is_found_on_the_raw_rows_through_the_label_offset(self, stalled):
        # Training recordings start 3 raw rows before their labels (the fixture's `dropped`): raw rows 3-27 are label rows 0-24.
        name = SIXTH_SENSE_SPLITS["train"][0]
        _lasers(stalled / name.split("_20")[0] / f"{name}.h5", _stall(_live(33), 3, 24), _live(33, seed=2))
        kept = SixthSense_Dataset(stalled, split="train", partition="official-stall-unscored", verbose=False)
        assert kept.offsets[0] == 3 and list(kept.det_id[0]) == list(range(25, 30))


class TestTheReaders:
    def test_every_row_s_scored_file_row_for_the_authors_model(self, stalled):
        for partition, rows in (("official", range(30)), ("official-sanitized", range(25, 30)), ("official-stall-unscored", range(25, 30))):
            ds = SixthSense_Dataset(stalled, split="test", partition=partition, verbose=False)
            assert ds.scored_rows(0).tolist() == list(rows)

    def test_the_ranking_places_each_label_on_its_own_row(self):
        from sixth_sense_ranking import placed_labels
        ds = SimpleNamespace(det_wp=[[np.array([[2.0, 0.0]]), np.array([[3.0, 0.0]])]], idet2iscan=[{0: 5, 1: 7}])
        placed = placed_labels(ds, np.array([100]))
        assert sorted(placed) == [105, 107] and placed[107][0, 1] == pytest.approx(3.0)
