"""Sixth-Sense's `geometry-balanced` partition (owner, 2026-12-04: "try making this split geometry-balanced as well").

Measured on the files, Sixth-Sense is 7.8% enclosed overall -- a scan whose median return within 10 m is under official
train's 10th percentile, DROW's rule -- but its official test, the OptiTrack `lab` recording, is 0%, so no split that
keeps that test can be geometry-balanced; the owner let test change and asked for the tightest feasible sizes. What these
pin: sessions stay whole, every split's enclosed share sits within 2 pp of the overall share, the size tolerance is
the first that admits a partition, test falls back to the tracker's labels wherever it is not all OptiTrack-equipped
`lab` recordings, and the queue is one seed scored on the tracker crop.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from takheliped.datasets import sixth_sense_dataset as ss  # noqa: E402
from takheliped.datasets import sixth_sense_partitions as generated  # noqa: E402

SPLITS = ("train", "val", "test")


def test_test_reads_optitrack_only_where_every_test_recording_is_a_lab_one():
    assert ss.default_labels("test", ("lab_2025_01_29-16_39_36",)) == "optitrack"
    assert ss.default_labels("test", ("lab_2025_01_29-16_39_36", "corridor_2024_12_19-10_02_15")) == "sensor"
    assert ss.default_labels("val", ("lab_2025_01_28-17_31_50",)) == "sensor"


def test_the_size_tolerance_is_the_first_that_admits_a_partition():
    from drow_geometry_partition import Group
    from sixth_sense_partition import tightest
    # no group sums to val's 60 or test's 40, so exact sizes are impossible; at +-50% the official split fits the share
    groups = [Group("a", "room", 100, 5, {"train": 100}), Group("b", "room", 100, 5, {"train": 100}),
              Group("c", "room", 50, 3, {"val": 50}), Group("d", "room", 50, 3, {"test": 50})]
    allowed = {g.name: SPLITS for g in groups}
    tol, assignment = tightest(groups, allowed, {"train": 200, "val": 60, "test": 40}, share=16 / 300, steps=(0.0, 0.5, 1.0))
    assert tol == 0.5 and assignment == {"a": "train", "b": "train", "c": "val", "d": "test"}


def test_every_recording_is_in_exactly_one_split_and_no_session_crosses():
    table = generated.GEOMETRY_BALANCED
    names = [n for s in SPLITS for n in table[s]]
    assert sorted(names) == sorted(n for s in SPLITS for n in ss.SIXTH_SENSE_SPLITS[s]) and len(names) == len(set(names))
    home = {}
    for split in SPLITS:
        for name in table[split]:
            assert home.setdefault(ss.session(name), split) == split, name


def test_every_split_carries_the_overall_enclosed_share():
    rows = generated.SUMMARY["geometry-balanced"]
    overall = sum(rows[s]["enclosed"] for s in SPLITS) / sum(rows[s]["rows"] for s in SPLITS)
    for split in SPLITS:
        assert abs(rows[split]["enclosed"] / rows[split]["rows"] - overall) <= 0.02 + 1e-9, split


def test_the_partition_is_registered_on_every_sixth_sense_dataset():
    import train_takheliped as tak
    assert ss.SIXTH_SENSE_PARTITIONS["geometry-balanced"] == generated.GEOMETRY_BALANCED
    for name, spec in tak.DATASETS.items():
        if name.startswith("sixth-sense"):
            assert "geometry-balanced" in spec.partitions, name


def test_the_queue_is_one_seed_scored_on_the_tracker_crop():
    import queue_sixth_sense_geometry as q
    scores = [j for j in q.JOBS if j.cli[:2] == ("train_takheliped.py", "score")]
    assert len(scores) == 2 and {j.cli[j.cli.index("--dataset") + 1] for j in scores} == {"sixth-sense-tracker"}
    assert all(j.cli[j.cli.index("--frog-mode") + 1] == "geometry-balanced" for j in q.JOBS if "--frog-mode" in j.cli)
    assert sum(j.cli[0] == "calibrate_rescore.py" for j in q.JOBS) == 1
    assert {j.name for j in q.JOBS if j.cli[:2] == ("train_takheliped.py", "step3a")} == {q.MEMORY}


def test_an_unknown_split_table_is_refused():
    with pytest.raises(ValueError, match="no partition"):
        ss.SixthSense_Dataset(datapath="nowhere", split="test", partition="nonsense")
