"""Sixth-Sense's `balanced` partition: a val that is not a training session (decided 2026-12-04).

**The flaw it removes.** Official val, `break_area_2025_01_21-17_35_52`, is the session of a training recording made 18
minutes earlier in the same room (`break_area_2025_01_21-17_17_22`), so model selection and calibration were tuned on
a near-replay of training, while test (`lab_2025_01_29`) is a new session a day after its training one. Read in val's
own setup, test lay 27-45 pp under val and the memory gained on val while losing 13.9 pp on test.

**The rule**, DROW's place rule at Sixth-Sense's grain: the recordings of one session -- a room on a day -- never cross
a split; test stays official's, so the authors' figures stay comparable; val is a corridor session, a room train still
sees on a day it does not -- test's own relation to train -- the one closest to official val in frames.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from takheliped.datasets import sixth_sense_dataset as ss  # noqa: E402

BALANCED = ss.SIXTH_SENSE_PARTITIONS["balanced"]
OFFICIAL = ss.SIXTH_SENSE_SPLITS
SPLITS = ("train", "val", "test")


def test_a_session_is_a_room_on_a_day():
    assert ss.session("corridor_2024_12_13-10_35_11") == ss.session("corridor_2024_12_13-10_53_19") == "corridor_2024_12_13"
    assert ss.session("break_area_2025_01_21-17_17_22") == "break_area_2025_01_21"


def test_the_val_rule_takes_the_corridor_session_closest_to_official_val_whole():
    frames = {name: 1000 for name in (*OFFICIAL["train"], *OFFICIAL["val"], *OFFICIAL["test"])}
    frames[OFFICIAL["val"][0]] = 1900                                   # the target
    frames["corridor_2024_12_13-10_35_11"], frames["corridor_2024_12_13-10_53_19"] = 1200, 650     # 1,850: closest
    assert ss.leak_free_val(frames) == ("corridor_2024_12_13-10_35_11", "corridor_2024_12_13-10_53_19")


def test_no_session_crosses_a_split():
    home = {}
    for split in SPLITS:
        for name in BALANCED[split]:
            assert home.setdefault(ss.session(name), split) == split, name


def test_every_recording_is_in_exactly_one_split_and_test_is_official():
    names = [n for split in SPLITS for n in BALANCED[split]]
    assert sorted(names) == sorted(n for split in SPLITS for n in OFFICIAL[split]) and len(names) == len(set(names))
    assert BALANCED["test"] == OFFICIAL["test"]


def test_val_is_the_rule_s_corridor_session_on_the_counted_frames():
    assert ss.SIXTH_SENSE_FRAMES and set(ss.SIXTH_SENSE_FRAMES) == {n for split in SPLITS for n in OFFICIAL[split]}
    assert BALANCED["val"] == ss.BALANCED_VAL == ss.leak_free_val(ss.SIXTH_SENSE_FRAMES)
    assert all(name.startswith("corridor_") for name in BALANCED["val"])


def test_official_val_goes_back_to_train_beside_its_session():
    assert set(OFFICIAL["val"]) <= set(BALANCED["train"]) and "break_area_2025_01_21-17_17_22" in BALANCED["train"]


def test_an_unknown_partition_is_refused_before_any_file_is_read():
    with pytest.raises(ValueError, match="no partition"):
        ss.SixthSense_Dataset(datapath="nowhere", split="train", partition="nonsense")


def test_every_sixth_sense_dataset_reads_both_partitions_and_passes_the_mode(monkeypatch):
    import train_takheliped as tak
    seen = []
    monkeypatch.setattr(tak, "SixthSense_Dataset", lambda **kw: seen.append(kw) or kw)
    for name, spec in tak.DATASETS.items():
        if name.startswith("sixth-sense"):
            assert spec.partitions[:2] == ("official", "balanced"), name
            spec.loader("test", None, "balanced")
    assert seen and all(kw["partition"] == "balanced" for kw in seen)
