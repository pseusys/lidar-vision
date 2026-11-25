"""`split_for_memory`: a split loaded the way a stage-3 checkpoint was trained -- its dataset, its partition, every
class's candidates if it is inclusive, and no decoder features unless it read them.

Before it, `calibrate_rescore.py` loaded FROG `official` whatever the memory was, the same silent default that once
ranked three stage-2 runs on the wrong dataset's val (`memory/gotchas.md`); a DROW or JRDB memory would have been
calibrated on FROG frames without a word.
"""
import inspect
import sys
from pathlib import Path

import numpy as np

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import calibrate_rescore  # noqa: E402
import train_takheliped  # noqa: E402
from train_takheliped import MAX_RANGE_M, SequenceCandidates, pack, split_for_memory  # noqa: E402


def split_of(n=3, p=4, c=6):
    return pack([SequenceCandidates(
        xy=np.zeros((n, p, 2), np.float32), score=np.zeros((n, p), np.float32), valid=np.ones((n, p), bool),
        target=np.zeros((n, p), bool), pose=np.zeros((n, 3), np.float32), time=np.arange(n) * 0.08, annotated=np.ones(n, bool),
        gt_xy=np.zeros((n, 1, 2), np.float32), gt_valid=np.zeros((n, 1), bool), gt_covered=np.zeros((n, 1), bool),
        features=np.ones((n, p, c), np.float16), free_range=np.full((n, 8), MAX_RANGE_M, np.float16),
        cls=np.array([[0, 1, 2, 0]] * n, np.int8))])


def capture(monkeypatch):
    calls = []

    def fake(name, limit, stage2, device, mode, spec, inclusive=False):
        calls.append((name, mode, spec.name, inclusive))
        return split_of()

    monkeypatch.setattr(train_takheliped, "load_split", fake)
    return calls


def test_a_drow_memory_reads_drow_in_its_own_partition_without_features(monkeypatch):
    calls = capture(monkeypatch)
    checkpoint = dict(dataset="drow", frog_mode="official-densified", beam_stride=1, args={"candidate_features": "False"})
    split, spec = split_for_memory("val", 0, Path("s2.pth"), "cpu", checkpoint)
    assert calls == [("val", "official-densified", "drow", False)]
    assert spec.name == "drow" and split.data.features.shape[-1] == 0


def test_an_inclusive_memory_reads_every_class_with_its_class_as_the_feature(monkeypatch):
    calls = capture(monkeypatch)
    checkpoint = dict(dataset="drow", frog_mode="official", beam_stride=1,
                      args={"candidate_features": "False", "inclusive": "True", "memory_classes": "3"})
    split, _ = split_for_memory("val", 0, Path("s2.pth"), "cpu", checkpoint)
    assert calls[0][3] is True and split.data.features.shape[-1] == 3


def test_a_memory_trained_with_features_keeps_them(monkeypatch):
    capture(monkeypatch)
    split, spec = split_for_memory("val", 0, Path("s2.pth"), "cpu", dict(args={}))
    assert spec.name == "frog" and split.data.features.shape[-1] == 6


def test_the_calibration_loads_its_split_the_memorys_way():
    assert "split_for_memory(" in inspect.getsource(calibrate_rescore)
