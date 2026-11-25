"""The inclusive memory (`step3a --inclusive`): every class's candidates enter the memory, as DROW's own authors treated
the classes at stage 2, and each is rescored as an object of its own class.

What must hold: person AP is still read on person candidates against person labels only, so a wheelchair candidate
can never be a person false positive; each candidate is a target only for a label of its own class; the memory reads
the class beside score and place; and nothing changes for a split of person candidates, which is every split before.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from takheliped.detectors.takheliped import ObjectMemory, SlotRules  # noqa: E402
from train_takheliped import (DROW, MAX_RANGE_M, DecodeSettings, SequenceCandidates, build_candidates, build_parser,  # noqa: E402
                              candidate_cache_path, decode_classes, evaluate, evaluation_segments, joint_decode, object_memory,
                              pack, with_class_features)

N_BEAMS = 450
ANGLES = np.linspace(-np.radians(112.25), np.radians(112.25), N_BEAMS)


def recording(n, p=4, g=2, rng=None, **extra):
    rng = rng or np.random.default_rng(0)
    return SequenceCandidates(
        xy=rng.uniform(-3, 3, (n, p, 2)).astype(np.float32), score=rng.random((n, p)).astype(np.float32), valid=np.ones((n, p), bool),
        target=np.zeros((n, p), bool), pose=np.zeros((n, 3), np.float32), time=np.arange(n) * 0.08, annotated=np.ones(n, bool),
        gt_xy=np.zeros((n, g, 2), np.float32), gt_valid=np.zeros((n, g), bool), gt_covered=np.zeros((n, g), bool),
        features=np.zeros((n, p, 0), np.float16), free_range=np.full((n, 8), MAX_RANGE_M, np.float16), **extra)


class TestTheCandidatesCarryTheirClass:
    def test_a_recording_built_before_classes_existed_is_all_persons_with_no_other_labels(self):
        seq = recording(5)
        assert seq.cls.shape == (5, 4) and not seq.cls.any()
        assert seq.other_cls.shape == (5, 1) and (seq.other_cls == -1).all()

    def test_pack_pads_other_labels_to_one_width(self):
        a = recording(3, other_xy=np.zeros((3, 2, 2), np.float32), other_cls=np.array([[1, 2]] * 3, np.int8))
        split = pack([a, recording(4)])
        assert split.data.other_xy.shape == (7, 2, 2) and (split.data.other_cls[3:] == -1).all()

    def test_with_class_features_is_a_one_hot_of_the_class(self):
        split = pack([recording(2, cls=np.array([[0, 1, 2, 0]] * 2, np.int8))])
        features = with_class_features(split, 3).data.features
        assert features.shape == (2, 4, 3)
        np.testing.assert_array_equal(features[0].astype(np.float32), np.eye(3)[[0, 1, 2, 0]])


def fake_dataset():
    odoms = np.zeros(2, dtype=[("eq", np.uint32), ("t", np.float64), ("xya", np.float32, 3)])
    return SimpleNamespace(scans=[np.full((2, 8), 4.0, np.float32)], odoms=[odoms], scan_time=[np.array([0.0, 0.08])],
                           det_id=[np.array([0])], idet2iscan=[{0: 0}],
                           det_wp=[[[(2.0, 0.0)]]], det_wc=[[[(3.0, 0.0)]]], det_wa=[[[]]])


class TestTargetsFollowTheClass:
    def test_a_candidate_is_a_target_only_for_a_label_of_its_own_class(self):
        ds = fake_dataset()
        # person at (0, 2), wheelchair at (0, 3); a person candidate on each, and a wheelchair candidate on the wheelchair
        rows = np.array([[0.9, 0.0, 2.0], [0.8, 0.0, 3.0], [0.7, 0.0, 3.05]])
        classes = np.array([0, 0, 1])

        def candidates_of(s):
            return [(rows, np.zeros((3, 0)), classes), (np.zeros((0, 3)), np.zeros((0, 0)), np.zeros(0, int))]

        seq = build_candidates(ds, candidates_of, top_p=4, radius=0.5, spec=DROW)[0]
        assert seq.cls[0, :3].tolist() == [0, 0, 1]
        assert seq.target[0, :3].tolist() == [True, False, True]
        assert seq.gt_covered[0, 0]                                         # the person is covered by the person candidate
        assert seq.other_cls[0].tolist()[:1] == [1] and seq.other_xy[0, 0].tolist() == pytest.approx([0.0, 3.0])

    def test_person_candidates_alone_build_as_before(self):
        ds = fake_dataset()

        def candidates_of(s):
            return [(np.array([[0.9, 0.0, 2.0]]), np.zeros((1, 0))), (np.zeros((0, 3)), np.zeros((0, 0)))]

        seq = build_candidates(ds, candidates_of, top_p=2, radius=0.5, spec=DROW)[0]
        assert seq.target[0].tolist() == [True, False] and not seq.cls.any()


class TestScoring:
    def model(self, feature_dim=0):
        torch.manual_seed(0)
        return ObjectMemory(SlotRules(capacity=8), dim=16, heads=2, feature_dim=feature_dim).eval()

    def test_person_ap_reads_person_candidates_only(self):
        rng = np.random.default_rng(1)
        n = 6
        xy = np.tile(np.array([[0.0, 2.0], [1.5, 2.0], [3.0, 3.0], [-3.0, 3.0]], np.float32), (n, 1, 1))
        seq = recording(n, rng=rng, cls=np.tile(np.array([0, 1, 2, 2], np.int8), (n, 1)),
                        other_xy=np.tile(np.array([[1.5, 2.0]], np.float32), (n, 1, 1)), other_cls=np.ones((n, 1), np.int8))
        seq.xy[:] = xy
        seq.score[:] = np.array([0.6, 0.95, 0.9, 0.9], np.float32)
        seq.gt_xy[:, 0], seq.gt_valid[:, 0] = (0.0, 2.0), True
        split = pack([seq])
        frames = {}
        result = evaluate(self.model(), split, torch.device("cpu"), 1, 1, evaluation_segments(split, 0, 0, 0), frames_out=frames, spec=DROW)
        assert all(len(scores) == 1 for scores, _, _ in frames["candidates"])
        assert result["candidates"]["precision"] == pytest.approx(1.0)
        assert result["memory"]["class_ap"]["wheelchair"] == pytest.approx(result["candidates"]["class_ap"]["wheelchair"])

    def test_a_split_of_person_candidates_reports_no_other_classes(self):
        split = pack([recording(5)])
        result = evaluate(self.model(), split, torch.device("cpu"), 1, 1, evaluation_segments(split, 0, 0, 0))
        assert "class_ap" not in result["memory"]


class TestDecodeClasses:
    def test_every_class_in_score_order_capped_at_top_p(self):
        scan = np.full(N_BEAMS, 8.0)
        probs = np.zeros((N_BEAMS, 3))
        probs[200:203, 0], probs[230:233, 1], probs[260:263, 2] = 0.9, 0.95, 0.5     # three beams each: one object each at 8 m
        votes = np.zeros((N_BEAMS, 2))
        rows, weights = decode_classes(scan, ANGLES, probs, votes, 2, 20.0, DecodeSettings())
        assert rows.shape == (2, 4) and rows[:, 0].tolist() == [1.0, 0.0] and weights.shape == (2, N_BEAMS)
        np.testing.assert_array_equal(rows, joint_decode(scan, ANGLES, probs, votes, DecodeSettings())[:2])


class TestTheFlagAndTheCheckpoint:
    def test_off_by_default(self):
        assert build_parser().parse_args(["step3a", "--stage2", "a.pth"]).inclusive is False

    def test_an_inclusive_memory_is_built_to_read_the_class(self):
        memory = ObjectMemory(SlotRules(capacity=8), dim=16, heads=2, feature_dim=3, exchange=False, learned_match=False)
        checkpoint = dict(model=memory.state_dict(), args={"dim": "16", "heads": "2", "slots": "8", "coast": "False", "exchange": "False",
                                                           "learned_match": "False", "candidate_features": "False",
                                                           "inclusive": "True", "memory_classes": "3"})
        assert object_memory(checkpoint, 0).feature_dim == 3

    def test_inclusive_candidates_have_their_own_cache(self, tmp_path):
        stage2 = tmp_path / "run" / "step2_calibration.best.pth"
        stage2.parent.mkdir()
        stage2.write_bytes(b"")
        plain = candidate_cache_path("train", 0, stage2, "official", DROW)
        assert candidate_cache_path("train", 0, stage2, "official", DROW, inclusive=True) != plain
