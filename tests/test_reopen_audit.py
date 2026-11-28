"""`utils/reopen_audit.py`: the no-training readings that decide whether a rejected idea's reopen condition holds.

Each reads one dataset's test candidates as stage 3 receives them -- every candidate down to the floor, the labels and
the poses -- and answers one entry of `memory/rejected-ideas.md`: how many people the pool reaches at all (the parallel
decoders), how many sit just past the match radius (position refinement), how many stand close to another person (the
range-split decoder), and how much of the test the robot spends standing still (world-location persistence).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from reopen_audit import close_pair_share, displaced_share, floor_coverage, stationary_share  # noqa: E402
from train_takheliped import SequenceCandidates, Split  # noqa: E402


def _split(cand_xy, gt_xy, pose=None, time=None, valid=None, annotated=None):
    """One recording: candidates `[F, P, 2]`, labels `[F, G, 2]` (NaN rows absent), poses `[F, 3]`, times `[F]`."""
    cand_xy, gt_xy = np.asarray(cand_xy, np.float32), np.asarray(gt_xy, np.float32)
    f, p, g = cand_xy.shape[0], cand_xy.shape[1], gt_xy.shape[1]
    gt_valid = ~np.isnan(gt_xy[..., 0])
    data = SequenceCandidates(
        xy=cand_xy, score=np.full((f, p), 0.5, np.float32), valid=np.ones((f, p), bool) if valid is None else np.asarray(valid),
        target=np.zeros((f, p), bool), pose=np.zeros((f, 3), np.float32) if pose is None else np.asarray(pose, np.float32),
        time=np.arange(f, dtype=np.float64) * 0.1 if time is None else np.asarray(time, np.float64),
        annotated=np.ones(f, bool) if annotated is None else np.asarray(annotated), gt_xy=np.nan_to_num(gt_xy),
        gt_valid=gt_valid, gt_covered=np.zeros((f, g), bool), features=np.zeros((f, p, 0), np.float32),
        free_range=np.ones((f, 3), np.float32))
    return Split(data, np.array([0]), np.array([f]), np.full(f, 0.1))


class TestFloorCoverage:
    def test_a_person_counts_once_any_valid_candidate_is_within_the_radius(self):
        split = _split([[(0.0, 2.3), (5.0, 5.0)], [(0.0, 2.7), (5.0, 5.0)]], [[(0.0, 2.0)], [(0.0, 2.0)]])
        assert floor_coverage(split, 0.5) == pytest.approx(0.5)

    def test_an_invalid_candidate_and_an_unannotated_frame_do_not_count(self):
        split = _split([[(0.0, 2.1)], [(0.0, 2.1)]], [[(0.0, 2.0)], [(0.0, 2.0)]], valid=[[False], [True]], annotated=[True, False])
        assert floor_coverage(split, 0.5) == 0.0


class TestDisplaced:
    def test_none_inside_the_radius_and_one_just_past_it(self):
        split = _split([[(0.0, 2.6)], [(0.0, 2.2)], [(0.0, 3.5)]], [[(0.0, 2.0)], [(0.0, 2.0)], [(0.0, 2.0)]])
        assert displaced_share(split, 0.5, 0.8) == pytest.approx(1 / 3)


class TestClosePairs:
    def test_both_people_of_a_close_pair_count_and_a_lone_one_does_not(self):
        nan = (np.nan, np.nan)
        split = _split([[(9.0, 9.0)], [(9.0, 9.0)]], [[(0.0, 2.0), (0.4, 2.0)], [(0.0, 2.0), nan]])
        assert close_pair_share(split, 0.6) == pytest.approx(2 / 3)


class TestStationary:
    def test_a_robot_still_for_half_the_recording_is_still_half_the_time(self):
        t = np.arange(200) * 0.1
        x = np.where(t < 10.0, 0.0, (t - 10.0) * 1.0)
        pose = np.stack([x, np.zeros_like(t), np.zeros_like(t)], axis=1)
        split = _split(np.full((200, 1, 2), 9.0), np.full((200, 1, 2), np.nan), pose=pose, time=t)
        assert stationary_share(split, window_s=1.0) == pytest.approx(0.5, abs=0.06)

    def test_turning_on_the_spot_is_not_standing_still(self):
        t = np.arange(100) * 0.1
        pose = np.stack([np.zeros_like(t), np.zeros_like(t), np.radians(30.0) * t], axis=1)
        split = _split(np.full((100, 1, 2), 9.0), np.full((100, 1, 2), np.nan), pose=pose, time=t)
        assert stationary_share(split, window_s=1.0) < 0.05
