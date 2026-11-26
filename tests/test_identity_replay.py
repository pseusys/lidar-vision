"""Identity over time: does the memory keep one person in one slot? (`utils/identity_replay.py`)

Detection AP never asks it -- a found person counts whatever slot holds them -- and following needs nothing else. The
replay gives every reported person the identity of the slot behind it: the slot's index and how many times it has
been (re)filled, so a slot that is retired and reused is a new identity. Identities are then scored the standard way
(`motmetrics`: IDF1, ID switches) and by LoPF's time on target. What these tests pin: the identity bookkeeping, the
replay handing identities back beside the frames it scores, the metrics on sequences whose answers are known, the
operating point, and SORT's track ids for the classical reference.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
sys.path.insert(0, str(UTILS))
sys.path.insert(0, str(UTILS.parent / "library"))

from takheliped.detectors.takheliped import ObjectMemory, SlotRules  # noqa: E402
from takheliped.utils.tracking import SortTracker  # noqa: E402
from train_takheliped import MAX_RANGE_M, SequenceCandidates, evaluate, evaluation_segments, frame_identities, pack  # noqa: E402
from identity_replay import identity_metrics, peak_f1_threshold, switch_kinds  # noqa: E402


class TestTheBookkeeping:
    def test_a_candidate_takes_the_identity_of_the_slot_that_matched_it(self):
        ids = frame_identities("r0", generation=np.array([3, 1]), match_index=np.array([1, -1]), matched=np.array([True, False]),
                               source=np.array([-1, -1]), person=np.array([True, True]), report=np.array([False, False]), frame=7)
        assert ids[1] == "r0:0:3"                     # slot 0 matched candidate 1
        assert ids[0].startswith("r0:free:7:")        # candidate 0 has no slot: an identity of its own, this frame only

    def test_a_slot_filled_from_a_candidate_backs_it(self):
        ids = frame_identities("r0", generation=np.array([1, 5]), match_index=np.array([-1, -1]), matched=np.array([False, False]),
                               source=np.array([-1, 0]), person=np.array([True]), report=np.array([False, False]), frame=0)
        assert ids == ["r0:1:5"]

    def test_a_coasting_report_carries_its_slot_s_identity_after_the_candidates(self):
        ids = frame_identities("r0", generation=np.array([2, 4]), match_index=np.array([0, -1]), matched=np.array([True, False]),
                               source=np.array([-1, -1]), person=np.array([True]), report=np.array([False, True]), frame=0)
        assert ids == ["r0:0:2", "r0:1:4"]


def _recording(n, positions, scores):
    """`n` frames of candidates fixed at `positions`, people at the same places."""
    p = len(positions)
    xy = np.tile(np.asarray(positions, np.float32), (n, 1, 1))
    return SequenceCandidates(
        xy=xy, score=np.tile(np.asarray(scores, np.float32), (n, 1)), valid=np.ones((n, p), bool), target=np.ones((n, p), bool),
        pose=np.zeros((n, 3), np.float32), time=np.arange(n) * 0.08, annotated=np.ones(n, bool), gt_xy=xy.copy(),
        gt_valid=np.ones((n, p), bool), gt_covered=np.ones((n, p), bool), features=np.zeros((n, p, 0), np.float16),
        free_range=np.full((n, 8), MAX_RANGE_M, np.float16))


class TestTheReplayHandsIdentitiesBack:
    def model(self):
        torch.manual_seed(0)
        return ObjectMemory(SlotRules(capacity=8), dim=16, heads=2, feature_dim=0).eval()

    def test_one_identity_per_reported_person_in_the_frame_s_order(self):
        split = pack([_recording(12, [[0.0, 2.0], [3.0, 3.0]], [0.95, 0.9])])
        frames, identities = {}, []
        evaluate(self.model(), split, torch.device("cpu"), 1, 1, evaluation_segments(split, 0, 0, 0), frames_out=frames,
                 identities_out=identities)
        assert len(identities) == len(frames["memory"])
        assert all(len(ids) == len(scores) for ids, (scores, _, _) in zip(identities, frames["memory"]))

    def test_a_person_standing_still_keeps_one_identity(self):
        split = pack([_recording(20, [[0.0, 2.0]], [0.95])])
        frames, identities = {}, []
        evaluate(self.model(), split, torch.device("cpu"), 1, 1, evaluation_segments(split, 0, 0, 0), frames_out=frames,
                 identities_out=identities)
        candidate_ids = {ids[0] for ids in identities[1:]}
        assert len(candidate_ids) == 1 and not next(iter(candidate_ids)).split(":")[1] == "free"

    def test_without_the_list_nothing_changes(self):
        split = pack([_recording(8, [[0.0, 2.0]], [0.95])])
        a, b = {}, {}
        evaluate(self.model(), split, torch.device("cpu"), 1, 1, evaluation_segments(split, 0, 0, 0), frames_out=a)
        evaluate(self.model(), split, torch.device("cpu"), 1, 1, evaluation_segments(split, 0, 0, 0), frames_out=b, identities_out=[])
        assert all(np.array_equal(x[0], y[0]) for x, y in zip(a["memory"], b["memory"]))


def _frame(hyp, gt):
    """One frame: `hyp` [(id, x, y)], `gt` [(id, x, y)]; every hypothesis scored 1."""
    return (np.ones(len(hyp)), np.array([[x, y] for _, x, y in hyp]).reshape(-1, 2), [h for h, _, _ in hyp],
            np.array([[x, y] for _, x, y in gt]).reshape(-1, 2), [g for g, _, _ in gt])


class TestTheMetrics:
    def test_one_person_followed_throughout_is_perfect(self):
        frames = [_frame([("a", 0.0, 2.0 + 0.1 * t)], [("p", 0.0, 2.0 + 0.1 * t)]) for t in range(10)]
        m = identity_metrics([frames], threshold=0.5)
        assert m["idf1"] == pytest.approx(1.0) and m["id_switches"] == 0 and m["time_on_target"] == pytest.approx(1.0)

    def test_a_switch_halfway_halves_idf1_and_the_time_on_target(self):
        frames = [_frame([("a" if t < 5 else "b", 0.0, 2.0)], [("p", 0.0, 2.0)]) for t in range(10)]
        m = identity_metrics([frames], threshold=0.5)
        assert m["id_switches"] == 1 and m["idf1"] == pytest.approx(0.5) and m["time_on_target"] == pytest.approx(0.5)

    def test_a_hypothesis_past_the_radius_is_no_match(self):
        frames = [_frame([("a", 0.0, 2.0)], [("p", 0.0, 2.6)]) for _ in range(4)]
        m = identity_metrics([frames], threshold=0.5, radius=0.5)
        assert m["idf1"] == pytest.approx(0.0) and m["time_on_target"] == pytest.approx(0.0)

    def test_hypotheses_under_the_threshold_are_not_reported(self):
        frames = [(np.array([0.2]), np.array([[0.0, 2.0]]), ["a"], np.array([[0.0, 2.0]]), ["p"]) for _ in range(4)]
        assert identity_metrics([frames], threshold=0.5)["idf1"] == pytest.approx(0.0)

    def test_recordings_are_scored_apart_so_an_id_cannot_cross_them(self):
        one = [_frame([("a", 0.0, 2.0)], [("p", 0.0, 2.0)]) for _ in range(5)]
        m = identity_metrics([one, one], threshold=0.5)
        assert m["id_switches"] == 0 and m["idf1"] == pytest.approx(1.0) and m["people"] == 2


class TestWhySwitchesHappen:
    """Each identity switch sorted by cause, which decides the cure: churn (a fresh identity picks the person up after
    the old one dropped them -- after a gap in which they went unmatched, or while in view) needs a memory of retired
    slots; a swap (the new identity was just on someone else, or the old one moved to someone else) needs appearance;
    an unbacked detection (no slot behind it) is the memory's own spawn rule."""

    def test_a_fresh_identity_after_a_gap_is_churn_after_the_gap(self):
        frames = [_frame([("a", 0.0, 2.0)], [("p", 0.0, 2.0)]) for _ in range(5)] + [_frame([], [("p", 0.0, 2.0)]) for _ in range(2)] + \
                 [_frame([("b", 0.0, 2.0)], [("p", 0.0, 2.0)]) for _ in range(3)]
        assert switch_kinds([frames], threshold=0.5) == dict(churn_after_gap=1, churn_in_view=0, swap=0, unbacked=0)

    def test_a_fresh_identity_with_no_gap_is_churn_in_view(self):
        frames = [_frame([("a" if t < 5 else "b", 0.0, 2.0)], [("p", 0.0, 2.0)]) for t in range(10)]
        assert switch_kinds([frames], threshold=0.5) == dict(churn_after_gap=0, churn_in_view=1, swap=0, unbacked=0)

    def test_two_people_trading_identities_are_two_swaps(self):
        frames = [_frame([("a", 0.0, 2.0), ("b", 3.0, 2.0)] if t < 5 else [("b", 0.0, 2.0), ("a", 3.0, 2.0)],
                         [("p", 0.0, 2.0), ("q", 3.0, 2.0)]) for t in range(10)]
        assert switch_kinds([frames], threshold=0.5) == dict(churn_after_gap=0, churn_in_view=0, swap=2, unbacked=0)

    def test_a_detection_no_slot_backs_is_unbacked(self):
        frames = [_frame([("s:0:1" if t < 5 else f"s:free:{t}:0", 0.0, 2.0)], [("p", 0.0, 2.0)]) for t in range(6)]
        assert switch_kinds([frames], threshold=0.5) == dict(churn_after_gap=0, churn_in_view=0, swap=0, unbacked=1)


class TestTheOperatingPoint:
    def test_it_is_the_threshold_at_peak_f1(self):
        frames = [(np.array([0.9, 0.3]), np.array([[0.0, 2.0], [5.0, 5.0]]), np.array([[0.0, 2.0]])) for _ in range(5)]
        threshold = peak_f1_threshold(frames)
        assert 0.3 < threshold <= 0.9


class TestSortReportsItsTracks:
    def test_each_reported_detection_carries_its_track_id(self):
        tracker = SortTracker(match_radius=0.5, min_hits=1, max_age=1)
        out = tracker.step([(0.9, 0.0, 2.0), (0.8, 3.0, 3.0)])
        assert len(tracker.reported_ids) == len(out) == 2 and len(set(tracker.reported_ids)) == 2
        first = dict(zip([tuple(np.round(o[1:], 3)) for o in out], tracker.reported_ids))
        out = tracker.step([(0.9, 0.0, 2.05), (0.8, 3.0, 3.0)])
        again = dict(zip([tuple(np.round(o[1:], 3)) for o in out], tracker.reported_ids))
        assert again[(3.0, 3.0)] == first[(3.0, 3.0)]
        assert math.isclose(len(again), 2)
