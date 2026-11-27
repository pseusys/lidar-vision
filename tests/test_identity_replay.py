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
from identity_replay import Gallery, identity_metrics, peak_f1_threshold, relink, switch_kinds  # noqa: E402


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


def _posed(hyp, gt, t, pose=(0.0, 0.0, 0.0)):
    """A frame with the robot's pose and the time: what the gallery needs to place an identity in the room."""
    return (*_frame(hyp, gt), np.asarray(pose, np.float64), float(t))


class TestTheGallery:
    """Identities lost a moment ago, kept by place and time: a fresh identity that turns up where one was just lost
    takes it over (`Gallery.handover` also lets a younger identity already in view take over one that has just gone).
    It relabels what the memory reports and changes none of it, so detection AP cannot move."""

    def test_a_fresh_identity_where_one_was_lost_inherits_it(self):
        frames = [_posed([("a", 0.0, 2.0)], [("p", 0.0, 2.0)], t * 0.1) for t in range(5)] + \
                 [_posed([], [("p", 0.0, 2.0)], t * 0.1) for t in range(5, 7)] + \
                 [_posed([("b", 0.0, 2.1)], [("p", 0.0, 2.0)], t * 0.1) for t in range(7, 10)]
        relinked = relink([frames], threshold=0.5, gallery=Gallery(radius_m=0.5, keep_s=2.0))
        assert identity_metrics(relinked, threshold=0.5)["id_switches"] == 0
        assert identity_metrics([frames], threshold=0.5)["id_switches"] == 1

    def test_a_fresh_identity_far_from_any_lost_one_keeps_its_own(self):
        frames = [_posed([("a", 0.0, 2.0)], [("p", 0.0, 2.0)], 0.0), _posed([("b", 5.0, 5.0)], [("q", 5.0, 5.0)], 0.1)]
        relinked = relink([frames], threshold=0.5, gallery=Gallery(radius_m=0.5, keep_s=2.0))
        assert relinked[0][1][2] == ["b"]

    def test_an_identity_lost_longer_than_the_keep_time_is_not_inherited(self):
        frames = [_posed([("a", 0.0, 2.0)], [], 0.0), _posed([("b", 0.0, 2.0)], [], 5.0)]
        relinked = relink([frames], threshold=0.5, gallery=Gallery(radius_m=0.5, keep_s=2.0))
        assert relinked[0][1][2] == ["b"]

    def test_the_place_is_the_room_s_so_a_turning_robot_does_not_fool_it(self):
        # The person stands still at (0, 2) in the room; the robot turns 90 deg between the two sightings, so the
        # detection frame sees them at (-2, 0) the second time.
        frames = [_posed([("a", 0.0, 2.0)], [], 0.0, (0.0, 0.0, 0.0)), _posed([("b", -2.0, 0.0)], [], 0.5, (0.0, 0.0, -math.pi / 2))]
        relinked = relink([frames], threshold=0.5, gallery=Gallery(radius_m=0.3, keep_s=2.0))
        assert relinked[0][1][2] == ["a"]

    def test_a_younger_identity_in_view_takes_over_only_with_handover(self):
        frames = [_posed([("a", 0.0, 2.0)], [("p", 0.0, 2.0)], t * 0.1) for t in range(3)] + \
                 [_posed([("a", 0.0, 2.0), ("b", 0.1, 2.0)], [("p", 0.0, 2.0)], t * 0.1) for t in range(3, 5)] + \
                 [_posed([("b", 0.1, 2.0)], [("p", 0.0, 2.0)], t * 0.1) for t in range(5, 9)]
        assert relink([frames], 0.5, Gallery(radius_m=0.5, keep_s=2.0))[0][-1][2] == ["b"]
        assert relink([frames], 0.5, Gallery(radius_m=0.5, keep_s=2.0, handover=True))[0][-1][2] == ["a"]

    def test_detections_under_the_threshold_neither_lose_nor_inherit(self):
        frames = [_posed([("a", 0.0, 2.0)], [], 0.0), (np.array([0.1]), np.array([[0.0, 2.0]]), ["b"], np.zeros((0, 2)), [],
                                                        np.zeros(3), 0.1)]
        assert relink([frames], threshold=0.5, gallery=Gallery(radius_m=0.5, keep_s=2.0))[0][1][2] == ["b"]


def _looked(hyp, gt, t, looks, pose=(0.0, 0.0, 0.0)):
    """A posed frame with each reported detection's appearance vector, NaN where it has none (a coasting report)."""
    return (*_posed(hyp, gt, t, pose), np.asarray(looks, np.float64).reshape(len(hyp), -1))


class TestTheGalleryByAppearance:
    """With an appearance vector on each detection, the gallery chooses the heir by place plus `appearance_m` metres per
    unit of cosine distance between the newcomer and the lost identity's look, a running average of its detections; and
    `min_similarity` refuses an heir that looks like no one lost. A detection with no vector falls back to place."""

    A, B = [1.0, 0.0], [0.0, 1.0]

    def test_the_heir_is_the_lost_identity_it_looks_like_not_the_nearest(self):
        # a and b walk side by side and are both lost; the one newcomer turns up nearest a, looking like b.
        frames = [_looked([("a", 0.0, 2.0), ("b", 0.4, 2.0)], [], t * 0.1, [self.A, self.B]) for t in range(3)] + \
                 [_looked([("c", 0.05, 2.0)], [], 0.4, [self.B])]
        assert relink([frames], 0.5, Gallery(radius_m=0.5, keep_s=2.0))[0][-1][2] == ["a"]
        assert relink([frames], 0.5, Gallery(radius_m=0.5, keep_s=2.0, appearance_m=1.0))[0][-1][2] == ["b"]

    def test_a_newcomer_that_looks_like_no_one_lost_keeps_its_own_identity_under_a_floor(self):
        frames = [_looked([("a", 0.0, 2.0)], [], 0.0, [self.A]), _looked([("c", 0.0, 2.0)], [], 0.1, [self.B])]
        assert relink([frames], 0.5, Gallery(radius_m=0.5, keep_s=2.0))[0][-1][2] == ["a"]
        assert relink([frames], 0.5, Gallery(radius_m=0.5, keep_s=2.0, min_similarity=0.5))[0][-1][2] == ["c"]

    def test_a_detection_with_no_appearance_falls_back_to_place(self):
        frames = [_looked([("a", 0.0, 2.0)], [], 0.0, [self.A]), _looked([("c", 0.0, 2.0)], [], 0.1, [[np.nan, np.nan]])]
        gallery = Gallery(radius_m=0.5, keep_s=2.0, appearance_m=1.0, min_similarity=0.5)
        assert relink([frames], 0.5, gallery)[0][-1][2] == ["a"]

    def test_the_look_follows_the_identity_s_recent_detections(self):
        # a looked like A long ago and like B lately; the newcomer looking like B inherits it past the floor.
        frames = [_looked([("a", 0.0, 2.0)], [], t * 0.1, [self.A if t < 2 else self.B]) for t in range(20)] + \
                 [_looked([("c", 0.0, 2.0)], [], 2.1, [self.B])]
        assert relink([frames], 0.5, Gallery(radius_m=0.5, keep_s=2.0, min_similarity=0.9))[0][-1][2] == ["a"]

    def test_the_frames_keep_their_vectors(self):
        frames = [_looked([("a", 0.0, 2.0)], [], 0.0, [self.A])]
        out = relink([frames], 0.5, Gallery(radius_m=0.5, keep_s=2.0))[0][0]
        assert len(out) == 8
        np.testing.assert_array_equal(out[7], [self.A])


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
