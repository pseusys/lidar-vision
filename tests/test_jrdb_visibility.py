"""`utils/jrdb_visibility.py`: JRDB's detections scored with and without the people the visibility rule drops.

DR-SPAAM's JRDB protocol drops a label the laser does not see -- five returns or fewer within 0.4 m of its centre -- before
matching, so a detection on one is a false positive. The script asks how much of a detector's false-positive count is
that, by scoring the same detections three ways. Each way is pinned here against the scorer it has to agree with: the
published protocol is `score_detections` itself, and the other two are that scorer on a changed detection or label set,
wherever the change is unambiguous.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from jrdb_visibility import assign, false_positive_sources, regimes  # noqa: E402
from train_takheliped import score_detections  # noqa: E402

NONE = np.zeros((0, 2))


def _frames():
    """Six frames with one seen person each, found at falling scores, beside a detection on an unseen label in the
    even frames -- above every true detection in frame 0, below them elsewhere -- and one wild detection in frame 3."""
    frames, hidden = [], []
    for f in range(6):
        scores, xy = [0.9 - 0.1 * f], [(0.0, 3.0)]
        unseen = np.array([(2.0, 5.0)])
        if f % 2 == 0:
            scores.append(0.95 if f == 0 else 0.15)
            xy.append((2.1, 5.0))
        if f == 3:
            scores.append(0.5)
            xy.append((-6.0, 1.0))
        frames.append((np.array(scores), np.array(xy), np.array([(0.0, 3.05)])))
        hidden.append(unseen)
    return frames, hidden


class TestTheAssignment:
    def test_a_seen_label_wins_a_detection_within_reach_of_both(self):
        to_seen, to_hidden = assign(np.array([(0.0, 3.0)]), np.array([(0.2, 3.0)]), np.array([(-0.2, 3.0)]), 0.5)
        assert to_seen.tolist() == [True] and to_hidden.tolist() == [-1]

    def test_as_many_seen_labels_are_covered_as_possible_then_as_many_unseen(self):
        """Detection 0 reaches the seen and the unseen label, detection 1 only the seen one: giving 0 to the seen label
        would leave 1 a false positive and the unseen label bare."""
        det = np.array([(0.0, 3.0), (0.45, 3.0)])
        to_seen, to_hidden = assign(det, np.array([(0.3, 3.0)]), np.array([(-0.3, 3.0)]), 0.5)
        assert to_seen.tolist() == [False, True] and to_hidden.tolist() == [0, -1]

    def test_nothing_within_reach_is_nothing(self):
        to_seen, to_hidden = assign(np.array([(5.0, 5.0)]), np.array([(0.0, 3.0)]), NONE, 0.5)
        assert to_seen.tolist() == [False] and to_hidden.tolist() == [-1]


class TestTheThreeWays:
    def test_dr_spaams_way_is_the_scorer_every_jrdb_number_came_from(self):
        frames, hidden = _frames()
        assert regimes(frames, hidden, 0.5)["drspaam"] == pytest.approx(score_detections(frames, radius=0.5)["ap"])

    def test_ignoring_the_unseen_labels_is_scoring_without_the_detections_on_them(self):
        frames, hidden = _frames()
        kept = [(s[:1].copy() if len(s) > 1 and f % 2 == 0 else s, xy[:1] if len(s) > 1 and f % 2 == 0 else xy, gt)
                for f, (s, xy, gt) in enumerate(frames)]
        kept[3] = frames[3]
        ap = regimes(frames, hidden, 0.5)
        assert ap["hidden_ignored"] == pytest.approx(score_detections(kept, radius=0.5)["ap"])
        assert ap["hidden_ignored"] > ap["drspaam"]

    def test_every_label_is_the_scorer_with_the_unseen_labels_as_ground_truth(self):
        frames, hidden = _frames()
        every = [(s, xy, np.concatenate([gt, h])) for (s, xy, gt), h in zip(frames, hidden)]
        assert regimes(frames, hidden, 0.5)["every_label"] == pytest.approx(score_detections(every, radius=0.5)["ap"])

    def test_the_radius_is_an_argument(self):
        frames, hidden = _frames()
        assert regimes(frames, hidden, 0.05)["drspaam"] == pytest.approx(score_detections(frames, radius=0.05)["ap"])


class TestTheUnseenLabels:
    def test_only_labels_inside_the_laser_s_range_count(self):
        """The extractor writes every label of the frame, 2.3 per test frame past 25 m: no detector here can reach them,
        and the seen ones past 25 m never reach the scorer either (the trainer's rated-range filter)."""
        from types import SimpleNamespace

        from jrdb_visibility import hidden_labels
        ds = SimpleNamespace(det_id=[[0]], det_hidden=[[np.array([(5.0, 0.0), (25.5, 0.0)])]], idet2iscan=[{0: 0}],
                             scans=[np.full((1, 1091), 26.0)])
        xy, returns = hidden_labels(ds)
        assert np.allclose(xy[0], [[0.0, 5.0]]) and returns[0].tolist() == [0]


class TestWhereTheFalsePositivesSit:
    def test_each_false_positive_at_the_threshold_lands_in_one_place(self):
        seen = np.array([(0.0, 3.0)])
        unseen = np.array([(3.0, 3.0), (-3.0, 3.0)])
        det = np.array([(0.0, 3.0), (3.1, 3.0), (-3.1, 3.0), (0.7, 3.0), (8.0, 8.0), (0.0, 3.0)])
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1])
        out = false_positive_sources([(scores, det, seen)], [unseen], [np.array([3, 0])], 0.5, threshold=0.3, beside_m=1.0)
        assert out["true_positive_per_frame"] == 1
        assert out["false_positive_per_frame"] == 4
        assert out["on_a_glimpsed_label_per_frame"] == 1 and out["on_an_empty_label_per_frame"] == 1
        assert out["beside_a_person_per_frame"] == 1 and out["on_no_one_per_frame"] == 1

    def test_it_also_says_how_many_unseen_labels_a_detection_lands_on(self):
        seen, unseen = np.array([(0.0, 3.0)]), np.array([(3.0, 3.0), (-3.0, 3.0), (6.0, 3.0)])
        det, scores = np.array([(3.1, 3.0)]), np.array([0.9])
        out = false_positive_sources([(scores, det, seen)], [unseen], [np.array([4, 2, 0])], 0.5, threshold=0.3, beside_m=1.0)
        assert out["glimpsed_labels_per_frame"] == 2 and out["empty_labels_per_frame"] == 1
        assert out["glimpsed_labels_found"] == pytest.approx(0.5) and out["empty_labels_found"] == 0.0

    def test_the_counts_are_per_frame(self):
        seen, unseen = np.array([(0.0, 3.0)]), np.array([(3.0, 3.0)])
        frame = (np.array([0.9, 0.8]), np.array([(0.0, 3.0), (3.0, 3.0)]), seen)
        out = false_positive_sources([frame, frame], [unseen, unseen], [np.array([2]), np.array([2])], 0.5, 0.3, 1.0)
        assert out["false_positive_per_frame"] == 1 and out["frames"] == 2


class TestTheRangeBands:
    """What near-range detections cost: the same frames scored with labels and detections both cut to under `near_m`,
    and to `near_m` or more."""

    @staticmethod
    def _near_false_positives():
        """Four frames, each with a person at 3 m found at a falling score, and in the first two a detection on nothing
        0.7 m from the sensor that outscores every person."""
        frames = []
        for f in range(4):
            scores, xy = [0.6 - 0.1 * f], [(0.0, 3.0)]
            if f < 2:
                scores.append(0.9)
                xy.append((0.0, -0.7))
            frames.append((np.array(scores), np.array(xy), np.array([(0.0, 3.05)])))
        return frames

    def test_the_far_band_is_the_scorer_without_the_near_detections(self):
        from jrdb_visibility import range_bands
        frames = self._near_false_positives()
        far_only = [(s[:1], xy[:1], gt) for s, xy, gt in frames]
        bands = range_bands(frames, near_m=1.5, radius=0.5, threshold=0.3)
        assert bands["far"]["ap"] == pytest.approx(score_detections(far_only, radius=0.5)["ap"])
        assert bands["far"]["ap"] > score_detections(frames, radius=0.5)["ap"]
        assert bands["far"]["people"] == 4 and bands["near"]["people"] == 0

    def test_the_near_band_counts_its_detections_at_the_threshold_per_frame(self):
        from jrdb_visibility import range_bands
        bands = range_bands(self._near_false_positives(), near_m=1.5, radius=0.5, threshold=0.3)
        assert bands["near"]["detections_per_frame"] == pytest.approx(0.5)
        assert bands["far"]["detections_per_frame"] == pytest.approx(0.75)
        assert np.isnan(bands["near"]["ap"])

    def test_a_label_on_the_boundary_is_far(self):
        from jrdb_visibility import range_bands
        frames = [(np.array([0.8]), np.array([(0.0, 1.5)]), np.array([(0.0, 1.5)])),
                  (np.array([0.7]), np.array([(4.0, 4.0)]), np.array([(0.0, 1.5)])),
                  (np.array([0.6]), np.array([(0.0, 1.5)]), np.array([(0.0, 1.5)]))]
        bands = range_bands(frames, near_m=1.5, radius=0.5, threshold=0.3)
        assert bands["far"]["people"] == 3 and bands["near"]["people"] == 0
        assert bands["far"]["ap"] == pytest.approx(score_detections(frames, radius=0.5)["ap"])

    def test_the_report_carries_the_bands_at_the_peak_threshold(self):
        from jrdb_visibility import report
        frames = self._near_false_positives()
        out = report(frames, [NONE] * len(frames), [np.zeros(0, int)] * len(frames), near_m=1.5)
        assert set(out["by_range"]) == {"near", "far", "near_m", "threshold"}
        assert out["by_range"]["near_m"] == 1.5 and out["by_range"]["threshold"] == pytest.approx(out["at_peak_f1"]["threshold"])
