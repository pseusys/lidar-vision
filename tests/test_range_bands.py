"""`train_takheliped.range_bands`: one detector's frames scored band by band of range from the sensor.

The near range is where TAKHeLiPeD trails the cutout on JRDB, and two of its input channels are sized in degrees rather
than metres, so the question "where along the range does a detector lose" is asked of every dataset with one reader. Each
band cuts the labels and the detections alike and is scored by `score_detections`, the scorer every number here comes
from; beside the AP, the band's errors at one threshold are split three ways -- people missed, detections beside a person
(a duplicate or a displaced vote) and detections on no one -- since a fix for each is a different fix.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from train_takheliped import build_parser, peak_f1_threshold, range_bands, score_detections  # noqa: E402


def _frames():
    """Four frames: a person at 0.8 m and one at 4 m, each found; frames 0-1 add a duplicate 0.54 m from the near person and
    frame 2 a detection on nothing at 6 m; frame 3 misses the far person."""
    frames = []
    for f in range(4):
        scores, xy = [0.9 - 0.05 * f], [(0.0, 0.8)]
        if f != 3:
            scores.append(0.8 - 0.05 * f)
            xy.append((0.0, 4.0))
        if f < 2:
            scores.append(0.7)
            xy.append((0.5, 0.6))        # 0.78 m out, 0.54 m from the near person: unmatched, beside them
        if f == 2:
            scores.append(0.75)
            xy.append((6.0, 0.0))
        frames.append((np.array(scores), np.array(xy), np.array([(0.0, 0.8), (0.0, 4.05)])))
    return frames


class TestTheBands:
    def test_the_edges_make_contiguous_bands_with_an_open_last_one(self):
        bands = range_bands(_frames(), edges=(1.0, 5.0), radius=0.5, threshold=0.3)
        assert list(bands) == ["0-1", "1-5", "5-inf"]

    def test_each_band_is_the_scorer_on_that_band_s_labels_and_detections(self):
        frames = _frames()
        bands = range_bands(frames, edges=(1.0, 5.0), radius=0.5, threshold=0.3)
        near = [(s[np.linalg.norm(xy, axis=1) < 1.0], xy[np.linalg.norm(xy, axis=1) < 1.0], gt[:1]) for s, xy, gt in frames]
        assert bands["0-1"]["ap"] == pytest.approx(score_detections(near, radius=0.5)["ap"])
        assert bands["0-1"]["people"] == 4 and bands["1-5"]["people"] == 4 and bands["5-inf"]["people"] == 0

    def test_the_errors_at_the_threshold_split_three_ways_per_frame(self):
        bands = range_bands(_frames(), edges=(1.0, 5.0), radius=0.5, threshold=0.3)
        near, middle, far = bands["0-1"], bands["1-5"], bands["5-inf"]
        assert near["tp_per_frame"] == 1.0 and near["fn_per_frame"] == 0.0
        assert near["fp_beside_a_person_per_frame"] == pytest.approx(0.5) and near["fp_on_no_one_per_frame"] == 0.0
        assert middle["tp_per_frame"] == pytest.approx(0.75) and middle["fn_per_frame"] == pytest.approx(0.25)
        assert far["fp_on_no_one_per_frame"] == pytest.approx(0.25) and far["tp_per_frame"] == 0.0

    def test_a_band_without_people_has_no_ap(self):
        assert np.isnan(range_bands(_frames(), edges=(1.0, 5.0), radius=0.5, threshold=0.3)["5-inf"]["ap"])

    def test_the_threshold_is_the_whole_range_s_peak_f1(self):
        frames = _frames()
        t = peak_f1_threshold(frames, 0.5)
        assert 0.0 < t <= 0.9
        kept = [(s[s >= t], xy[s >= t], gt) for s, xy, gt in frames]
        assert score_detections(kept, radius=0.5)["recall"] > 0


class TestTheScoreFlag:
    def test_off_unless_asked_for_and_takes_the_edges(self):
        assert build_parser().parse_args(["score", "--stage2", "s.pth"]).eval_range_edges is None
        args = build_parser().parse_args(["score", "--stage2", "s.pth", "--eval-range-edges", "1", "1.5", "3"])
        assert args.eval_range_edges == [1.0, 1.5, 3.0]
