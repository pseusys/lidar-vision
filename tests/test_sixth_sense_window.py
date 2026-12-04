"""`utils/sixth_sense_window.py`: the full-circle run scored inside each frame's camera window and outside it.

The window is the crop's own rule (`SixthSense_Dataset`): 64 rays about the camera's frame axis, kept by bearing and
wrapping round the seam. Detections and labels come in this project's laser frame, x = -r sin(phi), y = r cos(phi),
which is what `evaluate` hands back; the test builds them that way so a swapped convention fails here.
"""
import math
import sys
from pathlib import Path

import numpy as np

UTILS = Path(__file__).resolve().parents[1] / "utils"
sys.path.insert(0, str(UTILS))
sys.path.insert(0, str(UTILS.parent / "library"))

from sixth_sense_window import HALF, as_the_memory_reads, bearing, split_by_window, window_valid  # noqa: E402


def _xy(r, phi):
    return [-r * math.sin(phi), r * math.cos(phi)]


def _frame(scores, people_xy, labels_xy):
    return np.asarray(scores, np.float32), np.asarray(people_xy, np.float64).reshape(-1, 2), np.asarray(labels_xy, np.float64).reshape(-1, 2)


class TestTheBearing:
    def test_reads_the_laser_frame_convention(self):
        np.testing.assert_allclose(bearing(np.array([_xy(3.0, 0.4), _xy(2.0, -2.0)])), [0.4, -2.0], atol=1e-9)


class TestTheSplit:
    def test_a_detection_and_a_label_inside_the_window_stay_in_and_the_rest_go_out(self):
        frame = _frame([0.9, 0.2], [_xy(2.0, 0.1), _xy(2.0, 1.5)], [_xy(2.1, 0.12), _xy(3.0, -1.0)])
        (inside,), (outside,) = split_by_window([frame], [0], np.array([0.0]))
        assert inside[0].tolist() == [np.float32(0.9)] and len(inside[2]) == 1
        assert outside[0].tolist() == [np.float32(0.2)] and len(outside[2]) == 1

    def test_the_window_is_the_crop_s_half_width(self):
        assert math.isclose(HALF, math.radians(32))
        edge = _frame([0.5, 0.5], [_xy(2.0, HALF - 1e-3), _xy(2.0, HALF + 1e-3)], [])
        (inside,), _ = split_by_window([edge], [0], np.array([0.0]))
        assert len(inside[0]) == 1

    def test_wraps_round_the_seam(self):
        frame = _frame([0.7], [_xy(2.0, math.pi - 0.05)], [_xy(2.0, -math.pi + 0.05)])
        (inside,), _ = split_by_window([frame], [0], np.array([math.pi]))
        assert len(inside[0]) == 1 and len(inside[2]) == 1

    def test_each_frame_reads_its_own_centre_by_its_packed_index(self):
        frames = [_frame([0.9], [_xy(2.0, 1.0)], [_xy(2.0, 1.0)])] * 2
        (a, b), _ = split_by_window(frames, [1, 0], np.array([1.0, -1.0]))
        assert len(a[0]) == 0 and len(b[0]) == 1


class TestTheWindowOnlyInput:
    def test_a_candidate_outside_its_frame_s_window_is_made_invalid_and_none_inside_is(self):
        xy = np.array([[_xy(2.0, 0.0), _xy(2.0, 1.2)], [_xy(2.0, 1.2), _xy(2.0, 0.0)]], np.float32)
        valid = np.ones((2, 2), bool)
        np.testing.assert_array_equal(window_valid(xy, valid, np.array([0.0, 1.2])), [[True, False], [True, False]])

    def test_an_invalid_candidate_stays_invalid(self):
        xy = np.array([[_xy(2.0, 0.0)]], np.float32)
        assert not window_valid(xy, np.zeros((1, 1), bool), np.array([0.0]))[0, 0]


class TestTheMemorysInput:
    """The window reading hands the memory the candidates it was trained on: stage 2's decoder features for a memory that
    reads them, none for the featureless one -- before 2026-12-04 it dropped them for both, which refused the first."""

    @staticmethod
    def split(width):
        from train_takheliped import SequenceCandidates, Split
        t, p, g = 2, 3, 1
        data = SequenceCandidates(xy=np.zeros((t, p, 2), np.float32), score=np.zeros((t, p), np.float32), valid=np.ones((t, p), bool),
                                  target=np.zeros((t, p), bool), pose=np.zeros((t, 3), np.float32), time=np.arange(t, dtype=np.float64),
                                  annotated=np.ones(t, bool), gt_xy=np.zeros((t, g, 2), np.float32), gt_valid=np.zeros((t, g), bool),
                                  gt_covered=np.zeros((t, g), bool), features=np.ones((t, p, width), np.float32),
                                  free_range=np.zeros((t, 8), np.float32))
        return Split(data=data, offsets=np.array([0]), lengths=np.array([t]), dt=np.full(t, 0.1))

    def test_a_memory_trained_on_the_features_keeps_them(self):
        assert as_the_memory_reads(self.split(5), {"candidate_features": "True"}).data.features.shape[-1] == 5

    def test_the_featureless_memory_reads_none(self):
        assert as_the_memory_reads(self.split(5), {"candidate_features": "False"}).data.features.shape[-1] == 0
