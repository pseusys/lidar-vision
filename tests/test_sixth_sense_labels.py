"""`utils/sixth_sense_labels.py`: how far Sixth-Sense's labels can be trusted, against its motion-capture markers.

The rules it must keep: a marker row of zeros is a lost marker, never a person at the origin; a marker is placed in
the robot's frame by the robot's own motion-capture pose, bearing measured as the fused scan's rays are (0 ahead,
counter-clockwise positive); a label's support is its distance to the nearest real return, a 10 m reading being no
return; a run is a stretch of consecutive frames, counted from its own length; and two sources pair one to one within
the match radius.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from sixth_sense_labels import in_window, marker_polar, nearest_return, pair, runs  # noqa: E402


def pose(x, y, yaw):
    """A row of `[x, y, z, qx, qy, qz, qw]` turned by `yaw` about z."""
    return [x, y, 0.0, 0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)]


class TestMarkerPolar:
    def test_a_marker_ahead_of_a_robot_facing_along_x(self):
        out = marker_polar(np.array([pose(3.0, 0.0, 0.0)]), np.array([pose(1.0, 0.0, 0.0)]))
        np.testing.assert_allclose(out, [[2.0, 0.0]], atol=1e-12)

    def test_a_marker_to_the_left_is_at_plus_ninety_degrees(self):
        out = marker_polar(np.array([pose(0.0, 2.0, 0.0)]), np.array([pose(0.0, 0.0, 0.0)]))
        np.testing.assert_allclose(out, [[2.0, np.pi / 2]], atol=1e-12)

    def test_the_robot_s_heading_turns_the_bearing(self):
        # The robot faces +y; a marker on +y is dead ahead.
        out = marker_polar(np.array([pose(0.0, 2.0, 0.0)]), np.array([pose(0.0, 0.0, np.pi / 2)]))
        np.testing.assert_allclose(out, [[2.0, 0.0]], atol=1e-12)

    def test_a_row_of_zeros_is_a_lost_marker(self):
        out = marker_polar(np.zeros((1, 7)), np.array([pose(1.0, 1.0, 0.0)]))
        assert np.isnan(out).all()


class TestInWindow:
    def test_within_the_half_width_of_the_frame_axis_and_across_the_seam(self):
        half = np.radians(31.5)
        bearing = np.array([0.5, 0.6, np.pi - 0.1, -np.pi + 0.1])
        frame = np.array([0.0, 0.0, -np.pi + 0.2, np.pi - 0.2])
        assert in_window(bearing, frame, half).tolist() == [True, False, True, True]

    def test_a_lost_marker_is_in_no_window(self):
        assert in_window(np.array([np.nan]), np.array([0.0]), 1.0).tolist() == [False]


class TestNearestReturn:
    ANGLES = np.radians(np.arange(-5, 6, 1.0))

    def test_the_distance_to_the_nearest_return_in_the_plane(self):
        scan = np.full(len(self.ANGLES), 10.0)
        scan[5] = 2.0                                       # the ray dead ahead hits at 2 m
        np.testing.assert_allclose(nearest_return(scan, self.ANGLES, np.array([[2.3, 0.0]])), [0.3], atol=1e-9)

    def test_a_reading_at_the_range_limit_is_no_return(self):
        scan = np.full(len(self.ANGLES), 10.0)
        assert np.isinf(nearest_return(scan, self.ANGLES, np.array([[9.9, 0.0]])))[0]

    def test_no_labels(self):
        assert nearest_return(np.full(3, 2.0), self.ANGLES[:3], np.zeros((0, 2))).shape == (0,)


class TestRuns:
    def test_the_lengths_of_each_stretch_of_true(self):
        assert runs(np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], bool)).tolist() == [2, 1, 3]

    @pytest.mark.parametrize("mask, expected", [([], []), ([0, 0], []), ([1, 1], [2])])
    def test_the_edges(self, mask, expected):
        assert runs(np.array(mask, bool)).tolist() == expected


class TestPair:
    def test_one_to_one_within_the_radius_with_the_distances_and_the_unpaired(self):
        a = np.array([[0.0, 2.0], [0.0, 5.0]])
        b = np.array([[0.1, 2.0], [3.0, 3.0]])
        pairs, dist = pair(a, b, 0.5)
        assert pairs == [(0, 0)]
        np.testing.assert_allclose(dist, [0.1])

    def test_either_side_empty(self):
        assert pair(np.zeros((0, 2)), np.array([[0.0, 1.0]]), 0.5) == ([], [])
