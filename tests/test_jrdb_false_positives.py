"""`utils/jrdb_false_positives.py`: what JRDB's false positives on no one sit on, against the panorama and the clouds.

What these pin, on synthetic data: the bearing-to-column fit and its wrap at the panorama's seam, which 2D box a column
falls in, the height a person at a range should span, the point-cloud parse, the height of what stands at a place,
the sort into categories, and the stratified sample. The fit and the cloud transform are checked against the real
files by the script itself, which refuses to sort if either does not hold on JRDB's labelled people.
"""
import math
import sys
from pathlib import Path

import numpy as np

UTILS = Path(__file__).resolve().parents[1] / "utils"
sys.path.insert(0, str(UTILS))
sys.path.insert(0, str(UTILS.parent / "library"))

from jrdb_false_positives import (  # noqa: E402
    WIDTH, boxes_at, category, column, expected_height_px, fit_columns, height_near, laser_bearing, parse_cloud, stratified,
)


class TestTheColumnFit:
    def test_recovers_sign_and_offset_through_the_seam(self):
        bearings = np.linspace(-math.pi, math.pi, 50, endpoint=False)
        cols = (1900.0 - WIDTH / (2 * math.pi) * bearings) % WIDTH
        sign, offset, residual = fit_columns(bearings, cols + np.random.default_rng(0).normal(0, 2, len(cols)))
        assert sign == -1 and abs((offset - 1900.0 + WIDTH / 2) % WIDTH - WIDTH / 2) < 2 and residual < 4
        np.testing.assert_allclose(column(bearings, sign, offset), cols, atol=4)

    def test_the_wrong_sign_leaves_a_large_residual(self):
        bearings = np.linspace(-3, 3, 40)
        cols = (1880.0 - WIDTH / (2 * math.pi) * bearings) % WIDTH
        assert fit_columns(bearings, cols)[0] == -1
        assert fit_columns(bearings, (2 * 1880.0 - cols) % WIDTH)[0] == 1


class TestTheBoxes:
    BOXES = np.array([[100, 50, 40, 120], [3740, 60, 50, 100]], float)      # the second wraps past the seam

    def test_a_column_inside_a_box_finds_it_and_one_outside_finds_none(self):
        assert boxes_at(120.0, self.BOXES).tolist() == [0]
        assert boxes_at(300.0, self.BOXES).tolist() == []

    def test_a_box_across_the_seam_holds_both_ends(self):
        assert boxes_at(3750.0, self.BOXES).tolist() == [1] and boxes_at(10.0, self.BOXES).tolist() == [1]

    def test_a_person_spans_fewer_pixels_further_away(self):
        near, far = expected_height_px(2.0), expected_height_px(8.0)
        assert near > far > 0 and math.isclose(far, WIDTH / (2 * math.pi) * 2 * math.atan(0.85 / 8.0))


class TestTheBearing:
    def test_reads_the_projects_cartesian_frame(self):
        r, phi = 4.0, 0.7
        assert math.isclose(laser_bearing(np.array([[-r * math.sin(phi), r * math.cos(phi)]]))[0], phi)


class TestTheClouds:
    def test_parses_x_y_z_at_their_offsets(self):
        points = np.array([[1.0, 2.0, 3.0, 7.0], [4.0, 5.0, 6.0, 8.0]], np.float32)
        fields = [("intensity", 0), ("x", 4), ("y", 8), ("z", 12)]
        raw = np.concatenate([points[:, 3:], points[:, :3]], 1).astype(np.float32).tobytes()
        np.testing.assert_allclose(parse_cloud(raw, fields, 16), points[:, :3])

    def test_height_is_the_tallest_point_above_the_ground_near_the_place(self):
        cloud = np.array([[2.0, 0.0, -0.4], [2.1, 0.05, 1.3], [5.0, 0.0, 2.0]])
        count, height = height_near(cloud, np.array([2.0, 0.0]), radius=0.25, ground_z=-0.5)
        assert count == 2 and math.isclose(height, 1.8)
        assert height_near(cloud, np.array([9.0, 9.0]), 0.25, -0.5) == (0, 0.0)


class TestTheSort:
    def test_every_category_from_its_cues(self):
        assert category("2d_only", 30, 1.6) == "a person labelled in 2D only"
        assert category("labelled_elsewhere", 30, 1.6) == "on a labelled person's bearing, at another depth"
        assert category(None, 30, 1.6) == "a tall structure"
        assert category(None, 30, 0.7) == "a low object"
        assert category(None, 0, 0.0) == "nothing above the laser"
        assert category(None, 30, 0.1) == "nothing above the laser"

    def test_the_sample_takes_at_most_n_of_each_category_reproducibly(self):
        items = [{"category": c, "i": i} for i, c in enumerate("aaaaabbc")]
        a, b = stratified(items, 2, seed=1), stratified(items, 2, seed=1)
        assert a == b and sorted(x["category"] for x in a) == ["a", "a", "b", "b", "c"]
