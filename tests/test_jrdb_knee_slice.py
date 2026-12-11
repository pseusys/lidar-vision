"""JRDB from a knee-height slice of its two Velodynes, as Li2Former reads JRDB: a second JRDB partition.

What must hold: each cloud reaches the 3D labels' frame by the transform measured against the label boxes; the floor
is found under the clutter rather than on a table top; the slice keeps, per bearing of JRDB's grid, the nearest return
inside a 10 cm band at knee height and writes a missing one as the laser's marker; a label is its box centre as range
and bearing in that same frame; and the partition keeps a label with four returns near it and drops one with three.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import extract_jrdb_knee as knee  # noqa: E402
import train_takheliped as tt  # noqa: E402
from extract_jrdb import write_recording  # noqa: E402
from takheliped.datasets.jrdb_dataset import JRDB_RANGE_LIMIT_M, N_BEAMS, jrdb_laser_angles  # noqa: E402

FLOOR = -0.93


def test_a_cloud_reaches_the_label_frame_by_its_rotation_then_minus_its_translation():
    p = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 1.0]])
    np.testing.assert_allclose(knee.to_label_frame(p, "upper_velodyne"),
                               [[np.cos(0.085), np.sin(0.085), 0.33529], [-2 * np.sin(0.085), 2 * np.cos(0.085), 1.33529]])
    np.testing.assert_allclose(knee.to_label_frame(p, "lower_velodyne"), [[1.0, 0.0, -0.13511], [0.0, 2.0, 0.86489]])


def test_the_floor_is_found_under_the_clutter_not_on_a_table_top():
    rng = np.random.default_rng(0)
    def ring(n, z, r_lo, r_hi):
        a, r = rng.uniform(-np.pi, np.pi, n), rng.uniform(r_lo, r_hi, n)
        return np.c_[r * np.cos(a), r * np.sin(a), z + rng.normal(0, 0.005, n)]
    floor, tables, wall = ring(2000, FLOOR, 1.0, 10.0), ring(5000, -0.2, 1.0, 10.0), ring(1000, 0.0, 3.0, 4.0)
    wall[:, 2] = rng.uniform(-0.9, 1.0, len(wall))
    under_the_robot = ring(9000, -0.5, 0.0, 0.9)
    assert knee.floor_height(np.concatenate([floor, tables, wall, under_the_robot])) == pytest.approx(FLOOR, abs=0.01)


def test_the_floor_the_slice_is_cut_from_is_the_robots_own():
    """The robot stands on the floor, so the floor sits at one height in its frame: per-recording estimates read a
    sloping street or a room of tables instead (an upper-sensor estimate at -0.195 m in a meeting room)."""
    assert knee.FLOOR_M == pytest.approx(-0.925)
    assert knee.BAND_M == (0.45, 0.55)


def test_the_slice_keeps_the_nearest_return_of_each_bearing_inside_the_band():
    band = FLOOR + 0.5
    points = np.array([[2.0, 0.0, band], [3.0, 0.0, band], [0.0, 4.0, band], [-5.0, 0.0, band],
                       [1.0, 0.0, FLOOR + 0.7], [0.0, 1.0, FLOOR + 0.3]])
    scan = knee.knee_scan(points, FLOOR)
    angles = jrdb_laser_angles()
    assert scan.shape == (N_BEAMS,) and scan.dtype == np.float32
    ahead, left, behind = (int(np.argmin(np.abs(angles - a))) for a in (0.0, np.pi / 2, np.pi))
    assert scan[ahead] == pytest.approx(2.0) and scan[left] == pytest.approx(4.0) and scan[behind] == pytest.approx(5.0)
    rest = np.delete(scan, [ahead, left, behind])
    assert knee.NO_RETURN_M > JRDB_RANGE_LIMIT_M and np.all(rest == knee.NO_RETURN_M)


def test_a_label_is_its_box_centre_as_range_and_bearing():
    boxes = [{"box": {"cx": 3.0, "cy": 4.0, "cz": -0.5}}, {"box": {"cx": -1.0, "cy": 0.0, "cz": -0.5}}]
    np.testing.assert_allclose(knee.label_polar(boxes), [[5.0, np.arctan2(4.0, 3.0)], [1.0, np.pi]])
    assert knee.label_polar([]).shape == (0, 2)


def test_the_knee_partition_keeps_a_label_with_four_returns_and_drops_one_with_three(tmp_path, monkeypatch):
    monkeypatch.setattr(tt, "JRDB_KNEE_SLICE_PATH", tmp_path)
    angles = jrdb_laser_angles()
    i = int(np.argmin(np.abs(angles)))
    scans = np.full((2, N_BEAMS), knee.NO_RETURN_M, np.float32)
    scans[0, i - 1:i + 3] = 3.0
    scans[1, i - 1:i + 2] = 3.0
    person = np.array([[3.0, 0.0]])
    write_recording(tmp_path / "train", "rec", np.array([0.0, 0.07]), scans, np.zeros((2, 3)), {0: person, 1: person})
    ds = tt.JRDB.load("train", None, "knee-slice")
    assert [len(p) for p in ds.det_wp[0]] == [1, 0]
    assert [len(p) for p in ds.det_hidden[0]] == [0, 1]
