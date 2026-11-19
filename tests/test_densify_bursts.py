"""`utils/densify_bursts.py`: DROW's bursts densified by interpolating its own labels (item 124).

A person's position on an unannotated scan is interpolated between two annotations in world coordinates and put back
into that scan's own frame, so these tests check the geometry against cases whose answer is known -- a walker, a still
person seen from a moving robot -- and that an interval is refused whenever a label at either end has no partner.
"""
import ast
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import train_takheliped  # noqa: E402
from densify_bursts import (  # noqa: E402
    associator_accuracy, bursts, densify, densify_recording, leave_one_out, match_all, polar_to_xy, to_sensor, to_world, xy_to_polar,
)

RATE = 12.7


def _times(n):
    return np.arange(n) / RATE


class TestGeometry:
    def test_polar_and_xy_round_trip(self):
        polar = np.array([[3.0, 0.4], [7.5, -1.1]])
        np.testing.assert_allclose(xy_to_polar(polar_to_xy(polar)), polar)

    def test_drow_s_convention_ahead_is_y_and_left_is_negative_x(self):
        np.testing.assert_allclose(polar_to_xy(np.array([[2.0, np.pi / 2]])), [[-2.0, 0.0]], atol=1e-12)

    def test_world_and_sensor_are_inverses(self):
        xy, pose = np.array([[1.0, 4.0], [-2.0, 0.5]]), np.array([3.0, -1.0, 0.7])
        np.testing.assert_allclose(to_sensor(to_world(xy, pose), pose), xy, atol=1e-12)


class TestBurstsAndMatching:
    def test_bursts_are_runs_five_scans_apart(self):
        assert bursts([0, 5, 10, 30, 35, 41]) == [[0, 1, 2], [3, 4], [5]]

    def test_every_label_matched_one_to_one(self):
        a, b = np.array([[0.0, 0.0], [3.0, 0.0]]), np.array([[3.2, 0.1], [0.3, 0.0]])
        np.testing.assert_array_equal(match_all(a, b, 1.25), [1, 0])

    def test_a_count_that_changes_is_refused(self):
        assert match_all(np.zeros((1, 2)), np.zeros((2, 2)), 1.25) is None

    def test_a_pair_past_the_gate_is_refused(self):
        assert match_all(np.array([[0.0, 0.0]]), np.array([[2.0, 0.0]]), 1.25) is None

    def test_two_empty_frames_match_trivially(self):
        assert len(match_all(np.zeros((0, 2)), np.zeros((0, 2)), 1.25)) == 0


def _walker(rows, n=40, speed=1.2):
    """One person walking along the world x axis past a still robot, labelled on `rows`."""
    times, poses = _times(n), np.zeros((n, 3))
    world = np.stack([speed * times, np.full(n, 3.0)], 1)
    polar = [xy_to_polar(to_sensor(world[r:r + 1], poses[r])) for r in rows]
    return times, poses, world, polar


class TestDensifyRecording:
    def test_a_walker_is_put_on_every_scan_between_annotations_where_they_were(self):
        rows = [0, 5, 10, 30, 35]
        times, poses, world, polar = _walker(rows)
        added, counts = densify_recording(times, poses, rows, {"det_wp": polar})
        assert counts == dict(intervals=3, kept=3, scans_added=12)
        assert sorted(added) == [1, 2, 3, 4, 6, 7, 8, 9, 31, 32, 33, 34]
        for row, labels in added.items():
            np.testing.assert_allclose(to_world(polar_to_xy(labels["det_wp"]), poses[row]), world[row:row + 1], atol=1e-9)

    def test_a_still_person_seen_from_a_moving_robot_stays_put_in_the_world(self):
        n, rows = 11, [0, 5, 10]
        times = _times(n)
        poses = np.stack([0.3 * times, 0.1 * times, 0.2 * times], 1)
        person = np.array([[2.0, 4.0]])
        polar = [xy_to_polar(to_sensor(person, poses[r])) for r in rows]
        added, _ = densify_recording(times, poses, rows, {"det_wp": polar})
        for row, labels in added.items():
            np.testing.assert_allclose(to_world(polar_to_xy(labels["det_wp"]), poses[row]), person, atol=1e-9)

    def test_an_interval_where_someone_appears_is_left_alone(self):
        rows = [0, 5]
        times, poses, world, polar = _walker(rows)
        polar[1] = np.concatenate([polar[1], np.array([[5.0, 0.2]])])
        added, counts = densify_recording(times, poses, rows, {"det_wp": polar})
        assert added == {} and counts == dict(intervals=1, kept=0, scans_added=0)

    def test_every_class_must_match_for_the_interval_to_count(self):
        rows = [0, 5]
        times, poses, _, polar = _walker(rows)
        added, _ = densify_recording(times, poses, rows, {"det_wp": polar, "det_wc": [np.array([[4.0, 0.0]]), np.zeros((0, 2))]})
        assert added == {}


def _fake_drow(rows, polar):
    n = 40
    return SimpleNamespace(det_id=[np.asarray([100 + r for r in rows], np.uint32)], scan_id=[np.arange(100, 100 + n, dtype=np.uint32)],
                           scan_time=[_times(n).astype(np.float32)], odoms=[np.zeros(n, dtype=[("xya", np.float32, 3)])],
                           det_wp=[list(polar)], det_wc=[[np.zeros((0, 2))] * len(rows)], det_wa=[[np.zeros((0, 2))] * len(rows)],
                           idet2iscan=[{d: r for d, r in enumerate(rows)}])


class TestDensifyDataset:
    def test_the_dataset_gains_the_interpolated_scans_in_scan_order(self):
        rows = [0, 5, 10]
        _, _, _, polar = _walker(rows)
        ds = _fake_drow(rows, polar)
        totals = densify(ds)
        assert totals == dict(intervals=2, kept=2, scans_added=8)
        assert list(ds.idet2iscan[0].values()) == list(range(11))
        np.testing.assert_array_equal(ds.det_id[0], np.arange(100, 111))
        assert len(ds.det_wp[0]) == len(ds.det_wc[0]) == len(ds.det_wa[0]) == 11

    def test_the_real_annotations_are_kept_as_they_were(self):
        rows = [0, 5]
        _, _, _, polar = _walker(rows)
        ds = _fake_drow(rows, polar)
        densify(ds)
        np.testing.assert_allclose(ds.det_wp[0][0], polar[0], atol=1e-6)
        np.testing.assert_allclose(ds.det_wp[0][5], polar[1], atol=1e-6)


class TestValidation:
    def test_leave_one_out_on_a_straight_walk_is_exact(self):
        rows = [0, 5, 10, 15]
        times, poses, _, polar = _walker(rows)
        errors, counts = leave_one_out(times, poses, rows, polar)
        assert counts == dict(triples=2, kept=2) and np.allclose(errors, 0.0, atol=1e-9)

    def test_leave_one_out_sees_a_turn(self):
        rows = [0, 5, 10]
        times, poses = _times(11), np.zeros((11, 3))
        world = np.array([[0.0, 3.0], [0.8, 3.0], [0.8, 3.8]])
        polar = [xy_to_polar(to_sensor(world[i:i + 1], poses[r])) for i, r in enumerate(rows)]
        errors, _ = leave_one_out(times, poses, rows, polar)
        assert errors[0] == pytest.approx(np.hypot(0.4, 0.4))

    def test_the_associator_is_checked_against_identities(self):
        a = (np.array([[0.0, 0.0], [3.0, 0.0]]), ["p1", "p2"])
        b = (np.array([[0.2, 0.0], [3.1, 0.0]]), ["p1", "p2"])
        c = (np.array([[0.4, 0.0], [3.2, 0.0]]), ["p2", "p1"])           # the identities swap: both links are wrong
        out = associator_accuracy([a, b, c])
        assert out["pairs"] == 2 and out["kept"] == 2 and out["links"] == 4 and out["precision"] == 0.5


class TestThePartition:
    def test_drow_offers_the_densified_partition(self):
        assert "official-densified" in train_takheliped.DROW.partitions

    def test_its_candidates_are_cached_apart_from_official_drow_s(self):
        spec = train_takheliped.DROW
        assert train_takheliped.partition_tag(spec, "official-densified") != train_takheliped.partition_tag(spec, "official")
        assert train_takheliped.partition_tag(spec, "official") == "drow"

    def test_only_the_training_split_is_densified(self):
        tree = ast.parse(inspect.getsource(train_takheliped._drow_loader))
        guarded = [n for n in ast.walk(tree) if isinstance(n, ast.If) and "train" in ast.unparse(n.test) and "densify" in ast.unparse(n)]
        assert guarded, "_drow_loader does not densify under split == 'train'"
