"""`step2 --enclose`: an open training scan enclosed by a synthetic room, the labelled objects left as recorded.

The design is `docs/ARCHITECTURE.md` section 4.1's wall augmentations. What these tests pin: the room's wall distance along each bearing,
that no beam ever gets longer, that every beam on a labelled person, wheelchair or walker keeps its recorded range
(the room grows until its wall stands behind them), that the same seed draws the same room, and that the flag is off
by default so every run on file trains as it did.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from train_takheliped import ENCLOSE_CORRIDOR_WALL_M, ENCLOSE_PROTECT_M, build_parser, enclose, room_distances  # noqa: E402


class TestTheRoomsWalls:
    def test_a_square_seen_from_its_centre(self):
        angles = np.array([0.0, np.pi / 2, np.pi / 4])
        np.testing.assert_allclose(room_distances(angles, np.zeros(2), 0.0, (2.0, 2.0)), [2.0, 2.0, 2.0 * np.sqrt(2.0)])

    def test_a_room_whose_centre_is_off_the_sensor(self):
        angles = np.array([0.0, np.pi])
        np.testing.assert_allclose(room_distances(angles, np.array([1.0, 0.0]), 0.0, (2.0, 2.0)), [3.0, 1.0])

    def test_the_heading_turns_the_room(self):
        np.testing.assert_allclose(room_distances(np.array([0.0]), np.zeros(2), np.pi / 4, (2.0, 2.0)), [2.0 * np.sqrt(2.0)])

    def test_a_corridor_is_a_long_narrow_room(self):
        angles = np.array([0.0, np.pi / 2])
        np.testing.assert_allclose(room_distances(angles, np.zeros(2), 0.0, (4.0, 1.0)), [4.0, 1.0])


def _scene():
    """A 180-degree scan of a far background, one person at 3 m and one wheelchair at 5 m, as polar (range, bearing)."""
    angles = np.linspace(-np.pi / 2, np.pi / 2, 361)
    scan = np.full(361, 20.0)
    people = np.array([[3.0, 0.3]])
    others = (np.array([[5.0, -0.6]]), np.zeros((0, 2)))
    for r, phi in np.concatenate([people, others[0]]):
        scan[np.abs(angles - phi) < 0.2 / r] = r - 0.1     # the object's near side, 0.4 m of arc wide
    return scan, people, others, angles


def _on_objects(scan, people, others, angles):
    objects = np.concatenate([people, *others])
    bx, by = scan * np.cos(angles), scan * np.sin(angles)
    ox, oy = objects[:, 0] * np.cos(objects[:, 1]), objects[:, 0] * np.sin(objects[:, 1])
    return (np.hypot(bx[:, None] - ox, by[:, None] - oy) <= ENCLOSE_PROTECT_M).any(axis=1)


class TestEnclosingAScan:
    @pytest.mark.parametrize("seed", range(40))
    def test_no_beam_ever_gets_longer(self, seed):
        scan, people, others, angles = _scene()
        out = enclose(scan, people, others, angles, np.random.default_rng(seed))
        assert np.all(out <= scan + 1e-9)

    @pytest.mark.parametrize("seed", range(40))
    def test_every_beam_on_a_labelled_object_keeps_its_recorded_range(self, seed):
        scan, people, others, angles = _scene()
        out = enclose(scan, people, others, angles, np.random.default_rng(seed))
        on = _on_objects(scan, people, others, angles)
        assert on.sum() > 10, "the scene puts no beams on its objects, so the test checks nothing"
        np.testing.assert_array_equal(out[on], scan[on])

    def test_the_far_background_is_walled_in(self):
        scan, people, others, angles = _scene()
        outs = [enclose(scan, people, others, angles, np.random.default_rng(s)) for s in range(20)]
        far = ~_on_objects(scan, people, others, angles)
        assert all(np.median(o[far]) < 15.0 for o in outs), "a room of 1-4 m half-extents left the background open"

    def test_a_scan_with_nobody_in_it_is_enclosed_too(self):
        scan, _, _, angles = _scene()
        out = enclose(np.full_like(scan, 20.0), np.zeros((0, 2)), (), angles, np.random.default_rng(0))
        assert np.all(out < 20.0)

    def test_the_same_seed_draws_the_same_room(self):
        scan, people, others, angles = _scene()
        a = enclose(scan, people, others, angles, np.random.default_rng(7))
        b = enclose(scan, people, others, angles, np.random.default_rng(7))
        np.testing.assert_array_equal(a, b)

    def test_it_returns_the_scans_own_dtype(self):
        scan, people, others, angles = _scene()
        assert enclose(scan.astype(np.float32), people, others, angles, np.random.default_rng(0)).dtype == np.float32


def test_off_by_default_so_every_run_on_file_trains_as_it_did():
    args = build_parser().parse_args(["step2"])
    assert args.enclose == 0.0
    assert build_parser().parse_args(["step2", "--enclose", "0.5"]).enclose == 0.5


class TestACorridor:
    """`--enclose-shape corridor`: two walls 0.7-2 m either side of the sensor, open along the axis."""

    @pytest.mark.parametrize("seed", range(20))
    def test_its_walls_are_near_and_its_axis_is_open(self, seed):
        _, _, _, angles = _scene()
        out = enclose(np.full(361, 30.0), np.zeros((0, 2)), (), angles, np.random.default_rng(seed), "corridor")
        assert ENCLOSE_CORRIDOR_WALL_M[0] - 0.05 < out.min() < ENCLOSE_CORRIDOR_WALL_M[1] + 0.05
        assert out.max() > 9.0

    @pytest.mark.parametrize("seed", range(20))
    def test_every_beam_on_a_labelled_object_keeps_its_range_in_a_corridor_too(self, seed):
        scan, people, others, angles = _scene()
        out = enclose(scan, people, others, angles, np.random.default_rng(seed), "corridor")
        on = _on_objects(scan, people, others, angles)
        np.testing.assert_array_equal(out[on], scan[on])
        assert np.all(out <= scan + 1e-9)


def test_the_room_is_the_default_shape():
    assert build_parser().parse_args(["step2"]).enclose_shape == "room"
