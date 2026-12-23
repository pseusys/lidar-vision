"""
DROW's vote grid (`votes_to_detections`): per-beam votes -> detections.

These exist because a real, silent bug was found here (2026-09-15): two neighbouring grid cells whose blurred votes tie exactly are
both local maxima, every vote goes to the nearer one, and the other became a detection averaged over no votes -- NaN position and
NaN probability. A NaN detection passes every distance gate (NaN comparisons are False), so `_prec_rec_2d` could count it as a
true positive, and it crashed step 3a's candidate matching.

CPU-only: no model loading, no dataset files on disk, no GPU.
"""
import numpy as np
import pytest

from takheliped.utils.drow_utils import VOTE_REACH_M, votes_to_detections

# `utils/train_takheliped.py`'s VOTE_DECODING
SETTINGS = dict(blur_sigma=2.0, blur_win=11, bin_size=0.1, vote_collect_radius=0.5, min_thresh=1e-3)

# Found by a random search: the blurred grid ties at bins (142, 105) and (143, 104), and the only vote near them is nearer the second.
TIED_X = np.array([-0.8575, -1.3792, -1.0528, -0.7165, -1.5498, -0.3678, -0.332, -0.4872])
TIED_Y = np.array([5.8933, 5.9216, 6.2022, 5.4168, 4.8366, 5.3797, 6.5449, 6.612])


def _decode(x, y, prob):
    probas = np.zeros((1, len(x), 4), np.float32)
    probas[0, :, 3] = prob
    return votes_to_detections(x[None], y[None], probas, **SETTINGS)[0]


class TestTiedMaxima:

    def test_every_detection_is_finite(self):
        for x, y, probs in _decode(TIED_X, TIED_Y, 0.5):
            assert np.isfinite(x) and np.isfinite(y) and np.isfinite(probs).all()

    def test_only_the_peak_without_votes_is_dropped(self):
        found = sorted((round(float(x), 3), round(float(y), 3)) for x, y, _ in _decode(TIED_X, TIED_Y, 0.5))
        assert found == [(-1.55, 4.837), (-1.216, 6.062), (-0.858, 5.893), (-0.542, 5.398), (-0.487, 6.612), (-0.332, 6.545)]


def _cluster(x, y, n=5, spread=0.02):
    """`n` votes within `spread` metres of (x, y), deterministic."""
    offsets = np.linspace(-spread, spread, n)
    return x + offsets, y + offsets[::-1]


def _decode_grid(x, y, prob=0.6):
    probas = np.zeros((1, len(x), 4), np.float32)
    probas[0, :, 3] = prob
    detections, grids = votes_to_detections(x[None], y[None], probas, retgrid=True, **SETTINGS)
    return detections[0], grids[0]


class TestTheGridCoversTheScan:
    """The grid used to stop at x in [-15, 15) and y in [-5, 15) m, DROW's forward-facing scan, and drop every vote
    outside: on JRDB's full circle that hid 13% of the test's people, most of them more than 5 m behind the robot
    (2026-12-23). It now grows, frame by frame and on the same lattice, to every vote within `VOTE_REACH_M`."""

    def test_a_person_behind_the_robot_is_found(self):
        detections, _ = _decode_grid(*_cluster(0.5, -8.0))

        assert len(detections) == 1
        assert abs(detections[0][0] - 0.5) < 1e-6 and abs(detections[0][1] + 8.0) < 1e-6

    @pytest.mark.parametrize("x", [-18.0, 18.0])
    def test_a_person_past_either_side_of_the_old_box_is_found(self, x):
        detections, _ = _decode_grid(*_cluster(x, 3.0))

        assert len(detections) == 1 and abs(detections[0][0] - x) < 1e-6

    def test_a_frame_inside_the_old_box_keeps_the_old_grid(self):
        """The same grid means the same blur and the same maxima: such a frame decodes exactly as it always did."""
        _, grid = _decode_grid(*_cluster(1.0, 3.0))

        assert grid.shape == (300, 200, 4)

    def test_a_far_vote_leaves_a_near_detection_exactly_where_it_was(self):
        near_x, near_y = _cluster(1.0, 3.0)
        alone, _ = _decode_grid(near_x, near_y)
        far_x, far_y = _cluster(0.0, -12.0)
        both, _ = _decode_grid(np.concatenate([near_x, far_x]), np.concatenate([near_y, far_y]))

        near = [d for d in both if d[1] > 0]
        assert len(both) == 2 and len(near) == 1
        assert near[0][0] == alone[0][0] and near[0][1] == alone[0][1]

    def test_a_vote_beyond_the_reach_is_dropped_and_does_not_grow_the_grid(self):
        x, y = _cluster(0.0, -(VOTE_REACH_M + 10.0))
        detections, grid = _decode_grid(x, y)

        assert detections == []
        assert grid.shape == (300, 200, 4)

    def test_the_grid_grows_no_further_than_its_votes(self):
        _, grid = _decode_grid(*_cluster(0.0, -8.0))

        assert grid.shape[0] == 300 and 230 <= grid.shape[1] <= 240      # 3 m more behind, nothing to the sides


class TestOrdinaryVotes:

    def test_a_tight_cluster_decodes_to_its_mean_with_its_mean_probability(self):
        x, y = np.array([1.0, 1.02, 0.98]), np.array([3.0, 3.01, 2.99])
        detections = _decode(x, y, np.array([0.4, 0.6, 0.8]))
        assert len(detections) == 1
        dx, dy, probs = detections[0]
        assert abs(dx - 1.0) < 1e-6 and abs(dy - 3.0) < 1e-6
        assert abs(probs[3] - 0.6) < 1e-6
