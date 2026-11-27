"""`step2 --near-oversample W --near-m R`: stage 2's training scans drawn W times as often when they hold a person within R.

The data-starvation control for the near range: JRDB trains on 2.1% of its labels under 1.5 m, where TAKHeLiPeD trails
the cutout. An epoch keeps its length and its batches their size -- `len(annotated)` draws with replacement, weighted --
so only what is drawn changes; off, the epoch is the permutation every run on file trained on, draw for draw.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "library", ROOT / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from train_takheliped import build_parser, epoch_order, near_weights  # noqa: E402


def test_off_is_the_permutation_every_run_trained_on():
    a, b = np.random.default_rng(7), np.random.default_rng(7)
    assert np.array_equal(epoch_order(a, 50, None), b.permutation(50))


def test_a_scan_with_a_person_within_the_distance_weighs_more():
    people = [np.array([[0.8, 0.1]]), np.array([[3.0, 0.0]]), np.zeros((0, 2)), np.array([[4.0, 0.2], [1.2, -0.3]])]
    assert near_weights(people, near_m=1.5, weight=4.0).tolist() == [4.0, 1.0, 1.0, 4.0]


def test_the_weighted_epoch_keeps_its_length_and_draws_near_scans_as_often_as_weighted():
    weights = np.array([4.0] + [1.0] * 9)
    order = np.concatenate([epoch_order(np.random.default_rng(s), 10, weights) for s in range(400)])
    assert len(epoch_order(np.random.default_rng(0), 10, weights)) == 10
    share = np.mean(order == 0)
    assert abs(share - 4 / 13) < 0.02


def test_the_flags_parse_and_are_off_by_default():
    assert build_parser().parse_args(["step2"]).near_oversample == 1.0
    args = build_parser().parse_args(["step2", "--near-oversample", "4", "--near-m", "1.5"])
    assert args.near_oversample == 4.0 and args.near_m == 1.5
