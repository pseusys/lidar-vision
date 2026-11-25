"""`utils/merge_radius_sweep.py`: the merge radius chosen on val, per class, then the radius across classes.

The rules it must keep: the default wins every tie, so a flat curve never moves the decoder; a class with nothing
annotated keeps the default; and the choice is made on the split it is given, which the script makes val.
"""
import math
import sys
from pathlib import Path

import numpy as np

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from merge_radius_sweep import choose_best, sweep  # noqa: E402
from train_takheliped import NMS_DIST_M, DecodeSettings  # noqa: E402

N_BEAMS = 450
ANGLES = np.linspace(-np.radians(112.25), np.radians(112.25), N_BEAMS)


class TestChooseBest:
    def test_the_best_value_wins(self):
        assert choose_best({0.3: 0.75, 0.5: 0.72, 0.6: 0.70}, NMS_DIST_M) == 0.3

    def test_a_tie_keeps_the_default(self):
        assert choose_best({0.3: 0.72, 0.5: 0.72, 0.6: 0.72}, NMS_DIST_M) == NMS_DIST_M

    def test_a_class_with_nothing_to_score_keeps_the_default(self):
        assert choose_best({0.3: math.nan, 0.5: math.nan}, NMS_DIST_M) == NMS_DIST_M


def pair_frame(rng, gap_m):
    """Two people `gap_m` apart at 3 m, each with its own beams voting for it, and nothing of any other class."""
    scan = np.full(N_BEAMS, 8.0)
    probs, votes, people = np.zeros((N_BEAMS, 2)), np.zeros((N_BEAMS, 2)), []
    for k, x in enumerate((-gap_m / 2, gap_m / 2)):
        beams = np.arange(200 + 12 * k, 206 + 12 * k)
        r, phi = np.hypot(x, 3.0), np.arctan2(-x, 3.0)
        votes[beams, 0] = r * np.sin(phi - ANGLES[beams])
        votes[beams, 1] = r * np.cos(phi - ANGLES[beams]) - scan[beams]
        probs[beams, 0] = 0.5 + 0.4 * rng.random(len(beams))
        people.append((x, 3.0))
    return (scan, probs, votes), [np.array(people), np.zeros((0, 2))]


class TestApply:
    """`--apply`: stamp settings chosen on another seed's val without sweeping, so every seed of the frozen recipe decodes
    alike -- the radius is part of the recipe once chosen, not re-chosen per seed."""

    def test_it_stamps_every_named_checkpoint_and_reads_no_data(self, tmp_path):
        import json
        import torch
        from merge_radius_sweep import main
        from train_takheliped import decode_settings
        paths = []
        for run in ("full", "fold0", "fold1"):
            (tmp_path / run).mkdir()
            paths.append(tmp_path / run / "step2_calibration.best.pth")
            torch.save(dict(model={}, args={"head": "binary"}), paths[-1])
        out = tmp_path / "applied.json"
        assert main(["--stage2", str(paths[0]), "--stamp", *map(str, paths[1:]), "--apply", "0.7", "--out", str(out)]) == 0
        stamped = json.loads(out.read_text(encoding="utf-8"))["stamped"]
        assert len(stamped) == 3
        for path in stamped:
            assert decode_settings(torch.load(path, weights_only=False)["args"]) == DecodeSettings((0.7,), 0.0)


class TestSweep:
    def test_people_closer_than_the_default_radius_choose_a_smaller_one(self):
        rng = np.random.default_rng(0)
        frames, labels = zip(*(pair_frame(rng, 0.42) for _ in range(20)), strict=True)
        chosen, per_radius, per_cross = sweep(frames, labels, ANGLES, radii=(0.3, 0.4, 0.5, 0.6), cross=(0.0, 0.3))
        assert chosen.radius(0) < NMS_DIST_M
        assert per_radius[0][chosen.radius(0)] > per_radius[0][NMS_DIST_M]

    def test_a_class_nobody_annotated_keeps_the_default_and_nothing_crosses_without_a_gain(self):
        rng = np.random.default_rng(1)
        frames, labels = zip(*(pair_frame(rng, 1.5) for _ in range(10)), strict=True)
        chosen, _, per_cross = sweep(frames, labels, ANGLES, radii=(0.3, 0.5, 0.7), cross=(0.0, 0.3))
        assert chosen.radius(1) == NMS_DIST_M and chosen.cross_class_m == 0.0
        assert set(per_cross) == {0.0, 0.3}

    def test_well_separated_people_leave_the_decoder_as_it_is(self):
        rng = np.random.default_rng(2)
        frames, labels = zip(*(pair_frame(rng, 1.5) for _ in range(10)), strict=True)
        chosen, _, _ = sweep(frames, labels, ANGLES, radii=(0.3, 0.5, 0.7), cross=(0.0, 0.3))
        assert chosen == DecodeSettings((NMS_DIST_M, NMS_DIST_M), 0.0) and chosen.is_default
