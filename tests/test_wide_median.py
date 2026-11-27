"""`--extra-median-deg`: more range-minus-median channels over wider windows, after stage 2's ten.

The ten-channel input's depth-centring channel takes its median over 11 degrees, which a person nearer than about 2 m
fills: over 98% of people at 0-1 m and 41% at 1-2 m read about 0 on their own beams (FROG, 2026-10-05). Each extra window
is the same channel over a wider arc, where a near person is foreground again. Off, the input and every checkpoint are
exactly what they were; on, the windows travel with the checkpoint, since they change what the stem reads.
"""
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "library", ROOT / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from takheliped.detectors.takheliped import N_BEAM_FEATURES, CalibrationNetwork, beam_features  # noqa: E402
from train_takheliped import build_parser, network_shape  # noqa: E402

ANGLES = torch.linspace(-math.pi / 2, math.pi / 2, 361)       # 0.5 deg a beam


def _object_scan(width_deg: float) -> torch.Tensor:
    """A wall at 5 m with an object at 2 m spanning `width_deg` about the centre."""
    r = torch.full((1, 361), 5.0)
    half = round(width_deg / 2 / 0.5)
    r[0, 180 - half:180 + half + 1] = 2.0
    return r


class TestTheChannels:
    def test_off_is_the_ten_channels_unchanged(self):
        r = _object_scan(15.0)
        assert torch.equal(beam_features(r, ANGLES, extra_median_deg=()), beam_features(r, ANGLES))
        assert beam_features(r, ANGLES).shape[-2] == N_BEAM_FEATURES

    def test_each_window_adds_one_channel_after_the_ten(self):
        assert beam_features(_object_scan(15.0), ANGLES, extra_median_deg=(33.0, 66.0)).shape[-2] == N_BEAM_FEATURES + 2

    def test_an_object_wider_than_11_degrees_vanishes_there_and_shows_over_33(self):
        x = beam_features(_object_scan(15.0), ANGLES, extra_median_deg=(33.0,))
        centre = 180
        assert abs(float(x[0, 1, centre])) < 1e-6                 # the 11-degree median is the object itself
        assert float(x[0, N_BEAM_FEATURES, centre]) == pytest.approx(-3.0)   # over 33 degrees the wall is the median

    def test_the_wide_channel_is_the_eleven_degree_one_at_eleven_degrees(self):
        x = beam_features(_object_scan(5.0), ANGLES, extra_median_deg=(11.0,))
        assert torch.equal(x[0, 1], x[0, N_BEAM_FEATURES])


class TestTheNetwork:
    def test_the_stem_widens_by_the_windows_and_the_forward_runs(self):
        net = CalibrationNetwork(ANGLES, extra_median_deg=(33.0, 66.0))
        assert net.stem.in_channels == N_BEAM_FEATURES + 2
        logit, votes, _ = net(_object_scan(15.0))
        assert logit.shape == (1, 361) and votes.shape == (1, 361, 2)

    def test_off_builds_the_network_every_checkpoint_was_trained_as(self):
        assert CalibrationNetwork(ANGLES).stem.in_channels == N_BEAM_FEATURES

    def test_it_is_refused_on_lfe_s_input_which_has_no_median_channel(self):
        with pytest.raises(ValueError, match="extra_median_deg"):
            CalibrationNetwork(ANGLES, input_features="lfe", extra_median_deg=(33.0,))

    def test_a_full_circle_wraps_the_wide_median_too(self):
        angles = torch.linspace(-math.pi, math.pi, 720 + 1)[:-1]
        r = torch.full((1, 720), 5.0)
        r[0, :10] = 2.0
        r[0, -10:] = 2.0                                          # one object across the seam
        line = beam_features(r, angles, extra_median_deg=(33.0,))
        circle = beam_features(r, angles, extra_median_deg=(33.0,), circular=True)
        assert float(circle[0, N_BEAM_FEATURES, 0]) == pytest.approx(-3.0)
        assert not torch.equal(line[0, N_BEAM_FEATURES], circle[0, N_BEAM_FEATURES])


class TestTheCheckpoint:
    def test_the_flag_parses_and_the_windows_travel_with_the_checkpoint(self):
        args = build_parser().parse_args(["step2", "--extra-median-deg", "33", "66", "132"])
        assert args.extra_median_deg == [33.0, 66.0, 132.0]
        stored = {k: str(v) for k, v in vars(args).items()}
        assert network_shape(stored)["extra_median_deg"] == (33.0, 66.0, 132.0)

    def test_a_checkpoint_written_before_it_reads_none(self):
        assert network_shape({})["extra_median_deg"] == ()
        assert build_parser().parse_args(["step2"]).extra_median_deg == []
        assert network_shape({"extra_median_deg": "[]"})["extra_median_deg"] == ()
