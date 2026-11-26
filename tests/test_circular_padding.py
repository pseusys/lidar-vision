"""`step2 --circular`: stage 2 reads a full-circle scan as a circle.

A full-circle laser's first and last beams look in neighbouring directions, but the network reads the beam axis as a
line: stage 1 replicates the end beams for its median and neighbour features, the U-Net pads its beam count out by
replicating them, and every spatial convolution pads with zeros. A person standing at the seam behind the robot is
then cut in two. `--circular` wraps all three, so the network is the same function of every direction around it.
Off by default and refused on a scan that is not a full circle; it changes no weight, only the arithmetic at the seam,
so it travels with the checkpoint as a shape key. What these tests pin: equivariance to a turn of the sensor (exact
where the U-Net's halvings divide the beam count), the seam carrying information, the wrapped pad, the off switch,
the refusals and the flag's round trip.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import train_takheliped  # noqa: E402
from takheliped.detectors.takheliped import CalibrationNetwork, beam_features, pad_beams_to  # noqa: E402
from train_takheliped import build_parser, network_shape  # noqa: E402

SMALL = dict(channels=(8, 16, 32), aggregator=False, norm="position", kernel_size=5, max_range_m=10.0)


def _circle(beams):
    """A full circle with no direction repeated."""
    return torch.linspace(-math.pi, math.pi - 2 * math.pi / beams, beams)


def _net(circular, beams=64, **kw):
    torch.manual_seed(0)
    return CalibrationNetwork(_circle(beams), circular=circular, **{**SMALL, **kw}).eval()


def _scans(beams=64, batch=2, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).uniform(1.0, 9.0, (batch, beams))).float()


class TestTheCircleIsRead:
    @pytest.mark.parametrize("turn", [8, 24, -16])
    def test_turning_the_sensor_turns_every_output_with_it(self, turn):
        """A turn by a multiple of the U-Net's divisor keeps every halving's pairs, so the network is exactly
        equivariant: the scan rolled is the logits and votes rolled."""
        net, x = _net(True), _scans()
        logit, votes, _ = net(x)
        turned_logit, turned_votes, _ = net(torch.roll(x, turn, dims=-1))
        torch.testing.assert_close(turned_logit, torch.roll(logit, turn, dims=-1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(turned_votes, torch.roll(votes, turn, dims=1), atol=1e-5, rtol=1e-5)

    def test_a_line_is_not_equivariant_which_is_what_the_flag_changes(self):
        net, x = _net(False), _scans()
        logit, _, _ = net(x)
        turned, _, _ = net(torch.roll(x, 8, dims=-1))
        assert (turned - torch.roll(logit, 8, dims=-1)).abs().max() > 1e-3

    @pytest.mark.parametrize("circular", [True, False])
    def test_the_first_beam_reads_the_last_only_on_a_circle(self, circular):
        """On 512 beams, wider than the U-Net's receptive field (about 170 beams at kernel 5), so on a line the two
        ends are out of each other's reach and only the wrap can join them."""
        net = _net(circular, beams=512)
        x = _scans(batch=1, beams=512).requires_grad_(True)
        logit, _, _ = net(x)
        logit[0, 0].backward()
        reached = bool(x.grad[0, -1].abs() > 0)
        assert reached is circular

    def test_stage_1_wraps_its_neighbours_and_its_median(self):
        """Stage 1's features of the first beam, read off the circle, are those of a beam in the middle of the
        same scan turned so that it sits there."""
        angles, x = _circle(64), _scans(batch=1)
        turned = torch.roll(x, 32, dims=-1)
        wrapped = beam_features(x, angles, 10.0, circular=True)
        middle = beam_features(turned, angles, 10.0, circular=True)
        torch.testing.assert_close(wrapped[..., 0], middle[..., 32], atol=1e-5, rtol=1e-5)

    def test_off_the_circle_stage_1_is_bit_identical_to_what_every_checkpoint_read(self):
        angles, x = _circle(64), _scans()
        assert torch.equal(beam_features(x, angles, 10.0, circular=False), beam_features(x, angles, 10.0))


class TestThePad:
    def test_a_count_the_halvings_do_not_divide_is_padded_from_the_other_end(self):
        x = torch.arange(10.0).view(1, 10)
        assert pad_beams_to(x, 13, circular=True).tolist() == [[9.0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1]]

    def test_without_the_flag_the_pad_still_replicates(self):
        x = torch.arange(10.0).view(1, 10)
        assert pad_beams_to(x, 13).tolist() == [[0.0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9]]

    def test_jrdb_s_beam_count_runs_on_a_circle(self):
        logit, votes, _ = _net(True, beams=1091)(_scans(beams=1091))
        assert logit.shape == (2, 1091) and votes.shape == (2, 1091, 2)


class TestItsShape:
    def test_it_changes_no_weight(self):
        on, off = _net(True).state_dict(), _net(False).state_dict()
        assert {k: v.shape for k, v in on.items()} == {k: v.shape for k, v in off.items()}

    def test_every_padded_convolution_wraps_on_a_circle_and_none_does_off_it(self):
        def modes(net):
            return {m.padding_mode for m in net.modules() if isinstance(m, torch.nn.Conv1d) and m.padding[0] > 0}
        assert modes(_net(True)) == {"circular"} and modes(_net(False)) == {"zeros"}

    def test_the_windows_that_clamp_at_the_ends_are_refused(self):
        with pytest.raises(ValueError, match="circular"):
            _net(True, gather_width_m=1.0)
        with pytest.raises(ValueError, match="circular"):
            _net(True, local_level=True)


class TestTheFlag:
    def test_off_unless_asked(self):
        assert build_parser().parse_args(["step2"]).circular is False

    def test_it_travels_with_the_checkpoint_and_an_older_one_reads_as_a_line(self):
        assert network_shape({"circular": "True"})["circular"] is True
        assert network_shape({})["circular"] is False

    @pytest.mark.parametrize("dataset", ["frog", "drow"])
    def test_a_scan_that_is_not_a_full_circle_is_refused_before_anything_loads(self, dataset, monkeypatch, tmp_path):
        monkeypatch.setattr(train_takheliped, "load_frames", lambda *a, **k: pytest.fail("loaded data before refusing"))
        args = build_parser().parse_args(["step2", "--dataset", dataset, "--circular", "--out-dir", str(tmp_path)])
        with pytest.raises(SystemExit, match="--circular"):
            train_takheliped.train_calibration(args)
