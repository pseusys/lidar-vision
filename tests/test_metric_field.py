"""`step2 --field-m`: stage 2's receptive field sized in metres rather than in beams.

Every spatial layer is, at each position, its whole kernel or its centre tap alone, by the field already spent there
counted in metres at that position's range (range-gated kernels), so the field is about the same width at every range
and on every beam grid, up to one layer's grain and the strided down-convolutions' own footprint of about fifteen
beams. What these tests pin: the field measured by gradient at near, middle and far range against the beam-counted
kernel's, the same width on a 0.25- and a 0.5-degree grid, weights that fit either network, the order the field is
spent in, the coarse levels keyed on the nearer beam, the refusals, and the off switch.
"""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from takheliped.detectors.takheliped import CalibrationNetwork, field_gates, level_ranges  # noqa: E402
from train_takheliped import build_parser, network_shape  # noqa: E402


def _angles(beams, spacing_deg):
    half = math.radians(spacing_deg) * (beams - 1) / 2
    return torch.linspace(-half, half, beams)


def _net(field_m, beams=256, spacing_deg=0.5, seed=0, **kw):
    torch.manual_seed(seed)
    shape = dict(channels=(8, 16, 32), blocks=(2, 2, 2), bottleneck_blocks=2, kernel_size=5, max_range_m=30.0,
                 aggregator=False, norm="position")
    return CalibrationNetwork(_angles(beams, spacing_deg), field_m=field_m, **{**shape, **kw}).eval()


def _width_m(net, range_m, beams=256, spacing_deg=0.5):
    """The span of beams whose stage-1 features move the centre beam's logit, as metres across the line of sight."""
    store = {}

    def leaf(module, inputs, output):
        store["x"] = output.detach().requires_grad_(True)
        return store["x"]

    hook = net.stem.register_forward_hook(leaf)
    logit, _, _ = net(torch.full((1, beams), float(range_m)))
    hook.remove()
    logit[0, beams // 2].backward()
    moved = torch.nonzero(store["x"].grad[0].abs().sum(0) > 0).flatten()
    span = int(moved.max() - moved.min() + 1)
    return 2 * range_m * math.tan(span * math.radians(spacing_deg) / 2)


class TestTheFieldIsSizedInMetres:
    @pytest.mark.parametrize("range_m", [3.0, 7.0])
    def test_the_field_stays_near_its_width_where_the_beam_kernel_grows_with_range(self, range_m):
        metric, beams = _width_m(_net(1.0), range_m), _width_m(_net(0.0), range_m)
        assert metric < 2.0, f"a 1 m field read {metric:.2f} m at {range_m} m"
        assert beams > 3 * metric, f"the beam-counted kernel read only {beams:.2f} m"

    def test_at_close_range_the_field_widens_in_beams_to_keep_its_metres(self):
        assert 0.6 < _width_m(_net(1.0), 1.0) < 1.6

    def test_a_wider_field_reads_wider(self):
        assert _width_m(_net(2.0), 3.0) > _width_m(_net(1.0), 3.0) + 0.5

    def test_the_same_field_on_a_finer_grid_reads_the_same_metres(self):
        coarse = _width_m(_net(1.0, beams=256, spacing_deg=0.5), 3.0, 256, 0.5)
        fine = _width_m(_net(1.0, beams=512, spacing_deg=0.25), 3.0, 512, 0.25)
        assert abs(coarse - fine) < 0.4


class TestItsShape:
    def test_its_weights_fit_the_beam_counted_network_one_for_one(self):
        metric, beams = _net(1.0).state_dict(), _net(0.0).state_dict()
        assert {k: v.shape for k, v in metric.items()} == {k: v.shape for k, v in beams.items()}

    def test_the_field_is_spent_finest_level_first_and_adds_up_to_the_beam_field(self):
        gates = field_gates(0.01, 1.0, 5, (2, 2, 2), 2)
        order = [g for part in ("encoder/0", "decoder/0", "encoder/1", "decoder/1", "encoder/2", "decoder/2", "context", "bottleneck")
                 for g in gates[part]]
        spent = [g[1] for g in order]
        assert spent == sorted(spent) and spent[0] == 0.0
        assert [g[2] for g in gates["encoder/0"]] == [4.0, 4.0] and gates["context"][0][2] == 16.0
        assert order[-1][1] + order[-1][2] == 164.0

    def test_a_coarse_level_stands_for_the_nearer_of_its_beams(self):
        levels = level_ranges(torch.tensor([[5.0, 2.0, 8.0, 1.0]]), 3)
        assert levels[1].tolist() == [[2.0, 1.0]] and levels[2].tolist() == [[1.0]]

    @pytest.mark.parametrize("kw", [dict(norm="scan"), dict(aggregator=True), dict(block="residual")])
    def test_it_refuses_a_network_whose_field_is_not_its_kernels(self, kw):
        with pytest.raises(ValueError):
            _net(1.0, **kw)

    def test_off_it_is_the_network_every_checkpoint_trained(self):
        ranges = torch.rand(2, 256) * 10 + 0.5
        torch.manual_seed(0)
        default = CalibrationNetwork(_angles(256, 0.5), channels=(8, 16, 32), aggregator=False, norm="position").eval()
        torch.manual_seed(0)
        off = CalibrationNetwork(_angles(256, 0.5), channels=(8, 16, 32), aggregator=False, norm="position", field_m=0.0).eval()
        assert torch.equal(default(ranges)[0], off(ranges)[0])


def test_the_flag_reaches_the_network_and_its_checkpoint():
    assert build_parser().parse_args(["step2"]).field_m == 0.0
    assert network_shape({"field_m": "1.5"})["field_m"] == 1.5
    assert network_shape({})["field_m"] == 0.0
