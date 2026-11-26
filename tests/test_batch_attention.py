"""`step2 --batch-attention`: BatchFormer's auxiliary stream at stage 2's bottleneck, in training only.

Hou, Yu and Tao (CVPR 2022) put one Transformer encoder layer across the samples of a mini-batch and run the shared
classifier on both the plain and the batch-attended features, with the targets duplicated, so the shared weights
learn from how samples relate; at test time the layer is dropped. Li2Former's batched-spatial encoder is the same
stream over the batch's cutouts. Here the tokens are every bottleneck sector of every scan in the batch, and the
decoder and head run twice. What these tests pin: the layer mixes scans, the plain stream is exactly the network's
own forward, both streams reach the shared weights, nothing of the layer is in the checkpoint, the off switch and
the refusal, and a step2 run end to end with it -- and with the other two plug-ins screened beside it, `--circular`
and `--afm` -- on synthetic JRDB-shaped scans.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import train_takheliped  # noqa: E402
from takheliped.detectors.takheliped import BatchAttention, CalibrationNetwork  # noqa: E402
from train_takheliped import JRDB, FrameSplit, build_parser, network_shape  # noqa: E402

SMALL = dict(channels=(8, 16, 32), aggregator=False, norm="position", kernel_size=5, max_range_m=10.0)


def _net(beams=64):
    torch.manual_seed(0)
    return CalibrationNetwork(torch.linspace(-math.pi / 2, math.pi / 2, beams), **SMALL)


def _scans(batch=3, beams=64, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).uniform(1.0, 9.0, (batch, beams))).float()


class TestTheLayer:
    def test_it_keeps_the_bottleneck_s_shape(self):
        x = torch.randn(3, 32, 8)
        assert BatchAttention(32).eval()(x).shape == (3, 32, 8)

    def test_one_scan_s_sectors_read_another_scan_s(self):
        layer = BatchAttention(32).eval()
        x = torch.randn(3, 32, 8, requires_grad=True)
        layer(x)[0].sum().backward()
        assert x.grad[1].abs().sum() > 0 and x.grad[2].abs().sum() > 0

    def test_a_batch_of_one_still_runs(self):
        assert BatchAttention(32).eval()(torch.randn(1, 32, 8)).shape == (1, 32, 8)

    def test_it_is_batchformer_s_layer(self):
        """Four heads, a feed-forward as wide as the model and dropout 0.5, as Hou et al. release it."""
        layer = BatchAttention(32).layer
        assert layer.self_attn.num_heads == 4 and layer.linear1.out_features == 32 and layer.dropout.p == 0.5


class TestTheTwoStreams:
    def test_the_plain_stream_is_the_network_s_own_forward(self):
        net, mix, x = _net().eval(), BatchAttention(32).eval(), _scans()
        (logit, votes, features), _ = net.two_streams(x, mix)
        expected = net(x)
        assert torch.equal(logit, expected[0]) and torch.equal(votes, expected[1]) and torch.equal(features, expected[2])

    def test_the_attended_stream_differs_and_trains_the_shared_head(self):
        net, mix, x = _net().eval(), BatchAttention(32).eval(), _scans()
        (plain, _, _), (mixed, _, _) = net.two_streams(x, mix)
        assert (plain - mixed).abs().max() > 1e-6
        mixed.sum().backward()
        assert net.head.weight.grad.abs().sum() > 0 and net.encoder[0][0].depthwise.weight.grad.abs().sum() > 0
        assert all(p.grad is not None for p in mix.parameters())

    def test_the_network_carries_none_of_it(self):
        assert not any("attention" in k or "self_attn" in k for k in _net().state_dict())


class TestTheFlag:
    def test_off_unless_asked(self):
        assert build_parser().parse_args(["step2"]).batch_attention is False

    def test_it_is_not_a_shape_key(self):
        assert network_shape({"batch_attention": "True"}) == network_shape({})

    def test_a_temporal_stage_2_is_refused_before_anything_loads(self, monkeypatch, tmp_path):
        monkeypatch.setattr(train_takheliped, "load_frames", lambda *a, **k: pytest.fail("loaded data before refusing"))
        args = build_parser().parse_args(["step2", "--batch-attention", "--temporal-span-s", "1", "--out-dir", str(tmp_path)])
        with pytest.raises(SystemExit, match="--batch-attention"):
            train_takheliped.train_calibration(args)


def _jrdb_split(frames, seed):
    """`frames` annotated JRDB-shaped scans with one person each, a few beams of return at 3 m around its bearing."""
    rng = np.random.default_rng(seed)
    angles = JRDB.angles()
    scans = rng.uniform(6.0, 9.0, (frames, len(angles))).astype(np.float32)
    polar, xy = [], []
    for f in range(frames):
        bearing = rng.uniform(-math.pi, math.pi)
        near = np.abs(np.angle(np.exp(1j * (angles - bearing)))) < 0.06
        scans[f, near] = 3.0
        polar.append(np.array([[3.0, bearing]]))
        xy.append(np.array([[3.0 * math.cos(bearing), 3.0 * math.sin(bearing)]]))
    return FrameSplit(scans, np.zeros((frames, 3), np.float32), np.zeros(frames, int), np.arange(frames), polar, xy,
                      [()] * frames, time=np.arange(frames) / JRDB.rate_hz)


class TestAStep2RunEndToEnd:
    @pytest.fixture
    def run(self, monkeypatch, tmp_path):
        splits = {name: _jrdb_split(8, seed) for seed, name in enumerate(("train", "val", "test"))}
        monkeypatch.setattr(train_takheliped, "load_frames", lambda name, mode, spec: splits[name])
        monkeypatch.setattr(train_takheliped, "detect_device", lambda: ("cpu", False))
        args = build_parser().parse_args([
            "step2", "--dataset", "jrdb", "--batch-attention", "--circular", "--afm", "--channels", "8", "16", "32",
            "--norm", "position", "--no-aggregator", "--kernel-size", "5", "--batch", "4", "--max-epochs", "1",
            "--min-epochs", "0", "--eval-every", "0.5", "--val-frames", "4", "--eval-batch", "4", "--out-dir", str(tmp_path)])
        train_takheliped.train_calibration(args)
        return tmp_path

    def test_it_trains_and_scores_the_test(self, run):
        assert 0.0 <= json.loads((run / "step2_results.json").read_text(encoding="utf-8"))["test"]["ap"] <= 1.0

    def test_the_checkpoint_is_the_plain_network_on_a_circle(self, run):
        checkpoint = torch.load(run / "step2_calibration.best.pth", map_location="cpu")
        plain = CalibrationNetwork(torch.from_numpy(JRDB.angles()), **network_shape(checkpoint["args"]))
        assert set(checkpoint["model"]) == set(plain.state_dict()) and plain.circular is True
        assert checkpoint["args"]["batch_attention"] == "True"

    def test_the_layer_is_optimised_and_resumable(self, run):
        resume = torch.load(run / "step2_resume.pth", map_location="cpu", weights_only=False)
        layer = resume["batch_attention"]
        assert any("self_attn" in k for k in layer)
        assert len(resume["optimizer"]["param_groups"][0]["params"]) == \
            sum(1 for _ in CalibrationNetwork(torch.from_numpy(JRDB.angles()), **network_shape(resume["args"])).parameters()) \
            + sum(1 for _ in BatchAttention(32).parameters())

    def test_the_adaptive_focus_history_is_resumable(self, run):
        resume = torch.load(run / "step2_resume.pth", map_location="cpu", weights_only=False)
        assert resume["afm"]["history"] > 0.0
