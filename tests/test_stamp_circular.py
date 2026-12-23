"""`stamp_circular`: a stage-2 checkpoint read round a full circle, without retraining (decided 2026-11-26).

Circular padding is adopted for full-circle scans. Sixth-Sense trains on the camera's 64-ray crop, where there is no
seam, and is then scored on the full 360-ray circle: the same weights, read with the wrap on. The wrap travels with a
stamped copy of the checkpoint, as the merge radius does, so every reader -- `score`, the candidate cache, the
latency sweep -- sees it through the checkpoint it is handed. What these tests pin: the copy wraps and keeps every
weight, the source is untouched, the copy is cached apart, and a circular network is refused on a scan that is not a
full circle.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
sys.path.insert(0, str(UTILS))
sys.path.insert(0, str(UTILS.parent / "library"))

import train_takheliped  # noqa: E402
from takheliped.detectors.takheliped import CalibrationNetwork  # noqa: E402
from train_takheliped import DATASETS, build_parser, network_shape, stamp_circular  # noqa: E402


def _checkpoint(path):
    torch.manual_seed(0)
    net = CalibrationNetwork(torch.from_numpy(DATASETS["sixth-sense"].angles()), channels=(8, 16, 32), aggregator=False, norm="position")
    args = {k: str(v) for k, v in vars(build_parser().parse_args(["step2", "--dataset", "sixth-sense", "--channels", "8", "16", "32",
                                                                    "--no-aggregator", "--norm", "position"])).items()}
    torch.save(dict(model=net.state_dict(), args=args, dataset="sixth-sense"), path)
    return net


class TestTheStamp:
    def test_the_copy_wraps_and_keeps_every_weight(self, tmp_path):
        source = tmp_path / "step2_calibration.best.pth"
        net = _checkpoint(source)
        target = stamp_circular(source)
        stamped = torch.load(target, map_location="cpu", weights_only=False)
        assert target.name == "step2_calibration.best.circular.pth"
        assert network_shape(stamped["args"])["circular"] is True
        assert all(torch.equal(stamped["model"][k], v) for k, v in net.state_dict().items())
        assert network_shape(torch.load(source, map_location="cpu", weights_only=False)["args"])["circular"] is False

    def test_the_copy_is_cached_apart_from_its_source(self, tmp_path):
        source = tmp_path / "step2_calibration.best.pth"
        _checkpoint(source)
        target = stamp_circular(source)
        spec = DATASETS["sixth-sense-circle"]
        assert train_takheliped.candidate_cache_path("test", 0, source, spec=spec) != \
            train_takheliped.candidate_cache_path("test", 0, target, spec=spec)


class TestTheGuard:
    def test_a_circular_network_is_refused_on_a_scan_that_is_not_a_full_circle(self, tmp_path, monkeypatch):
        source = tmp_path / "step2_calibration.best.pth"
        _checkpoint(source)
        target = stamp_circular(source)
        monkeypatch.setattr(train_takheliped.DatasetSpec, "load", lambda self, *a, **k: pytest.fail("loaded data before refusing"))
        with pytest.raises(SystemExit, match="circle"):
            train_takheliped.decode_split_candidates("test", 0, target, "cpu", "official", DATASETS["sixth-sense"])

    def test_on_the_full_circle_it_builds(self, tmp_path):
        source = tmp_path / "step2_calibration.best.pth"
        _checkpoint(source)
        checkpoint = torch.load(stamp_circular(source), map_location="cpu", weights_only=False)
        net = train_takheliped.calibration_network(checkpoint, DATASETS["sixth-sense-circle"].angles())
        logit, _, _ = net(torch.full((1, 360), 5.0))
        assert net.circular and logit.shape == (1, 360) and np.isfinite(logit.detach().numpy()).all()
