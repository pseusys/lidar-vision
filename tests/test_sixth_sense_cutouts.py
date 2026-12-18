"""The third parties' cutout detectors on Sixth-Sense: `train.py` trains them on the camera's 64-ray crop, every split
of the partition, and `evaluate.py` scores them on the test recording's full circle against OptiTrack -- the way
TAKHeLiPeD's Sixth-Sense row is read. On synthetic recordings shaped like the real ones (`test_sixth_sense_dataset`).
"""
import functools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import evaluate  # noqa: E402
import train  # noqa: E402
from takheliped.datasets import sixth_sense_dataset  # noqa: E402
from takheliped.datasets.sixth_sense_dataset import RAY_ANGLES, crop_angles  # noqa: E402
from test_sixth_sense_dataset import recordings  # noqa: E402,F401


@pytest.fixture
def synthetic(monkeypatch, recordings):  # noqa: F811
    """Every Sixth-Sense dataset `train.py` and `evaluate.py` build reads the synthetic recordings."""
    monkeypatch.setattr(sixth_sense_dataset, "SixthSense_Dataset",
                        functools.partial(sixth_sense_dataset.SixthSense_Dataset, recordings))
    return recordings


class TestTrainPyReadsTheCrop:
    def test_it_takes_sixth_sense_and_its_partitions(self):
        args = train.build_parser().parse_args(["--dataset", "sixth-sense", "--frog-mode", "official-stall-unscored"])
        assert (args.dataset, args.frog_mode) == ("sixth-sense", "official-stall-unscored")

    def test_train_and_val_are_the_crop_on_its_own_grid(self, synthetic):
        train_ds, val_ds, cfg = train._setup_datasets(train._default_args(dataset="sixth-sense", time_frame=1))
        assert train_ds.scans[0].shape == (30, 64) and val_ds.scans[0].shape == (30, 64)
        assert cfg.name == "sixth-sense" and train_ds.time_frame == 1
        np.testing.assert_allclose(cfg.angles_fn(64), crop_angles())
        assert (cfg.fov_min, cfg.fov_max) == pytest.approx((crop_angles()[0], crop_angles()[-1]))
        assert cfg.laser_inc == pytest.approx(math.radians(1.0))


class TestEvaluatePyReadsTheCircle:
    def _args(self, **kw):
        return SimpleNamespace(**{"dataset": "sixth-sense-circle", "split": "test", "frog_mode": "official", **kw})

    def test_it_takes_the_circle_and_the_crop(self):
        for dataset in ("sixth-sense-circle", "sixth-sense"):
            args = evaluate.build_parser().parse_args(["--dataset", dataset, "--frog-mode", "official-stall-unscored"])
            assert (args.dataset, args.frog_mode) == (dataset, "official-stall-unscored")

    def test_the_test_is_the_full_circle_against_optitrack(self, synthetic):
        ds, cfg = evaluate._load_dataset(self._args())
        assert ds.scans[0].shape == (30, 360) and cfg.name == "sixth-sense-circle"
        assert all(len(p) == 2 for p in ds.det_wp[0])                     # OptiTrack's two, round the circle
        np.testing.assert_allclose(cfg.angles_fn(360), RAY_ANGLES)
        assert cfg.laser_inc == pytest.approx(math.radians(1.0))

    def test_the_crop_is_read_too(self, synthetic):
        ds, cfg = evaluate._load_dataset(self._args(dataset="sixth-sense"))
        assert ds.scans[0].shape == (30, 64) and cfg.name == "sixth-sense"


class TestACutoutTrainedOnTheCropScoresTheCircle:
    def test_one_epoch_of_drow3_scores_the_full_circle(self, synthetic, tmp_path):
        out = tmp_path / "drow3.pth"
        args = train._default_args(detector="drow", dataset="sixth-sense", time_frame=1, epochs=1, patience=0,
                                   batch_size=8, lr_schedule="none", frame_cache=False, force_cpu=True, out=out,
                                   train_probe=False, auc_every=0, person_only=True)
        train.train_model(args)
        assert out.exists()
        net = train._build_model(args)
        train.load_checkpoint(out, net)
        ds, cfg = evaluate._load_dataset(SimpleNamespace(dataset="sixth-sense-circle", split="test", frog_mode="official"))
        aucs = train.evaluate_auc(net, ds, cfg, device="cpu", batch_size=8)
        assert 0.0 <= aucs["wp"] <= 1.0


class TestTheQueuesScoringCommand:
    """The queue's own path: `evaluate.py`'s command line on weights from one epoch on the crop, and the file it writes
    read back. A scoring error there is printed and passed over, so the detector's entry in the file is the check."""

    @pytest.mark.parametrize("detector, time_frame, flags", [
        ("drow", 1, ()),
        ("drspaam", 10, ("--eval-time-frame", "10")),
        ("drspaam", 10, ("--eval-time-frame", "10", "--stream")),
    ], ids=["drow3", "drspaam-windowed", "drspaam-streaming"])
    def test_one_epoch_on_the_crop_scores_the_full_circle(self, synthetic, tmp_path, monkeypatch, detector, time_frame,
                                                           flags):
        weights = tmp_path / f"{detector}.pth"
        train.train_model(train._default_args(detector=detector, dataset="sixth-sense", time_frame=time_frame, epochs=1,
                                              patience=0, batch_size=8, lr_schedule="none", frame_cache=False,
                                              force_cpu=True, out=weights, train_probe=False, auc_every=0,
                                              person_only=True))
        out = tmp_path / "scored.json"
        monkeypatch.setattr(sys, "argv", ["evaluate.py", "--dataset", "sixth-sense-circle", "--split", "test",
                                          "--frog-mode", "official", f"--{detector}", str(weights), *flags,
                                          "--no-bench", "--out", str(out)])
        evaluate.main()
        scored = json.loads(out.read_text(encoding="utf-8"))
        assert scored["dataset"] == "sixth-sense-circle"
        assert 0.0 <= scored["detectors"][detector]["wp"] <= 1.0
