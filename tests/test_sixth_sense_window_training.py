"""The cutout detectors trained on Sixth-Sense the way TAKHeLiPeD's memory is trained: all 360 rays as input and the
loss inside the camera's window alone, where the labels are (decided 2026-12-19, for the fairness of the comparison).

What must hold: the input is the whole circle turned into the camera's frame, so the crop is its middle 64 rays and
every cutout -- of the row's own scan and of each scan in its history -- reads the circle rather than a crop's padding;
the labels are the crop's, kept by the crop's own rule; the network is fed the window's beams and, for DR-SPAAM, as
many either side as its attention reaches over its scans, and those margin beams leave the loss entirely; and the
val pass scores the window's beams alone. On synthetic recordings shaped like the real ones (`test_sixth_sense_dataset`).
"""
import functools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import evaluate  # noqa: E402
import train  # noqa: E402
from takheliped.datasets import sixth_sense_dataset  # noqa: E402
from takheliped.datasets.sixth_sense_dataset import CROP_RAYS, N_RAYS, SixthSense_Dataset, crop_angles  # noqa: E402
from takheliped.detectors.architectures import DrSpaamDetector  # noqa: E402
from takheliped.utils.drow_utils import cutout  # noqa: E402
from test_sixth_sense_dataset import recordings  # noqa: E402,F401

WINDOW = slice(N_RAYS // 2 - CROP_RAYS // 2, N_RAYS // 2 + CROP_RAYS // 2)
#: The synthetic scans lie 5-9 m out, ~6.6 m where their people stand at 2.5 m: a radius this wide gives the targets positives.
RADIUS = 5.0


@pytest.fixture
def synthetic(monkeypatch, recordings):  # noqa: F811
    """Every Sixth-Sense dataset `train.py` and `evaluate.py` build reads the synthetic recordings."""
    monkeypatch.setattr(sixth_sense_dataset, "SixthSense_Dataset",
                        functools.partial(sixth_sense_dataset.SixthSense_Dataset, recordings))
    return recordings


class TestTheCircleInTheCamerasFrame:
    """`crop_rays=360` is the crop widened to the whole circle; `label_rays` keeps the labels to the crop's rule."""

    def _views(self, recordings, split="train", time_frame_size=1):  # noqa: F811
        crop = SixthSense_Dataset(recordings, split=split, verbose=False, time_frame_size=time_frame_size)
        circle = SixthSense_Dataset(recordings, split=split, verbose=False, crop_rays=N_RAYS, label_rays=CROP_RAYS,
                                    time_frame_size=time_frame_size)
        return crop, circle

    def test_the_crop_is_the_circles_middle_64_rays(self, recordings):  # noqa: F811
        crop, circle = self._views(recordings)
        for s in range(len(crop.scans)):
            assert circle.scans[s].shape == (crop.scans[s].shape[0], N_RAYS)
            np.testing.assert_array_equal(circle.scans[s][:, WINDOW], crop.scans[s])
        np.testing.assert_allclose(crop_angles(N_RAYS)[WINDOW], crop_angles(CROP_RAYS), atol=1e-6)

    def test_its_labels_are_the_crops_in_the_same_frame(self, recordings):  # noqa: F811
        crop, circle = self._views(recordings)
        for s in range(len(crop.scans)):
            assert len(circle.det_wp[s]) == len(crop.det_wp[s])
            for ours, theirs in zip(circle.det_wp[s], crop.det_wp[s]):
                np.testing.assert_allclose(ours, theirs, atol=1e-6)

    def test_without_label_rays_the_labels_are_kept_round_the_whole_crop(self, recordings):  # noqa: F811
        """The fixture's person at ray 300 is outside the camera: the 64-ray rule drops it, a 360-ray rule keeps it."""
        wide = SixthSense_Dataset(recordings, split="train", verbose=False, crop_rays=N_RAYS)
        assert all(len(people) == 2 for people in wide.det_wp[0])

    def test_its_pose_and_history_are_the_crops(self, recordings):  # noqa: F811
        """The same frame, so the same odometry: each scan of a history is turned onto the row's own frame by it."""
        crop, circle = self._views(recordings, time_frame_size=3)
        for s in range(len(crop.scans)):
            np.testing.assert_allclose(circle.odoms[s]["xya"], crop.odoms[s]["xya"])
        scans, odoms = circle.get_scan(0, 10, 3)
        crop_scans, crop_odoms = crop.get_scan(0, 10, 3)
        np.testing.assert_array_equal(scans[:, WINDOW], crop_scans)


class TestACutoutOfSomeBeams:
    def test_it_is_the_same_beams_cutout_from_the_whole_scan(self):
        rng = np.random.default_rng(0)
        scans = rng.uniform(0.3, 9.0, (3, N_RAYS)).astype(np.float32)
        odoms = [dict(xya=np.array([0.0, 0.0, a])) for a in (0.21, -0.05, 0.0)]          # a turn the cutout undoes
        whole = cutout(scans, odoms, N_RAYS, laserIncrement=math.radians(1.0))
        some = cutout(scans, odoms, 70, first=120, laserIncrement=math.radians(1.0))
        np.testing.assert_array_equal(some, whole[120:190])


class TestTheMarginLeavesTheLoss:
    """A margin beam is fed to the network for its neighbours' sake and neither classified nor regressed."""

    @pytest.mark.parametrize("columns, kw", [
        (1, dict(class_balance=False, vote_loss="euclidean")),                          # DR-SPAAM's DROW recipe
        (4, dict()),                                                                    # this project's default
    ], ids=["drspaam-recipe", "default"])
    def test_the_loss_is_the_kept_beams_alone(self, columns, kw):
        torch.manual_seed(0)
        logits, votes = torch.randn(40, columns), torch.randn(40, 2)
        labels = torch.tensor([0, 3, 3, 0, 0, 3, 0, 0] * 5)
        targets = torch.randn(40, 2)
        margin = torch.zeros(40, dtype=torch.bool)
        margin[:6], margin[-6:] = True, True
        marked = labels.clone()
        marked[margin] = train.OUTSIDE_LOSS
        loss, lc, lv = train.compute_loss(logits, votes, marked, targets, vote_weight=1.0, **kw)
        kept, kc, kv = train.compute_loss(logits[~margin], votes[~margin], labels[~margin], targets[~margin],
                                          vote_weight=1.0, **kw)
        assert (float(loss), lc, lv) == pytest.approx((float(kept), kc, kv))

    def test_it_is_not_dr_spaams_ignored_label_which_keeps_its_vote(self):
        assert train.OUTSIDE_LOSS < 0 and train.OUTSIDE_LOSS != -1


class TestTrainPyOnTheWindow:
    def test_it_takes_sixth_sense_window(self):
        args = train.build_parser().parse_args(["--dataset", "sixth-sense-window", "--frog-mode", "official"])
        assert args.dataset == "sixth-sense-window"

    def test_train_and_val_are_the_circle_in_the_cameras_frame(self, synthetic):
        train_ds, val_ds, cfg = train._setup_datasets(train._default_args(dataset="sixth-sense-window", time_frame=1))
        assert train_ds.scans[0].shape == (30, N_RAYS) and val_ds.scans[0].shape == (30, N_RAYS)
        assert cfg.name == "sixth-sense-window" and cfg.window == WINDOW
        np.testing.assert_allclose(cfg.angles_fn(N_RAYS), crop_angles(N_RAYS))
        assert cfg.laser_inc == pytest.approx(math.radians(1.0))
        assert all(len(people) == 1 for people in train_ds.det_wp[0])                 # the crop's labels alone

    def test_a_single_scan_network_is_fed_the_window(self):
        net = train._build_model(train._default_args(detector="drow", time_frame=1))
        assert train.window_beams(WINDOW, net) == WINDOW

    def test_dr_spaam_is_fed_as_far_as_its_attention_reaches_over_its_scans(self):
        """Each of its ten scans attends to 5 neighbours either side of the template before it: 9 x 5 beams."""
        net = DrSpaamDetector(num_scans=10, window_size=11)
        assert net.attention_reach == 45
        assert train.window_beams(WINDOW, net) == slice(WINDOW.start - 45, WINDOW.stop + 45)


class TestTheFramesItTrainsOn:
    def _frames(self, synthetic, detector, time_frame, beams):
        train_ds, _, cfg = train._setup_datasets(train._default_args(dataset="sixth-sense-window", time_frame=time_frame))
        cfg.beams = beams
        net = train._build_model(train._default_args(detector=detector, time_frame=time_frame, person_only=True))
        args = train._default_args(detector=detector, time_frame=time_frame, person_only=True, vote_radius=RADIUS)
        return train.frame_dataset(train_ds, cfg, net, args, train=False), train_ds, cfg, net

    def test_its_cutouts_are_the_circles_on_the_beams_it_is_fed(self, synthetic):
        beams = slice(WINDOW.start - 45, WINDOW.stop + 45)
        frames, ds, cfg, net = self._frames(synthetic, "drspaam", 10, beams)
        x, labels, votes = frames[12]
        assert x.shape[0] == labels.shape[0] == votes.shape[0] == 154
        scans, odoms = ds.get_scan(0, ds.idet2iscan[0][12], 10)
        whole = cutout(scans, odoms, N_RAYS, win_sz=net.WIN_SZ, thresh_dist=net.THRESH_DIST, nsamp=net.N_SAMP,
                       laserIncrement=cfg.laser_inc)
        np.testing.assert_allclose(x.numpy(), whole[beams], atol=1e-6)

    def test_the_windows_targets_are_the_crops_and_the_margin_leaves_the_loss(self, synthetic):
        beams = slice(WINDOW.start - 45, WINDOW.stop + 45)
        frames, *_ = self._frames(synthetic, "drspaam", 10, beams)
        crop_ds, _, crop_cfg = train._setup_datasets(train._default_args(dataset="sixth-sense", time_frame=10))
        net = train._build_model(train._default_args(detector="drspaam", time_frame=10, person_only=True))
        crop = train.frame_dataset(crop_ds, crop_cfg, net, train._default_args(detector="drspaam", time_frame=10,
                                                                              person_only=True, vote_radius=RADIUS),
                                   train=False)
        for i in (0, 12, 29):
            _, labels, votes = frames[i]
            _, crop_labels, crop_votes = crop[i]
            np.testing.assert_array_equal(labels[45:-45].numpy(), crop_labels.numpy())
            np.testing.assert_allclose(votes[45:-45].numpy(), crop_votes.numpy(), atol=1e-6)
            assert (labels[:45] == train.OUTSIDE_LOSS).all() and (labels[-45:] == train.OUTSIDE_LOSS).all()
        assert any(int((frames[i][1] == 3).sum()) > 0 for i in range(30))

    def test_the_val_pass_scores_the_windows_beams_alone(self, synthetic):
        """The per-beam outputs it decodes are the window's 64, the same as the circle's own at those beams."""
        _, val_ds, cfg = train._setup_datasets(train._default_args(dataset="sixth-sense-window", time_frame=1))
        net = train._build_model(train._default_args(detector="drow", time_frame=1, person_only=True))
        torch.manual_seed(0)
        cfg.beams = WINDOW
        raw = train.evaluate_auc(net, val_ds, cfg, device="cpu", batch_size=4, max_frames=5, return_raw=True)["raw"]
        whole_cfg = SimpleNamespace(**{k: v for k, v in vars(cfg).items() if k not in ("beams", "window")})
        whole = train.evaluate_auc(net, val_ds, whole_cfg, device="cpu", batch_size=4, max_frames=5,
                                   return_raw=True)["raw"]
        assert all(c.shape[0] == CROP_RAYS for c in raw["confs"])
        np.testing.assert_allclose(raw["angles"], crop_angles(N_RAYS)[WINDOW], atol=1e-7)
        for ours, theirs in zip(raw["confs"], whole["confs"]):
            np.testing.assert_allclose(ours, theirs[WINDOW], atol=1e-5)


class TestOneEpochOnTheWindowScoresTheCircle:
    """The queue's own path: one epoch on the window, then `evaluate.py`'s command line on the test's full circle."""

    @pytest.mark.parametrize("detector, time_frame, flags", [
        ("drow", 1, ()),
        ("drspaam", 10, ("--eval-time-frame", "10")),
        ("drspaam", 10, ("--eval-time-frame", "10", "--stream")),
    ], ids=["drow3", "drspaam-windowed", "drspaam-streaming"])
    def test_its_weights_are_read_on_the_circle(self, synthetic, tmp_path, monkeypatch, detector, time_frame, flags):
        weights = tmp_path / f"{detector}.pth"
        train.train_model(train._default_args(detector=detector, dataset="sixth-sense-window", time_frame=time_frame,
                                              epochs=1, patience=0, batch_size=8, lr_schedule="none", frame_cache=False,
                                              force_cpu=True, out=weights, train_probe=False, auc_every=0,
                                              person_only=True))
        out = tmp_path / "scored.json"
        monkeypatch.setattr(sys, "argv", ["evaluate.py", "--dataset", "sixth-sense-circle", "--split", "test",
                                          "--frog-mode", "official", f"--{detector}", str(weights), *flags,
                                          "--no-bench", "--out", str(out)])
        evaluate.main()
        scored = json.loads(out.read_text(encoding="utf-8"))
        assert 0.0 <= scored["detectors"][detector]["wp"] <= 1.0
