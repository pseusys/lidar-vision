"""DROW3 on JRDB through `train.py`, on DR-SPAAM's own JRDB recipe (`cfgs/base_drow_jrdb_cfg.yaml`).

The recipe is their DROW one with two changes, and their JRDB dataset class adds a third:

  - the learning rate holds at 1e-3 for ten epochs before the same exponential decay to 1e-6 at epoch 40;
  - the person radius is 0.4 m, JRDB's visibility radius;
  - **the targets** (`jrdb_dataset.py`'s `_get_regression_target`): each beam belongs to its nearest label, seen or not.
    It is a person within 0.4 m of it if the laser sees that label, background beyond 0.8 m of every label, and ignored
    otherwise -- in the 0.4-0.8 m ring, and beside a label the laser does not see. Every beam that is not background
    regresses towards its nearest label, ignored ones included ("supervise regression for both close and far neighbor
    points").

The DROW recipe and every default stay exactly what they were: no DROW or FROG label is ever negative.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import train as train_mod  # noqa: E402
from train import LidarFrameDataset, compute_loss, jrdb_targets, lr_scheduler, make_targets, train_model  # noqa: E402

from takheliped.datasets.jrdb_dataset import BACKGROUND_BEYOND_M, jrdb_laser_angles  # noqa: E402

N_BEAMS = 1091
ANGLES = jrdb_laser_angles(N_BEAMS)
ODOM_DTYPE = np.dtype([("eq", np.uint32), ("t", np.float32), ("xya", np.float32, 3)])


def _beam(bearing):
    return int(np.argmin(np.abs(ANGLES - bearing)))


def _xy(r, phi):
    return np.array([r * -np.sin(phi), r * np.cos(phi)])


def _beam_xy(scan):
    return np.stack([scan * -np.sin(ANGLES), scan * np.cos(ANGLES)], 1)


class TestTheTargetsAreDrSpaamsJrdbOnes:
    def setup_method(self):
        self.scan = np.full(N_BEAMS, 4.0)
        self.seen, self.unseen = np.array([(4.0, 0.0)]), np.array([(4.0, 1.0)])

    def _distances(self, label):
        return np.linalg.norm(_beam_xy(self.scan) - _xy(*label), axis=1)

    def test_a_beam_near_a_seen_label_is_a_person_and_votes_as_make_targets_says(self):
        labels, votes = jrdb_targets(self.scan, ANGLES, self.seen, self.unseen, 0.4, 0.8)
        inside = self._distances(self.seen[0]) < 0.4
        assert inside.any() and (labels[inside] == 3).all()
        reference_labels, reference_votes = make_targets(self.scan, ANGLES, {3: self.seen}, 0.4)
        assert np.array_equal(reference_labels == 3, labels == 3)
        assert np.allclose(votes[inside], reference_votes[inside])

    def test_the_ring_and_the_unseen_label_are_ignored_and_far_beams_are_background(self):
        labels, _ = jrdb_targets(self.scan, ANGLES, self.seen, self.unseen, 0.4, 0.8)
        ring = (self._distances(self.seen[0]) > 0.4) & (self._distances(self.seen[0]) <= 0.8)
        beside_unseen = self._distances(self.unseen[0]) < 0.4
        far = (self._distances(self.seen[0]) > 0.8) & (self._distances(self.unseen[0]) > 0.8)
        assert ring.any() and (labels[ring] == -1).all()
        assert beside_unseen.any() and (labels[beside_unseen] == -1).all()
        assert (labels[far] == 0).all() and set(np.unique(labels)) == {-1, 0, 3}

    def test_every_beam_that_is_not_background_votes_towards_its_nearest_label(self):
        labels, votes = jrdb_targets(self.scan, ANGLES, self.seen, self.unseen, 0.4, 0.8)
        beside_unseen = self._distances(self.unseen[0]) < 0.4
        _, towards_unseen = make_targets(self.scan, ANGLES, {3: self.unseen}, 0.4)
        assert np.allclose(votes[beside_unseen], towards_unseen[beside_unseen])
        assert not votes[labels == 0].any()

    def test_the_nearest_label_decides_even_against_a_seen_one(self):
        """A beam 0.3 m from a seen label but nearer an unseen one is the unseen one's, so ignored: their `argmin`."""
        seen, unseen = np.array([(4.0, 0.0)]), np.array([(4.0, float(ANGLES[_beam(0.0) + 5] - ANGLES[_beam(0.0)]))])
        labels, _ = jrdb_targets(self.scan, ANGLES, seen, unseen, 0.4, 0.8)
        both = (self._distances(seen[0]) < 0.4) & (self._distances(unseen[0]) < self._distances(seen[0]))
        assert both.any() and (labels[both] == -1).all()

    def test_no_label_at_all_is_all_background(self):
        labels, votes = jrdb_targets(self.scan, ANGLES, np.zeros((0, 2)), np.zeros((0, 2)), 0.4, 0.8)
        assert not labels.any() and not votes.any()

    def test_the_background_radius_is_dr_spaams(self):
        assert BACKGROUND_BEYOND_M == 0.8


class TestTheLossLeavesTheIgnoredBeamsOutOfClassificationOnly:
    def setup_method(self):
        torch.manual_seed(0)
        self.logits, self.votes = torch.randn(8, 1), torch.randn(8, 2)
        self.labels = torch.tensor([3, 3, -1, -1, 0, 0, 0, 0])
        self.targets = torch.randn(8, 2)

    def test_classification_is_plain_bce_over_the_beams_that_are_not_ignored(self):
        _, l_class, _ = compute_loss(self.logits, self.votes, self.labels, self.targets, class_balance=False)
        kept = self.labels >= 0
        expected = F.binary_cross_entropy_with_logits(self.logits[kept, 0], (self.labels[kept] > 0).float())
        assert l_class == pytest.approx(expected.item())

    def test_the_votes_of_the_ignored_beams_are_supervised(self):
        _, _, l_vote = compute_loss(self.logits, self.votes, self.labels, self.targets, vote_loss="euclidean")
        expected = (self.votes[:4] - self.targets[:4]).norm(dim=-1).mean()
        assert l_vote == pytest.approx(expected.item())

    def test_an_explicit_ignore_mask_still_leaves_its_beams_votes_alone(self):
        """`ignore` marks a beam with no person to regress towards -- a wheelchair on a person-only head -- so its vote
        target was never set; a negative label is a beam whose target was."""
        ignore = torch.tensor([False, False, False, False, True, False, False, False])
        labels = torch.tensor([3, 3, 0, 0, 0, 0, 0, 0])
        _, _, l_vote = compute_loss(self.logits, self.votes, labels, self.targets, ignore=ignore, vote_loss="euclidean")
        assert l_vote == pytest.approx((self.votes[:2] - self.targets[:2]).norm(dim=-1).mean().item())


class TestTheScheduleCanHoldBeforeItDecays:
    def _rates(self, **kw):
        optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
        schedule, per_iteration = lr_scheduler(optimizer, "exponential", epochs=40, iterations=10, lr=1e-3, min_lr=1e-6, **kw)
        assert per_iteration
        rates = []
        for _ in range(400):
            rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            schedule.step()
        return rates, optimizer.param_groups[0]["lr"]

    def test_dr_spaams_jrdb_schedule_holds_ten_epochs_then_decays_to_the_floor_at_forty(self):
        rates, last = self._rates(decay_from_epoch=10)
        assert rates[0] == rates[99] == pytest.approx(1e-3)
        assert rates[250] == pytest.approx(1e-3 * (1e-3) ** 0.5, rel=1e-6)
        assert last == pytest.approx(1e-6, rel=1e-6)

    def test_decaying_from_the_start_is_the_schedule_every_drow_number_was_trained_on(self):
        assert self._rates(decay_from_epoch=0)[0] == self._rates()[0]


class _TinyJrdb:
    """The `JRDB_Dataset` interface `LidarFrameDataset` reads: a wall at 4 m, one seen and one unseen person."""

    def __init__(self, n=6):
        self.time_frame = 1
        self.scans = [np.full((n, N_BEAMS), 4.0, np.float32)]
        odoms = np.zeros(n, dtype=ODOM_DTYPE)
        self.odoms = [odoms]
        self.scan_id, self.scan_time = [np.arange(n, dtype=np.uint32)], [np.arange(n, dtype=np.float32) / 15]
        self.det_id = [np.arange(n, dtype=np.uint32)]
        self.det_wp = [[np.array([(4.0, 0.0)]) for _ in range(n)]]
        self.det_hidden = [[np.array([(4.0, 1.0)]) for _ in range(n)]]
        self.det_wc = [[np.zeros((0, 2))] * n]
        self.det_wa = [[np.zeros((0, 2))] * n]
        self.idet2iscan = [{i: i for i in range(n)}]

    def get_scan(self, sequence_id, scan_id, time_window, dtime=1):
        idx = np.clip(scan_id - dtime * np.arange(time_window - 1, -1, -1), 0, scan_id)
        return self.scans[sequence_id][idx], self.odoms[sequence_id][idx]


def _cfg(**kw):
    return SimpleNamespace(name="jrdb", angles_fn=jrdb_laser_angles, fov_min=-np.pi, fov_max=np.pi,
                           laser_inc=2 * np.pi / (N_BEAMS - 1), **kw)


class TestTheFramesCarryTheJrdbTargets:
    def test_a_dataset_config_with_a_background_radius_gets_the_ring(self):
        frames = LidarFrameDataset(_TinyJrdb(), _cfg(background_beyond_m=0.8), "cutout", 0.4, 56, person_only=True,
                                   win_sz=1.0, thresh_dist=0.5)
        _, labels, _ = frames[0]
        assert set(labels.tolist()) == {-1, 0, 3}

    def test_without_one_the_targets_are_the_ones_every_drow_run_trained_on(self):
        frames = LidarFrameDataset(_TinyJrdb(), _cfg(), "cutout", 0.4, 56, person_only=True, win_sz=1.0, thresh_dist=0.5)
        _, labels, _ = frames[0]
        assert set(labels.tolist()) == {0, 3}

    def test_the_jrdb_config_names_dr_spaams_background_radius_and_the_time_window(self, monkeypatch):
        seen = {}
        import takheliped.datasets as datasets
        monkeypatch.setattr(datasets, "JRDB_Dataset", type("Recorder", (), {
            "LASER_MIN_ANGLE": -np.pi, "LASER_MAX_ANGLE": np.pi, "LASER_INCREMENT": 2 * np.pi / 1090,
            "__init__": lambda self, **kw: seen.update(kw) or _TinyJrdb.__init__(self)}))
        args = SimpleNamespace(dataset="jrdb", train_split="train", val_split="", time_frame=1)
        _, _, cfg = train_mod._setup_datasets(args)
        assert cfg.background_beyond_m == BACKGROUND_BEYOND_M and seen["time_frame_size"] == 1


class TestTheRecipeTrains:
    def test_two_epochs_of_dr_spaams_jrdb_recipe_run_and_keep_the_last_weights(self, monkeypatch, tmp_path):
        monkeypatch.setattr(train_mod, "_setup_datasets", lambda args: (_TinyJrdb(), _TinyJrdb(), _cfg(background_beyond_m=0.8)))
        args = train_mod._default_args(detector="drow", dataset="jrdb", force_cpu=True, time_frame=1, person_only=True,
                                       cutout_name="drspaam", vote_radius=0.4, class_balance=False, vote_loss="euclidean",
                                       vote_weight=1.0, amsgrad=True, weight_decay=0.0, lr=1e-3, lr_schedule="exponential",
                                       lr_decay_from_epoch=1, min_lr=1e-6, epochs=2, batch_size=4, dropout=0.5, patience=0,
                                       auc_every=0, train_probe=False, out=tmp_path / "drow_t1_jrdb.pth")
        train_model(args)
        assert torch.load(args.out, map_location="cpu")["epoch"] == 2


class TestTheQueueAsksForDrSpaamsJrdbRecipe:
    def test_it_is_the_drow_recipe_with_dr_spaams_three_jrdb_changes(self):
        from queue_drow_validation import DRSPAAM_RECIPE
        from queue_jrdb_cutout import JRDB_RECIPE

        def pairs(recipe):
            out, i = {}, 0
            while i < len(recipe):
                flag = recipe[i]
                takes_value = i + 1 < len(recipe) and not recipe[i + 1].startswith("--")
                out[flag] = recipe[i + 1] if takes_value else True
                i += 2 if takes_value else 1
            return out

        drow, jrdb = pairs(DRSPAAM_RECIPE), pairs(JRDB_RECIPE)
        changed = {flag for flag in drow.keys() | jrdb.keys() if drow.get(flag) != jrdb.get(flag)}
        assert changed == {"--dataset", "--vote-radius", "--lr-decay-from-epoch"}
        assert (jrdb["--dataset"], jrdb["--vote-radius"], jrdb["--lr-decay-from-epoch"]) == ("jrdb", "0.4", "10")

    def test_the_training_job_can_stop_and_continue(self):
        """A 40-epoch run of 34-42 minute epochs cannot be one uninterrupted process on this host (2026-11-14)."""
        from queue_jrdb_cutout import JOBS
        train = next(job for job in JOBS if job.name == "cutout_jrdb")
        assert "--resumable" in train.cli and "--no-frame-cache" in train.cli

    def test_its_flags_parse(self, monkeypatch):
        from queue_jrdb_cutout import JRDB_RECIPE
        seen = {}
        monkeypatch.setattr(train_mod, "train_model", lambda args: seen.update(vars(args)))
        monkeypatch.setattr(sys, "argv", ["train.py", *JRDB_RECIPE, "--out", "x.pth"])
        train_mod.main()
        assert seen["dataset"] == "jrdb" and seen["lr_decay_from_epoch"] == 10 and seen["vote_radius"] == 0.4
        assert seen["epochs"] == 40 and seen["patience"] == 0 and seen["time_frame"] == 1
