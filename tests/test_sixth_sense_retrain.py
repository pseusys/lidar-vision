"""Sixth-Sense's network trained on the other datasets by its authors' own `train.py`: each written in their HDF5 layout
-- the last 30 scans moved into the current pose and binned onto their 360 rays, per-ray labels as their code builds
them, the laser's own field of view as the mask they train inside -- and what their network finds scored here.

On synthetic scans: a wall seen by a moving, turning robot, people on known bearings. Their binning, gap filling and
label dilation are their functions, called as released; what is checked is what this project adds around them."""
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import yaml

UTILS = Path(__file__).resolve().parents[1] / "utils"
sys.path.insert(0, str(UTILS))
sys.path.insert(0, str(UTILS.parent / "library"))

import sixth_sense_retrain as ss  # noqa: E402
from takheliped.datasets.sixth_sense_dataset import RAY_ANGLES  # noqa: E402
from takheliped.utils.drow_utils import project_cartesian_from_polar  # noqa: E402

pytestmark = pytest.mark.skipif(not ss.UPSTREAM.exists(), reason="their repository is downloaded by library/setup.py")

#: DROW's grid, 450 beams 0.5 deg apart, none on a ray's centre.
DROW_GRID = np.radians(np.linspace(-112.25, 112.25, 450))
#: JRDB's, the full circle with both ends one bearing.
CIRCLE_GRID = np.linspace(-np.pi, np.pi, 1091)
EMPTY = 29.99


def _ray(deg):
    return int(round(deg)) + 180


def _wall_scans(poses, wall_x=5.0, grid=DROW_GRID):
    """Each pose's scan of a wall across the odometry frame at x = `wall_x`, open space past 30 m."""
    scans = np.full((len(poses), len(grid)), EMPTY, np.float32)
    for t, (x, y, a) in enumerate(poses):
        heading = a + grid
        r = np.where(np.cos(heading) > 1e-3, (wall_x - x) / np.cos(heading), np.inf)
        scans[t] = np.where((r > 0) & (r < EMPTY), r, EMPTY)
    return scans


def _split(scans, poses, starts=None, annotated=None, people=None):
    n = len(scans)
    return SimpleNamespace(scans=np.asarray(scans, np.float32), poses=np.asarray(poses, np.float32),
                           start=np.zeros(n, np.int64) if starts is None else np.asarray(starts),
                           annotated=np.arange(n) if annotated is None else np.asarray(annotated),
                           people_polar=people if people is not None else [np.zeros((0, 2))] * n)


class TestTheVirtualScan:
    def test_a_scan_lands_on_the_rays_of_its_bearings_and_reads_ten_metres_where_nothing_is_near(self):
        scan = np.full((1, 450), EMPTY, np.float32)
        scan[0, np.abs(np.degrees(DROW_GRID) - 30) < 0.3] = 3.0         # the two beams either side of 30 deg
        rays = ss.virtual_history(_split(scan, [[0, 0, 0]]), DROW_GRID)[0, 0]
        assert rays.shape == (360,) and rays[_ray(30)] == pytest.approx(3.0)
        assert np.all(np.delete(rays, _ray(30)) == ss.RANGE_MAX_M)    # open space, and outside the laser's view

    def test_channel_zero_is_the_rows_own_scan_unmoved(self):
        poses = [[0.1 * t, 0.02 * t, math.radians(t)] for t in range(40)]
        scans = _wall_scans(poses)
        history = ss.virtual_history(_split(scans, poses), DROW_GRID)
        assert history.shape == (40, ss.HISTORY, 360)
        for t in (0, 17, 39):
            np.testing.assert_array_equal(history[t, 0], ss.virtual_history(_split(scans[[t]], [[0, 0, 0]]), DROW_GRID)[0, 0])

    @pytest.mark.parametrize("motion", ["forward", "turning", "both"])
    def test_every_past_scan_is_moved_into_the_current_pose(self, motion):
        """Every channel shows the wall where the current pose sees it: each ray's value inside the range the wall spans
        across that ray's degree, as seen from now -- a past scan left where it was taken would put it elsewhere."""
        step = {"forward": (0.1, 0.0, 0.0), "turning": (0.0, 0.0, 1.5), "both": (0.08, 0.03, 1.0)}[motion]
        poses = [[step[0] * t, step[1] * t, math.radians(step[2] * t)] for t in range(40)]
        history = ss.virtual_history(_split(_wall_scans(poses), poses), DROW_GRID)[39]
        x, _, a = poses[39]
        ahead = [_ray(d) for d in range(-25, 26)]                          # the wall, in view of every pose
        edges = np.radians(np.array([[d - 0.5, d + 0.5] for d in range(-25, 26)])) + a
        seen = np.minimum((5.0 - x) / np.cos(edges), ss.RANGE_MAX_M)       # the wall's range at each ray's two edges
        low, high = seen.min(1) - 0.01, seen.max(1) + 0.01
        for k in range(ss.HISTORY):
            assert np.all((history[k, ahead] >= low) & (history[k, ahead] <= high)), f"{k} scans back"
        unmoved = ss.virtual_history(_split(_wall_scans(poses)[[10]], [[0, 0, 0]]), DROW_GRID)[0, 0]
        assert not np.all((unmoved[ahead] >= low) & (unmoved[ahead] <= high))

    def test_the_history_never_reaches_into_the_recording_before(self):
        poses = [[0.1 * (t % 20), 0.0, 0.0] for t in range(40)]
        scans = _wall_scans(poses)
        scans[20:] = np.minimum(scans[20:], 2.0)                           # the second recording is a different room
        history = ss.virtual_history(_split(scans, poses, starts=[0] * 20 + [20] * 20), DROW_GRID)
        first, later = history[20], history[25]
        for k in range(ss.HISTORY):
            np.testing.assert_array_equal(first[k], first[0])               # its first scan, repeated
        for k in range(5, ss.HISTORY):
            np.testing.assert_array_equal(later[k], later[5])               # never past its first scan

    def test_only_annotated_scans_are_rows_and_their_order_is_the_splits(self):
        poses = [[0.1 * t, 0.0, 0.0] for t in range(40)]
        scans = _wall_scans(poses)
        rows = ss.virtual_history(_split(scans, poses, annotated=[31, 7]), DROW_GRID)
        full = ss.virtual_history(_split(scans, poses), DROW_GRID)
        np.testing.assert_array_equal(rows, full[[31, 7]])


class TestTheLabels:
    def test_a_person_is_three_rays_at_its_distance_and_nothing_else_is_labelled(self):
        presence, distance, bearing = ss.ray_labels(np.array([[3.0, math.radians(30)]]))
        assert set(np.flatnonzero(presence)) == {_ray(29), _ray(30), _ray(31)}
        np.testing.assert_allclose(distance[presence > 0], 3.0)
        assert np.all(distance[presence == 0] == 0) and np.all(bearing == 0)

    def test_two_people_on_one_ray_keep_the_nearer(self):
        _, distance, _ = ss.ray_labels(np.array([[4.0, math.radians(30.2)], [3.0, math.radians(29.8)]]))
        assert distance[_ray(30)] == pytest.approx(3.0)

    def test_a_person_behind_wraps_round_the_seam(self):
        presence, _, _ = ss.ray_labels(np.array([[2.0, math.radians(179.9)]]))
        assert set(np.flatnonzero(presence)) == {359, 0, 1}

    def test_nobody_is_no_label(self):
        presence, distance, _ = ss.ray_labels(np.zeros((0, 2)))
        assert not presence.any() and not distance.any()


class TestTheMask:
    def test_it_is_the_rays_the_laser_covers(self):
        mask = ss.view_mask(DROW_GRID)
        assert mask.sum() == 225 and mask[_ray(-112)] and mask[_ray(112)] and not mask[_ray(113)] and not mask[_ray(-113)]

    def test_a_full_circle_covers_every_ray(self):
        assert ss.view_mask(CIRCLE_GRID).all()


def _people_split(n=24, poses=None):
    poses = poses or [[0.05 * t, 0.0, 0.0] for t in range(n)]
    people = [np.array([[2.5, math.radians(20 + t)], [4.0, math.radians(-40)]]) for t in range(n)]
    scans = _wall_scans(poses, wall_x=8.0)
    for t, ps in enumerate(people):
        for r, phi in ps:
            scans[t, np.abs(DROW_GRID - phi) < math.radians(1.5)] = r
    return _split(scans, poses, people=people)


class TestTheWrittenFile:
    def test_their_dataset_reads_it_as_a_training_split(self, tmp_path):
        path = tmp_path / "split.h5"
        split = _people_split()
        ss.write_split(path, split, DROW_GRID, chunk=5)                  # 24 rows across five chunks
        data = ss.their_dataset([path])
        item = data[3]
        assert len(data) == 24 and item["scan_virtual_history"].shape == (ss.HISTORY, 360)
        for key in ("camera_fov_mask", "humans_presence_sensor", "humans_distance_sensor", "humans_relative_bearing_sensor"):
            assert item[key].shape == (360,)
        np.testing.assert_array_equal(item["camera_fov_mask"].numpy() > 0, ss.view_mask(DROW_GRID))
        presence, distance, _ = ss.ray_labels(split.people_polar[3])
        np.testing.assert_array_equal(item["humans_presence_sensor"].numpy(), presence)
        np.testing.assert_allclose(item["humans_distance_sensor"].numpy(), distance)
        with h5py.File(path, "r") as f:
            np.testing.assert_array_equal(f["scan_virtual_history"][:], ss.virtual_history(split, DROW_GRID))

    def test_the_file_appears_only_once_it_is_whole(self, monkeypatch, tmp_path):
        """The queue's runner counts an export done once its files exist and kills it ten minutes on, so a file that
        appeared when writing began would have FROG's test split killed half written."""
        path = tmp_path / "split.h5"
        seen = []
        history = ss.virtual_history

        def watched(*args, **kw):
            seen.append(path.exists())
            return history(*args, **kw)

        monkeypatch.setattr(ss, "virtual_history", watched)
        ss.write_split(path, _people_split(), DROW_GRID, chunk=5)
        assert seen and not any(seen) and path.exists()
        assert [p.name for p in tmp_path.iterdir()] == ["split.h5"]


class TestTheirTraining:
    def test_their_config_is_theirs_but_its_files(self, tmp_path):
        config = ss.their_config([tmp_path / "train.h5"], [tmp_path / "val.h5"])
        with open(ss.UPSTREAM / "lidar_human_pose_estimation" / "config" / "train_config.yaml", "r") as f:
            theirs = yaml.safe_load(f)
        assert config["training_files"] == [str(tmp_path / "train.h5")] and config["validation_files"] == [str(tmp_path / "val.h5")]
        assert config["model_nickname"] is False
        for key in ("history_parameters", "fcn_configs", "train_configs"):
            assert config[key] == theirs[key]

    def test_without_orientation_labels_their_loss_has_no_orientation_term(self):
        with ss.as_trained_here(orientation=False):
            from lidar_human_pose_estimation.core.model import LHPELossFunction
            gt = {"camera_fov_mask": torch.ones(2, 360), "humans_presence_sensor": torch.zeros(2, 360),
                  "humans_distance_sensor": torch.zeros(2, 360), "humans_relative_bearing_sensor": torch.zeros(2, 360)}
            gt["humans_presence_sensor"][:, 10:13] = 1
            gt["humans_distance_sensor"][:, 10:13] = 3.0
            pred = {k: torch.rand(2, 360) for k in ("presence", "distance", "cosine", "sine")}
            losses = LHPELossFunction(presence=True, distance=True, orientation=True).loss_function(pred=pred, gt=gt)
        assert set(losses) == {"loss_presence", "loss_distance"}

    def test_one_epoch_of_their_train_py_runs_here_and_its_best_weights_are_scored(self, tmp_path):
        """Their script as released, on CPU: its data loader in this process (Windows cannot hand their open HDF5 file to
        worker processes), its TensorBoard log not written (the package is not installed), one epoch for the test."""
        split = _people_split()
        for name in ("train", "val", "test"):
            ss.write_split(tmp_path / f"{name}.h5", split, DROW_GRID)
        out = tmp_path / "model"
        ss.train(ss.their_config([tmp_path / "train.h5"], [tmp_path / "val.h5"], num_epochs=1, batch_size=8), out,
                 device="cpu", orientation=False)
        assert (out / "best.pth").exists() and (out / "last.pth").exists() and (out / "train_config.yaml").exists()
        people_xy = [np.array([project_cartesian_from_polar(r, phi) for r, phi in p]) for p in split.people_polar]
        result = ss.score(out, tmp_path / "test.h5", people_xy, device="cpu")
        assert 0.0 <= result["ap"] <= 1.0 and result["frames"] == 24 and result["people"] == 48


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """One epoch of their script on a written split, and the split's test file: a run as the queue leaves one."""
    root = tmp_path_factory.mktemp("sixth_sense_run")
    split = _people_split()
    for name in ("train", "val", "test"):
        ss.write_split(root / f"{name}.h5", split, DROW_GRID)
    ss.train(ss.their_config([root / "train.h5"], [root / "val.h5"], num_epochs=1, batch_size=8), root / "model",
             device="cpu", orientation=False)
    return root / "model", root / "test.h5"


class TestItsSpeed:
    """Their network trained on another dataset, timed as `sixth_sense_baseline.py --latency` times the released one: one
    row of the dataset's test, written in their layout, at a time, after a warm-up, the network and their peak
    suppression timed apart."""

    def test_it_times_the_rows_asked_for_after_the_warm_up(self, trained):
        result = ss.latency(*trained, frames=10, device="cpu", threads=2)
        assert result["frames"] == 10 and result["threads"] == 2
        assert {"network", "suppression", "total"} <= set(result) and result["total"]["median"] > 0

    def test_a_test_shorter_than_asked_times_every_row_it_holds_past_the_warm_up(self, trained):
        result = ss.latency(*trained, frames=500, device="cpu", threads=2)
        assert result["frames"] == 24 - ss.LATENCY_WARMUP["cpu"]


class TestARun:
    def test_one_their_script_did_not_finish_is_set_aside_and_a_finished_one_kept(self, tmp_path):
        unfinished, finished = tmp_path / "a", tmp_path / "b"
        for run in (unfinished, finished):
            run.mkdir()
            (run / "best.pth").write_text("x")
        (finished / ss.DONE).write_text("{}")
        (tmp_path / "a.unfinished").mkdir()                                # an older one, replaced
        ss.set_aside_unfinished(unfinished)
        ss.set_aside_unfinished(finished)
        assert not unfinished.exists() and (tmp_path / "a.unfinished" / "best.pth").exists()
        assert (finished / ss.DONE).exists()

    def test_the_export_says_wrote_only_once_every_split_is_written(self, monkeypatch, tmp_path, capsys):
        """The queue's runner reads a line starting `wrote` as a job's last and kills it ten minutes on: FROG's export
        printed one after its train split and was killed writing val (2026-12-19)."""
        import run_queue
        printed_before = []

        def write_split(path, split, angles):
            printed_before.append(capsys.readouterr().out)
            path.write_text("x")

        monkeypatch.setattr(ss, "load_frames", lambda split, mode, spec: SimpleNamespace(annotated=[0], people_polar=[np.zeros((1, 2))]))
        monkeypatch.setattr(ss, "write_split", write_split)
        monkeypatch.setattr(ss, "files", lambda dataset: {split: tmp_path / f"{split}.h5" for split in ss.SPLITS})
        monkeypatch.setattr(sys, "argv", ["sixth_sense_retrain.py", "export", "--dataset", "drow"])
        ss.main()
        markers = [m for m in run_queue.FINISH_MARKERS if m.startswith("^")]
        assert len(printed_before) == len(ss.SPLITS)
        for out in printed_before:
            assert not any(re.search(m, out, re.MULTILINE) for m in markers)
        assert sum(bool(re.search(m, capsys.readouterr().out, re.MULTILINE)) for m in markers) == 1


class TestTheirDetections:
    def test_a_peak_comes_back_at_its_bearing_and_distance_in_this_projects_frame(self):
        presence = torch.zeros(1, 360)
        presence[0, _ray(29):_ray(31) + 1] = torch.tensor([0.5, 0.9, 0.5])
        distance = torch.full((1, 360), 3.0)
        (scores, xy), = ss.detections({"presence": presence, "distance": distance})
        assert len(scores) == 1 and 0.1 <= scores[0] <= 0.9
        np.testing.assert_allclose(xy[0], project_cartesian_from_polar(3.0, float(RAY_ANGLES[_ray(30)])), atol=1e-5)
