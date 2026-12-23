"""LFE trained on Sixth-Sense the way TAKHeLiPeD's memory is trained: the whole 360-ray circle as input and the loss
inside the camera's window alone (decided 2026-12-19, for the fairness of the comparison).

What must hold: the circle is written in the camera's frame turned three rays further, so the 66-ray window LFE's crop
read lies on whole sectors of its 6-ray grid, rays 144-209 or sectors 24-34; the labels are the crop's; their training
scripts are run as released with their generators, loss and metric adapter rebound to forms that read that window
alone -- PPN's loss is their own `loc_model_loss_with_mask` -- and their test scripts read the circle as before.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import lfe_on_drow as lfe  # noqa: E402
import lfe_upstream  # noqa: E402
from queue_lfe_drow import lfe_jobs  # noqa: E402
from takheliped.datasets.sixth_sense_dataset import crop_angles  # noqa: E402

WINDOW = (144, 66)


def _bearings(layout):
    xy = lfe.to_lfe_xy(np.c_[np.full(len(layout.ours), 3.0), layout.ours], layout)
    return np.arctan2(xy[:, 1], xy[:, 0])


class TestTheLayout:
    def test_the_window_lies_on_whole_sectors(self):
        layout = lfe.LAYOUTS["sixth-sense-window"]
        assert layout.window == WINDOW
        first, count = layout.window
        assert first % 6 == 0 and count % 6 == 0 and layout.width == 360

    def test_each_ray_keeps_its_bearing_three_rays_on_from_the_cameras_frame(self):
        layout = lfe.LAYOUTS["sixth-sense-window"]
        assert layout.turn == 3 and layout.partition == "official"
        np.testing.assert_allclose(layout.ours, crop_angles(360) + np.radians(3.0), atol=1e-6)
        theirs = np.linspace(-layout.fov / 2, layout.fov / 2, 360, endpoint=False)
        np.testing.assert_allclose(_bearings(layout), theirs, atol=1e-6)

    def test_the_camera_sits_at_the_windows_middle_in_their_grid(self):
        layout = lfe.LAYOUTS["sixth-sense-window"]
        xy = lfe.to_lfe_xy(np.array([[3.0, 0.0]]), layout)
        ray = (np.degrees(np.arctan2(xy[0, 1], xy[0, 0])) + 180.0)
        assert ray == pytest.approx(WINDOW[0] + WINDOW[1] / 2 - 0.5)

    def test_its_test_is_the_circle_the_crop_trained_model_was_read_on(self):
        assert lfe.LAYOUTS["sixth-sense-window"].of("test") is lfe.LAYOUTS["sixth-sense"].of("test")

    def test_it_reads_the_circle_with_the_66_ray_crops_labels(self, monkeypatch):
        calls = []
        monkeypatch.setattr(lfe, "SixthSense_Dataset", lambda **kw: calls.append(kw) or "dataset")
        spec = lfe.LAYOUTS["sixth-sense-window"].spec
        assert spec.load("train", None, "official") == "dataset"
        assert calls == [dict(split="train", partition="official", view="crop", crop_rays=360, label_rays=66,
                              verbose=False)]
        np.testing.assert_allclose(spec.angles(), crop_angles(360))


def test_it_is_written_turned_three_rays_and_tested_on_the_circle(tmp_path, monkeypatch):
    def frames(name, mode, spec):
        rays = np.tile(np.arange(spec.source_beams, dtype=np.float32), (3, 1))
        return SimpleNamespace(scans=rays, time=np.arange(3.0), annotated=np.array([0, 2]),
                               people_polar=[np.array([[2.0, 0.0]]), np.zeros((0, 2))])

    monkeypatch.setattr(lfe, "load_frames", frames)
    lfe.export(tmp_path, lfe.LAYOUTS["sixth-sense-window"])
    with h5py.File(tmp_path / "sixth-sense-window_train_val.h5", "r") as f:
        scans, circles = f["scans"][:], f["circles"][:]
    np.testing.assert_array_equal(scans[0], (np.arange(360) + 3) % 360)                # written ray j is the frame's j + 3
    assert np.degrees(circles[0, 4]) == pytest.approx(-3.5)                            # the camera, 3.5 deg below their 0
    with h5py.File(tmp_path / "sixth-sense-window_test.h5", "r") as f:
        np.testing.assert_array_equal(f["scans"][0], np.arange(360))                   # the circle, not turned


class TestTheirScriptsOnTheWindow:
    def test_training_reads_the_window_and_testing_reads_the_circle(self):
        jobs = {job.name: job for job in lfe_jobs("sixth-sense-window", lfe_upstream.SIXTH_SENSE_DATA, ("test",),
                                                  scan=lfe_upstream.SIXTH_SENSE_CIRCLE_SCAN, window=WINDOW)}
        for name, job in jobs.items():
            trains = name in ("lfe_sixth-sense-window_seg", "lfe_sixth-sense-window_ppn")
            if "--window" in job.cli:
                at = job.cli.index("--window")
                assert tuple(int(v) for v in job.cli[at + 1:at + 3]) == WINDOW
            assert ("--window" in job.cli) == trains

    def test_their_names_are_rebound_after_their_own_imports(self):
        source = ("import tensorflow as tf\nfrom utils.data_loader import DataLoader\n"
                  "from utils.models import build_seg_model, mixed_loss, logistic_adapter\n\nMODEL_NAME = 'x'\n"
                  "mdl.compile(loss = mixed_loss)\n")
        rebound = lfe_upstream.windowed(source, *WINDOW)
        lines = rebound.splitlines()
        at = lines.index("from utils.lfe_window import windowed")
        assert lines[at - 1].startswith("from utils.models import")
        assert lines[at + 1] == ("SegDataGenerator, LocDataGenerator, mixed_loss, loc_model_loss, logistic_adapter = "
                                 "windowed(144, 66)")
        assert rebound.replace("from utils.lfe_window import windowed\n" + lines[at + 1] + "\n", "") == source

    def test_a_script_with_no_imports_is_refused(self):
        with pytest.raises(ValueError):
            lfe_upstream.windowed("MODEL_NAME = 'x'\n", *WINDOW)

    def test_the_window_module_is_put_beside_theirs(self, tmp_path, monkeypatch):
        monkeypatch.setattr(lfe_upstream, "UPSTREAM", tmp_path)
        (tmp_path / "utils").mkdir()
        lfe_upstream.install_window_module()
        written = (tmp_path / "utils" / "lfe_window.py").read_bytes()
        assert written == (Path(lfe_upstream.__file__).parent / "lfe_window.py").read_bytes()

