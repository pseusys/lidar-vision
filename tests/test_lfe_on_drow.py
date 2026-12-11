"""LFE trained on DROW by its authors' own code: DROW written in their HDF5 layout, their detections read back.

What must hold: a label sits on the same beams in LFE's frame as in this project's, so a detection LFE returns on a
person scores as a hit by this project's scorer; the file holds what their `DataLoader` reads, laid out as their own
FROG converter lays it out; and their scripts are configured by their top-of-file assignments alone, the way their
README says to, with nothing else of theirs changed.
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import lfe_on_drow as lfe  # noqa: E402
import lfe_upstream  # noqa: E402
from takheliped.utils.drow_utils import laser_angles, project_cartesian_from_polar  # noqa: E402


def test_each_beam_keeps_its_index_in_lfes_frame():
    ours = laser_angles(450).astype(np.float64)
    theirs = np.linspace(-np.radians(225) / 2, np.radians(225) / 2, 450, endpoint=False)
    xy = lfe.to_lfe_xy(np.c_[np.full(450, 3.0), ours])
    np.testing.assert_allclose(np.arctan2(xy[:, 1], xy[:, 0]), theirs, atol=1e-6)
    np.testing.assert_allclose(np.hypot(xy[:, 0], xy[:, 1]), 3.0)


def test_a_point_comes_back_where_it_was():
    polar = np.array([[1.0, -1.5], [4.2, 0.0], [12.0, 1.9]])
    expected = np.array([project_cartesian_from_polar(r, phi) for r, phi in polar])
    np.testing.assert_allclose(lfe.from_lfe_xy(lfe.to_lfe_xy(polar)), expected, atol=1e-9)


def _frames():
    scans = np.random.default_rng(0).uniform(0.5, 20, (6, 450)).astype(np.float32)
    times = np.arange(6) * 0.08 + 1000.0
    people = [np.array([[2.0, 0.3], [16.0, 0.0]]), np.zeros((0, 2)), np.array([[1.0, -0.2], [5.0, 1.0]])]
    return scans, times, np.array([1, 3, 5]), people


def test_the_file_holds_what_their_loader_reads(tmp_path):
    scans, times, annotated, people = _frames()
    path = tmp_path / "d.h5"
    lfe.write_h5(path, [(scans, times, annotated, people, 0), (scans, times, annotated[:1], people[:1], 1)])
    with h5py.File(path, "r") as f:
        assert f["scans"].shape == (4, 450) and f["scans"].dtype == np.float32
        np.testing.assert_array_equal(f["scans"][2], scans[5])
        np.testing.assert_array_equal(f["timestamps"][:], times[[1, 3, 5, 1]])
        np.testing.assert_array_equal(f["circle_num"][:], [1, 0, 2, 1])     # the person at 16 m is past their far limit
        np.testing.assert_array_equal(f["circle_idx"][:], [0, 1, 1, 3])
        np.testing.assert_array_equal(f["split"][:], [0, 0, 0, 1])
        circles = f["circles"][:]
    assert circles.shape == (4, 6)
    np.testing.assert_allclose(circles[1:3, 0:2], lfe.to_lfe_xy(people[2][::-1]), rtol=1e-6)   # back to front
    np.testing.assert_allclose(circles[:, 2], lfe.PERSON_RADIUS_M)
    np.testing.assert_allclose(circles[:, 3], np.hypot(circles[:, 0], circles[:, 1]), rtol=1e-6)
    np.testing.assert_allclose(circles[:, 4], np.arctan2(circles[:, 1], circles[:, 0]), rtol=1e-6)
    np.testing.assert_allclose(circles[:, 5], np.arctan2(circles[:, 2], circles[:, 3]), rtol=1e-6)


def test_lfe_detections_on_the_people_score_full_marks(tmp_path):
    *_, people = _frames()
    dets = [lfe.to_lfe_xy(p) for p in people]
    npz = tmp_path / "out.npz"
    np.savez_compressed(npz, people=np.concatenate([np.c_[np.full(len(d), 0.9), d] for d in dets]).astype(np.float32),
                        idxs=np.cumsum([0, *map(len, dets[:-1])]).astype(np.uint32), nums=np.array(list(map(len, dets)), np.uint32))
    people_xy = [np.array([project_cartesian_from_polar(r, phi) for r, phi in p]).reshape(-1, 2) for p in people]
    result = lfe.score(npz, people_xy)
    assert (result["frames"], result["people"]) == (3, 4)
    assert result["recall"] == pytest.approx(1.0) and result["precision"] == pytest.approx(1.0)


def test_their_script_is_configured_by_its_own_assignments_only():
    source = "import x\nDATASET_FILE = 'frog.h5'\nMODEL_NAME = 'LFE_seg'\nNUM_EPOCHS = 100\nmdl = build(MODEL_NAME)\n"
    out = lfe_upstream.configured(source, {"DATASET_FILE": "C:/d/drow.h5", "MODEL_NAME": "LFE_seg_drow"})
    assert out == "import x\nDATASET_FILE = 'C:/d/drow.h5'\nMODEL_NAME = 'LFE_seg_drow'\nNUM_EPOCHS = 100\nmdl = build(MODEL_NAME)\n"
    with pytest.raises(ValueError):
        lfe_upstream.configured(source, {"BATCH_SIZE": "8"})
