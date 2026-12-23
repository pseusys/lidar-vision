"""LFE trained on DROW by its authors' own code: DROW written in their HDF5 layout, their detections read back.

What must hold: a label sits on the same beams in LFE's frame as in this project's, so a detection LFE returns on a
person scores as a hit by this project's scorer; the file holds what their `DataLoader` reads, laid out as their own
FROG converter lays it out; and their scripts are configured by their top-of-file assignments alone, the way their
README says to, with nothing else of theirs changed.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import lfe_on_drow as lfe  # noqa: E402
import lfe_upstream  # noqa: E402
from takheliped.datasets.sixth_sense_dataset import RAY_ANGLES, crop_angles  # noqa: E402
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


# JRDB: its 1,091-beam circle (DR-SPAAM's grid, both ends at pi, so 1,090 beams apart) given their DataLoader as a
# third scan it knows, widened by one wrapped beam to 1,092 so their network's 2x and 3x pools divide it.

def test_each_jrdb_beam_keeps_its_index_in_lfes_frame():
    layout = lfe.LAYOUTS["jrdb"]
    theirs = np.linspace(-layout.fov / 2, layout.fov / 2, layout.width, endpoint=False)
    xy = lfe.to_lfe_xy(np.c_[np.full(1091, 3.0), layout.ours], layout)
    np.testing.assert_allclose(np.arctan2(np.sin(np.arctan2(xy[:, 1], xy[:, 0]) - theirs[:1091]),
                                          np.cos(np.arctan2(xy[:, 1], xy[:, 0]) - theirs[:1091])), 0.0, atol=1e-6)


def test_jrdbs_widened_scan_wraps_around_the_circle(tmp_path):
    """The beam appended is the one after pi -- beam 1 -- at its own place in their grid, the spacing unchanged."""
    layout = lfe.LAYOUTS["jrdb"]
    assert layout.width % 6 == 0
    theirs = np.linspace(-layout.fov / 2, layout.fov / 2, layout.width, endpoint=False)
    np.testing.assert_allclose(np.diff(theirs), 2 * np.pi / 1090)
    xy = lfe.to_lfe_xy(np.array([[3.0, layout.ours[1]]]), layout)
    assert np.isclose(np.cos(np.arctan2(xy[0, 1], xy[0, 0]) - theirs[1091]), 1.0)
    scans = np.random.default_rng(1).uniform(0.5, 20, (3, 1091)).astype(np.float32)
    lfe.write_h5(tmp_path / "j.h5", [(scans, np.arange(3.0), np.array([0, 2]), [np.zeros((0, 2))] * 2, 0)], layout)
    with h5py.File(tmp_path / "j.h5", "r") as f:
        assert f["scans"].shape == (2, 1092)
        np.testing.assert_array_equal(f["scans"][:, :1091], scans[[0, 2]])
        np.testing.assert_array_equal(f["scans"][:, 1091], scans[[0, 2], 1])


def test_a_jrdb_point_comes_back_where_it_was():
    polar = np.array([[1.0, -3.0], [4.2, 0.0], [22.0, 3.1]])
    expected = np.array([project_cartesian_from_polar(r, phi) for r, phi in polar])
    layout = lfe.LAYOUTS["jrdb"]
    np.testing.assert_allclose(lfe.from_lfe_xy(lfe.to_lfe_xy(polar, layout), layout), expected, atol=1e-9)


def test_jrdbs_people_are_kept_to_its_laser_range():
    layout = lfe.LAYOUTS["jrdb"]
    rows = lfe.circles(np.array([[2.0, 3.1], [24.0, 0.0], [26.0, 0.0]]), layout)
    assert len(rows) == 2
    np.testing.assert_allclose(rows[:, 2], 0.4)


def test_their_loader_learns_a_scan_width_and_nothing_else():
    source = ("class DataLoader:\n\tdef __init__(self, f):\n\t\tself.SCAN_WIDTH = f\n\t\tif self.SCAN_WIDTH == 450:\n"
              "\t\t\tself.SCAN_FAR = 15.0\n\t\telse:\n\t\t\traise Exception(\"Unknown dataset\")\n")
    out = lfe_upstream.with_scan(source, (1092, 0.2, 25.0, 360.66, 0.4))
    namespace = {}
    exec(compile("import numpy as np\n" + out, "loader", "exec"), namespace)
    loader = namespace["DataLoader"].__new__(namespace["DataLoader"])
    loader.__init__(1092)
    assert (loader.SCAN_NEAR, loader.SCAN_FAR, loader.HARDCODED_PERSON_RADIUS) == (0.2, 25.0, 0.4)
    assert loader.SCAN_FOV == pytest.approx(np.radians(360.66))
    assert out.replace(lfe_upstream.with_scan(source, (1092, 0.2, 25.0, 360.66, 0.4)), "") == ""
    assert source.split("\t\telse:")[0] in out
    with pytest.raises(ValueError):
        lfe_upstream.with_scan("class DataLoader:\n\tpass\n", (1092, 0.2, 25.0, 360.66, 0.4))


def test_their_script_reads_the_widened_loader():
    source = "import tensorflow as tf\nfrom utils.data_loader import DataLoader\nloader = DataLoader(DATASET_FILE)\n"
    assert lfe_upstream.importing_loader(source, "data_loader_1092") == source.replace("utils.data_loader import", "utils.data_loader_1092 import")
    with pytest.raises(ValueError):
        lfe_upstream.importing_loader("import x\n", "data_loader_1092")


def test_their_own_loader_reads_jrdb_as_written(tmp_path):
    """On their real `DataLoader`, where the repository is cloned: JRDB's file read at their 6 beams a sector."""
    loader_py = lfe_upstream.UPSTREAM / "utils" / "data_loader.py"
    if not loader_py.exists():
        pytest.skip("LFE's repository is not cloned here")
    layout = lfe.LAYOUTS["jrdb"]
    scans = np.random.default_rng(2).uniform(0.5, 20, (2, 1091)).astype(np.float32)
    lfe.write_h5(tmp_path / "j.h5", [(scans, np.arange(2.0), np.array([0, 1]), [np.array([[3.0, 0.5]]), np.zeros((0, 2))], 0)], layout)
    namespace = {}
    exec(compile(lfe_upstream.with_scan(loader_py.read_text(encoding="utf-8"), lfe_upstream.JRDB_SCAN), "loader", "exec"), namespace)
    loader = namespace["DataLoader"](str(tmp_path / "j.h5"), points_per_sector=6)
    assert loader.SCAN_WIDTH == 1092 and loader.NUM_SECTORS == 182
    np.testing.assert_allclose(loader.SCAN_ANGLES, np.linspace(-layout.fov / 2, layout.fov / 2, 1092, endpoint=False), atol=1e-6)
    loader.f.close()


# Sixth-Sense: trained on the camera's crop widened to 66 rays -- their network's pools take a multiple of 6, and the
# camera's 65 deg round up to it (decided 2026-12-18) -- and read on the test recording's full 360-ray circle, the stalled
# laser's rows unscored, as every other cell of the row is read.

def _bearings(layout):
    xy = lfe.to_lfe_xy(np.c_[np.full(len(layout.ours), 3.0), layout.ours], layout)
    return np.arctan2(xy[:, 1], xy[:, 0])


def test_sixth_senses_crop_keeps_each_ray_on_its_bearing():
    layout = lfe.LAYOUTS["sixth-sense"]
    assert layout.width == 66 and layout.width % 6 == 0 and layout.partition == "official"
    np.testing.assert_allclose(layout.ours, crop_angles(66), atol=1e-7)
    theirs = np.linspace(-layout.fov / 2, layout.fov / 2, layout.width, endpoint=False)
    np.testing.assert_allclose(_bearings(layout), theirs, atol=1e-6)


def test_sixth_senses_test_is_the_full_circle_with_the_stalled_rows_unscored():
    layout = lfe.LAYOUTS["sixth-sense"]
    circle = layout.of("test")
    assert layout.of("train") is layout and layout.of("val") is layout
    assert circle.width == 360 and circle.width % 6 == 0 and circle.partition == "official-stall-unscored"
    assert circle.spec.name == "sixth-sense-circle"
    np.testing.assert_allclose(circle.ours, RAY_ANGLES, atol=1e-7)
    theirs = np.linspace(-circle.fov / 2, circle.fov / 2, 360, endpoint=False)
    np.testing.assert_allclose(np.cos(_bearings(circle) - theirs), 1.0, atol=1e-9)


def test_sixth_senses_layouts_are_the_scans_their_loader_is_given():
    """The crop and the circle share range and person radius, so the model trained on one reads the other with the same
    anchors a sector: Sixth-Sense's 10 m and the 0.4 m label radius this project reads it with."""
    layout = lfe.LAYOUTS["sixth-sense"]
    for side, scan in ((layout, lfe_upstream.SIXTH_SENSE_CROP_SCAN), (layout.of("test"), lfe_upstream.SIXTH_SENSE_CIRCLE_SCAN)):
        assert (side.width, side.near_m, side.far_m, side.person_radius_m) == (scan[0], scan[1], scan[2], scan[4])
        assert side.fov == pytest.approx(np.radians(scan[3]))
        assert (side.near_m, side.far_m, side.person_radius_m) == (0.2, 10.0, 0.4)
        assert side.data == lfe_upstream.SIXTH_SENSE_DATA == lfe_upstream.UPSTREAM / "sixth-sense"


def test_sixth_senses_crop_is_read_66_rays_wide(monkeypatch):
    calls = []
    monkeypatch.setattr(lfe, "SixthSense_Dataset", lambda **kw: calls.append(kw) or "dataset")
    spec = lfe.LAYOUTS["sixth-sense"].spec
    assert spec.load("train", None, "official") == "dataset"
    assert calls == [dict(split="train", partition="official", view="crop", crop_rays=66, verbose=False)]
    np.testing.assert_allclose(spec.angles(), crop_angles(66))


def test_sixth_sense_is_written_on_the_crop_and_tested_on_the_circle(tmp_path, monkeypatch):
    asked = []

    def frames(name, mode, spec):
        asked.append((name, mode, spec.name))
        return SimpleNamespace(scans=np.full((3, spec.source_beams), 4.0, np.float32), time=np.arange(3.0),
                               annotated=np.array([0, 2]), people_polar=[np.array([[2.0, 0.1]]), np.zeros((0, 2))])

    monkeypatch.setattr(lfe, "load_frames", frames)
    layout = lfe.LAYOUTS["sixth-sense"]
    lfe.export(tmp_path, layout)
    widths = {}
    for part in ("train_val", "train", "test"):
        with h5py.File(tmp_path / f"sixth-sense_{part}.h5", "r") as f:
            widths[part] = f["scans"].shape[1]
    assert widths == {"train_val": 66, "train": 66, "test": 360}
    crop = layout.spec.name
    assert set(asked) == {("train", "official", crop), ("val", "official", crop),
                          ("test", "official-stall-unscored", "sixth-sense-circle")}


def test_sixth_senses_test_is_scored_against_the_circles_labels(tmp_path, monkeypatch):
    asked = []
    person = np.array([[2.0, 3.0]])                                 # behind the robot, which only the circle sees

    def frames(name, mode, spec):
        asked.append((name, mode, spec.name))
        return SimpleNamespace(people_xy=[np.array([project_cartesian_from_polar(*person[0])])])

    monkeypatch.setattr(lfe, "load_frames", frames)
    detection = lfe.to_lfe_xy(person, lfe.LAYOUTS["sixth-sense"].of("test"))
    npz, out = tmp_path / "out.npz", tmp_path / "result.json"
    np.savez_compressed(npz, people=np.c_[[0.9], detection].astype(np.float32), idxs=np.array([0], np.uint32),
                        nums=np.array([1], np.uint32))
    monkeypatch.setattr(sys, "argv", ["lfe_on_drow.py", "score", str(npz), "--dataset", "sixth-sense", "--split", "test",
                                      "--json", str(out)])
    lfe.main()
    assert asked == [("test", "official-stall-unscored", "sixth-sense-circle")]
    assert json.loads(out.read_text(encoding="utf-8"))["recall"] == pytest.approx(1.0)
