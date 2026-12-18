"""Sixth-Sense (Arreghini et al., ARSO 2026), read as the owner designed it on 2026-11-26.

Their fused 360-ray scan (1 deg, 10 m) is the input. Training reads only the 64 rays around the head camera's view in
each frame -- the one place their labels exist -- turned into the camera's frame, and stage 3's pose turns with it.
The test recording is read twice: cropped the same way, and over the full circle, where OptiTrack labels everyone.
What these tests pin, on synthetic files shaped like the real ones:

- a person is three rays in their per-ray labels (their dilation by one); decoded back to one (range, bearing);
- label rows can start later than the raw rows that carry the odometry, by a constant offset found from the camera:
  the mask's centre must point where the camera's transform points;
- the crop's geometry, its labels and its pose; the full circle on the test split only;
- the split is the one their released pretrained model was trained on.
"""
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from takheliped.datasets.sixth_sense_dataset import (  # noqa: E402
    CROP_RAYS, ODOMETRY_LAG, RAY_ANGLES, SIXTH_SENSE_SPLITS, SixthSense_Dataset, crop_angles, crop_window, label_offset,
    mask_centre, ray_people,
)


def _rays(people, n=360):
    """Their per-ray labels for `people` [(ray, distance)]: each person's own ray, then a min-dilation by one ray."""
    own = np.full(n, np.inf)
    for ray, distance in people:
        own[ray % n] = min(own[ray % n], distance)
    dilated = np.minimum(np.minimum(own, np.roll(own, 1)), np.roll(own, -1))
    present = np.isfinite(dilated)
    return present.astype(np.int64), np.where(present, dilated, 0.0)


def _camera_quaternion(bearing):
    """The depth camera looking along `bearing` in the base frame: its z axis, the optical one, horizontal."""
    turn = np.array([[math.cos(bearing), -math.sin(bearing), 0], [math.sin(bearing), math.cos(bearing), 0], [0, 0, 1]])
    z_to_x = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    return Rotation.from_matrix(turn @ z_to_x).as_quat()


def _mask(bearing):
    return (np.abs(np.angle(np.exp(1j * (RAY_ANGLES - bearing)))) <= math.radians(32.5)).astype(np.int64)


def _write(path, rows, dropped, camera, base, people, optitrack=None):
    """A recording: `rows` label rows, `dropped` raw rows before them; `camera(raw)` the camera's bearing, `base(raw)`
    the robot's (x, y, yaw), `people(row)` the labelled [(ray, distance)], `optitrack(row)` the test's."""
    raw = rows + dropped
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        # Newest first, as theirs: index 0 is the row's own scan, the last an older one in the current pose.
        scans = np.full((rows, 3, 360), 10.0, np.float32)
        for i in range(rows):
            scans[i, 0] = 5.0 + 0.01 * np.arange(360) + i
            scans[i, -1] = 1.0
        f["scan_virtual_history"] = scans
        f["camera_fov_mask"] = np.stack([_mask(camera(i + dropped)) for i in range(rows)])
        presence, distance = zip(*(_rays(people(i)) for i in range(rows)))
        f["humans_presence_sensor"], f["humans_distance_sensor"] = np.stack(presence), np.stack(distance)
        if optitrack is not None:
            presence, distance = zip(*(_rays(optitrack(i)) for i in range(rows)))
            f["humans_presence_optitrack"], f["humans_distance_optitrack"] = np.stack(presence), np.stack(distance)
        f["tf_azure_kinect_depth_camera_link_wrt_base_link"] = np.stack(
            [np.r_[0.0, 0.0, 1.2, _camera_quaternion(camera(j))] for j in range(raw)])
        f["tf_base_link_wrt_odom"] = np.stack(
            [np.r_[base(j)[0], base(j)[1], 0.0, Rotation.from_euler("z", base(j)[2]).as_quat()] for j in range(raw)])
        f["scan_raw"] = np.zeros((raw, 4))


def _bearing(ray):
    return float(RAY_ANGLES[ray % 360])


class TestTheLabels:
    def test_three_rays_are_one_person_at_the_middle_one(self):
        people = ray_people(*_rays([(100, 3.2)]))
        np.testing.assert_allclose(people, [[3.2, _bearing(100)]])

    def test_two_people_apart_are_two(self):
        people = ray_people(*_rays([(10, 2.0), (200, 4.5)]))
        np.testing.assert_allclose(sorted(people.tolist()), [[2.0, _bearing(10)], [4.5, _bearing(200)]])

    def test_a_person_on_the_seam_is_one_person(self):
        people = ray_people(*_rays([(0, 1.5)]))
        assert people.shape == (1, 2) and people[0, 0] == 1.5
        assert abs(np.angle(np.exp(1j * (people[0, 1] - _bearing(0))))) < 1e-6      # -pi and +pi are one bearing

    def test_two_people_two_rays_apart_at_different_ranges_stay_two(self):
        people = ray_people(*_rays([(100, 2.0), (102, 3.0)]))
        assert len(people) == 2
        near, far = sorted(people.tolist())
        assert near[0] == 2.0 and abs(near[1] - _bearing(100)) <= math.radians(0.5) + 1e-9
        assert far[0] == 3.0 and abs(far[1] - _bearing(102)) <= 1e-9

    def test_no_rays_is_nobody(self):
        assert ray_people(*_rays([])).shape == (0, 2)


class TestTheAlignment:
    def test_the_mask_centre_is_the_camera_bearing(self):
        assert abs(mask_centre(_mask(1.0)[None])[0] - _bearing(round(math.degrees(1.0 + math.pi)))) < math.radians(1.0)

    def test_dropped_raw_rows_are_found_from_where_the_camera_looks(self):
        camera = [math.radians(60) * math.sin(j / 7.0) for j in range(60)]
        mask = np.stack([_mask(c) for c in camera[5:]])
        tf = np.stack([np.r_[0, 0, 1.2, _camera_quaternion(c)] for c in camera])
        assert label_offset(mask, tf) == 5

    def test_a_recording_no_offset_fits_is_refused(self):
        rng = np.random.default_rng(0)
        mask = np.stack([_mask(b) for b in rng.uniform(-3, 3, 40)])
        tf = np.stack([np.r_[0, 0, 1.2, _camera_quaternion(b)] for b in rng.uniform(-3, 3, 45)])
        with pytest.raises(ValueError, match="camera"):
            label_offset(mask, tf)


class TestTheCrop:
    def test_it_is_64_rays_symmetric_about_the_camera(self):
        angles = crop_angles()
        assert CROP_RAYS == 64 and len(angles) == 64
        np.testing.assert_allclose(angles, -angles[::-1], atol=1e-6)
        np.testing.assert_allclose(np.diff(angles), math.radians(1.0), atol=1e-6)

    def test_its_rays_wrap_round_the_seam(self):
        rays, frame = crop_window(_bearing(10))
        assert len(rays) == 64 and rays[0] == (10 - 32) % 360 and rays[-1] == 10 + 31
        np.testing.assert_allclose(RAY_ANGLES[rays[32]] - frame, crop_angles()[32], atol=1e-6)

    def test_a_wider_crop_adds_a_ray_each_side_in_the_same_frame(self):
        """LFE's crop, 66 rays (owner, 2026-12-18): one more ray of the same scan each side, the frame still the camera's."""
        narrow, frame = crop_window(_bearing(10))
        rays, wide_frame = crop_window(_bearing(10), 66)
        assert len(rays) == 66 and wide_frame == frame
        np.testing.assert_array_equal(rays[1:-1], narrow)
        np.testing.assert_allclose(np.angle(np.exp(1j * (RAY_ANGLES[rays] - frame))), crop_angles(66), atol=1e-6)


@pytest.fixture
def recordings(tmp_path):
    def camera(j):
        return math.radians(50) * math.sin(j / 9.0)

    def base(j):
        return (0.1 * j, 0.0, 0.02 * j)

    def people(i):
        return [(int(round(math.degrees(camera(i + 3) + math.pi))) + 5, 2.5), (300, 4.0)]

    def optitrack(i):
        return [(int(round(math.degrees(camera(i) + math.pi))) - 3, 3.0), (90, 6.0)]

    for split, names in SIXTH_SENSE_SPLITS.items():
        for name in names:
            dropped = 3 if split == "train" else 0
            _write(tmp_path / name.split("_20")[0] / f"{name}.h5", 30, dropped, camera, base,
                   people if split != "test" else (lambda i: [(int(round(math.degrees(camera(i) + math.pi))) + 5, 2.5)]),
                   optitrack if split == "test" else None)
    return tmp_path


class TestTheDataset:
    def test_the_split_is_the_released_pretrained_model_s(self):
        assert SIXTH_SENSE_SPLITS["val"] == ("break_area_2025_01_21-17_35_52",)
        assert SIXTH_SENSE_SPLITS["test"] == ("lab_2025_01_29-16_39_36",)
        assert len(SIXTH_SENSE_SPLITS["train"]) == 9 and "lab_2025_01_28-17_31_50" in SIXTH_SENSE_SPLITS["train"]

    def test_training_reads_the_crop_with_its_labels_in_the_camera_frame(self, recordings):
        ds = SixthSense_Dataset(recordings, split="train", verbose=False)
        assert ds.offsets == [3] * 9
        scans, people = ds.scans[0], ds.det_wp[0]
        assert scans.shape == (30, 64)
        for i in range(30):
            assert len(people[i]) == 1                              # the person at ray 300 is outside the camera
            # +5 deg from the camera, give or take the ray the mask's centre rounds to and the crop's half-ray centre
            assert people[i][0][0] == 2.5 and abs(people[i][0][1] - math.radians(5)) <= math.radians(1.5)
        assert ds.idet2iscan[0] == {i: i for i in range(30)} and list(ds.det_id[0]) == list(range(30))

    def test_the_crop_is_the_row_s_own_fused_scan_the_newest_in_its_history(self, recordings):
        ds = SixthSense_Dataset(recordings, split="train", verbose=False)
        with h5py.File(recordings / "corridor" / f"{SIXTH_SENSE_SPLITS['train'][0]}.h5", "r") as f:
            full, mask = f["scan_virtual_history"][7, 0], f["camera_fov_mask"][7:8]
        assert (ds.scans[0][7] != 1.0).all()                        # not the oldest scan the history holds
        rays, _ = crop_window(mask_centre(mask)[0])
        np.testing.assert_array_equal(ds.scans[0][7], full[rays])

    def test_the_pose_is_the_odometry_one_raw_frame_on_turned_by_the_crop(self, recordings):
        ds = SixthSense_Dataset(recordings, split="train", verbose=False)
        with h5py.File(recordings / "corridor" / f"{SIXTH_SENSE_SPLITS['train'][0]}.h5", "r") as f:
            mask = f["camera_fov_mask"][7:8]
        _, frame = crop_window(mask_centre(mask)[0])
        raw = 7 + 3 + ODOMETRY_LAG
        np.testing.assert_allclose(ds.odoms[0]["xya"][7], [0.1 * raw, 0.0, 0.02 * raw + frame], atol=1e-5)
        np.testing.assert_allclose(ds.scan_time[0], np.arange(30) / 10.0, atol=1e-6)

    def test_the_test_crop_scores_optitrack_s_people_inside_the_camera(self, recordings):
        ds = SixthSense_Dataset(recordings, split="test", verbose=False)
        for people in ds.det_wp[0]:
            assert len(people) == 1 and people[0][0] == 3.0             # the one at ray 90 is outside the view

    def test_the_full_circle_scores_everyone_optitrack_labels(self, recordings):
        ds = SixthSense_Dataset(recordings, split="test", view="circle", verbose=False)
        assert ds.scans[0].shape == (30, 360)
        assert all(sorted(p[:, 0].tolist()) == [3.0, 6.0] for p in ds.det_wp[0])
        np.testing.assert_allclose(ds.odoms[0]["xya"][4], [0.1 * (4 + ODOMETRY_LAG), 0.0, 0.02 * (4 + ODOMETRY_LAG)], atol=1e-5)

    def test_the_full_circle_is_the_test_s_alone(self, recordings):
        with pytest.raises(ValueError, match="circle"):
            SixthSense_Dataset(recordings, split="train", view="circle", verbose=False)

    def test_no_class_but_people(self, recordings):
        ds = SixthSense_Dataset(recordings, split="val", verbose=False)
        assert all(len(p) == 0 for p in ds.det_wc[0]) and all(len(p) == 0 for p in ds.det_wa[0])

    def test_a_wider_crop_reads_the_same_rows_with_a_ray_more_each_side(self, recordings):
        narrow = SixthSense_Dataset(recordings, split="train", verbose=False)
        wide = SixthSense_Dataset(recordings, split="train", verbose=False, crop_rays=66)
        assert wide.scans[0].shape == (30, 66)
        np.testing.assert_array_equal(wide.scans[0][:, 1:-1], narrow.scans[0])
        np.testing.assert_allclose(wide.odoms[0]["xya"], narrow.odoms[0]["xya"])

    def test_a_wider_crop_labels_the_person_on_its_outer_ray(self, tmp_path):
        """A person 32.5 deg from the frame's axis lies on the 66-ray crop's last ray, outside the 64-ray crop's 32 deg."""
        camera = _bearing(100)                                       # the mask centres on ray 100: the frame at ray 99.5
        name = SIXTH_SENSE_SPLITS["val"][0]
        _write(tmp_path / name.split("_20")[0] / f"{name}.h5", 4, 0, lambda j: camera, lambda j: (0.0, 0.0, 0.0),
               lambda i: [(132, 2.0), (110, 3.0)])
        narrow = SixthSense_Dataset(tmp_path, split="val", verbose=False)
        wide = SixthSense_Dataset(tmp_path, split="val", verbose=False, crop_rays=66)
        assert all(p[:, 0].tolist() == [3.0] for p in narrow.det_wp[0])
        for people in wide.det_wp[0]:
            assert sorted(people[:, 0].tolist()) == [2.0, 3.0]
            assert np.isclose(people[people[:, 0] == 2.0][0, 1], crop_angles(66)[-1], atol=1e-6)

    def test_it_hands_train_py_a_window_of_scans_as_drows_does(self, recordings):
        """`train.py`'s cutout detectors read a dataset through `get_scan`, `time_frame` and `scan_id`, DROW's."""
        ds = SixthSense_Dataset(recordings, split="train", verbose=False, time_frame_size=3)
        assert ds.time_frame == 3 and len(ds.scan_id) == 9 and list(ds.scan_id[0]) == list(range(30))
        scans, odoms = ds.get_scan(0, 5, 3)
        np.testing.assert_array_equal(scans, ds.scans[0][[3, 4, 5]])
        np.testing.assert_array_equal(odoms, ds.odoms[0][[3, 4, 5]])
        np.testing.assert_array_equal(ds.get_scan(0, 0, 3)[0], ds.scans[0][[0, 0, 0]])     # clamped at the start
        np.testing.assert_array_equal(ds.get_scan(0, 5, 3, dtime=2)[0], ds.scans[0][[1, 3, 5]])


def _frame_split(beams, angles, frames, seed):
    """`frames` annotated scans on `angles`, each with one person a few rays wide at 3 m."""
    from train_takheliped import FrameSplit
    rng = np.random.default_rng(seed)
    scans = rng.uniform(6.0, 9.0, (frames, beams)).astype(np.float32)
    polar, xy = [], []
    for f in range(frames):
        bearing = float(rng.uniform(angles[4], angles[-5]))
        scans[f, np.abs(angles - bearing) < math.radians(2.5)] = 3.0
        polar.append(np.array([[3.0, bearing]]))
        xy.append(np.array([[3.0 * math.cos(bearing), 3.0 * math.sin(bearing)]]))
    return FrameSplit(scans, np.zeros((frames, 3), np.float32), np.zeros(frames, int), np.arange(frames), polar, xy,
                      [()] * frames, time=np.arange(frames) / 10.0)


class TestAStep2RunOnTheCropScoredOnTheCircle:
    def test_the_crop_trained_weights_score_the_full_circle(self, monkeypatch, tmp_path):
        import json

        import train_takheliped
        from train_takheliped import build_parser
        crop = {name: _frame_split(64, crop_angles(), 8, seed) for seed, name in enumerate(("train", "val", "test"))}
        circle = _frame_split(360, RAY_ANGLES, 8, 7)
        monkeypatch.setattr(train_takheliped, "load_frames",
                            lambda name, mode, spec: circle if spec.name == "sixth-sense-circle" else crop[name])
        monkeypatch.setattr(train_takheliped, "detect_device", lambda: ("cpu", False))
        run = tmp_path / "run"
        train_takheliped.train_calibration(build_parser().parse_args([
            "step2", "--dataset", "sixth-sense", "--max-range-m", "10", "--channels", "8", "16", "32", "--norm", "position",
            "--no-aggregator", "--kernel-size", "5", "--enclose", "0.5", "--batch", "4", "--max-epochs", "1", "--min-epochs", "0",
            "--eval-every", "0.5", "--val-frames", "4", "--eval-batch", "4", "--out-dir", str(run)]))
        out = tmp_path / "circle.json"
        train_takheliped.score_checkpoint(build_parser().parse_args([
            "score", "--dataset", "sixth-sense-circle", "--stage2", str(run / "step2_calibration.best.pth"),
            "--test-strides", "1", "--out", str(out)]))
        scored = json.loads(out.read_text(encoding="utf-8"))
        assert scored["dataset"] == "sixth-sense-circle" and 0.0 <= scored["strides"]["stride_1"]["ap"] <= 1.0


class TestTheTrainerReadsIt:
    def test_both_views_are_datasets_with_their_own_grid(self):
        from train_takheliped import DATASETS, build_parser
        crop, circle = DATASETS["sixth-sense"], DATASETS["sixth-sense-circle"]
        assert (crop.beams, crop.fov_deg, crop.rate_hz, crop.max_range_m) == (64, 64.0, 10.0, 10.0)
        np.testing.assert_array_equal(crop.angles(), crop_angles())
        assert circle.beams == 360 and circle.fov_deg == 360.0 and circle.sectors == 45
        assert build_parser().parse_args(["step2", "--dataset", "sixth-sense"]).dataset == "sixth-sense"

    def test_a_crop_is_not_a_circle_so_circular_padding_is_refused_on_it(self):
        from train_takheliped import DATASETS
        assert DATASETS["sixth-sense"].fov_deg < 359.0 <= DATASETS["sixth-sense-circle"].fov_deg

    def test_the_frames_pack_with_their_poses_and_people(self, recordings):
        from train_takheliped import DATASETS, frames_from_dataset
        split = frames_from_dataset(SixthSense_Dataset(recordings, split="train", verbose=False), DATASETS["sixth-sense"])
        assert split.scans.shape == (9 * 30, 64) and len(split.annotated) == 9 * 30
        assert all(len(p) == 1 for p in split.people_polar)
        np.testing.assert_array_equal(np.unique(split.start), np.arange(9) * 30)


class TestTheWindowView:
    """The full circle as input on every split, labelled inside the camera's window exactly as the crop is, in the
    sensor's own frame, each row carrying its window's axis: what stage 3 trains and scores inside (owner, 2026-12-04)."""

    def test_every_split_reads_the_full_circle(self, recordings):
        for split in ("train", "val", "test"):
            assert SixthSense_Dataset(recordings, split=split, view="window", verbose=False).scans[0].shape == (30, 360)

    def test_its_labels_are_the_crop_s_turned_back_into_the_sensor_frame(self, recordings):
        for split in ("train", "test"):
            crop = SixthSense_Dataset(recordings, split=split, verbose=False)
            window = SixthSense_Dataset(recordings, split=split, view="window", verbose=False)
            for mine, theirs, axis in zip(window.det_wp[0], crop.det_wp[0], window.windows[0]):
                assert len(mine) == len(theirs) == 1
                turned = np.angle(np.exp(1j * (mine[:, 1] - axis)))
                np.testing.assert_allclose(np.stack([mine[:, 0], turned], 1), theirs, atol=1e-5)

    def test_each_row_carries_its_window_s_axis(self, recordings):
        ds = SixthSense_Dataset(recordings, split="train", view="window", verbose=False)
        with h5py.File(recordings / "corridor" / f"{SIXTH_SENSE_SPLITS['train'][0]}.h5", "r") as f:
            mask = f["camera_fov_mask"][:]
        np.testing.assert_allclose(ds.windows[0], [crop_window(c)[1] for c in mask_centre(mask)], atol=1e-6)

    def test_its_pose_is_the_robot_s_not_turned_by_the_window(self, recordings):
        ds = SixthSense_Dataset(recordings, split="train", view="window", verbose=False)
        raw = 7 + 3 + ODOMETRY_LAG
        np.testing.assert_allclose(ds.odoms[0]["xya"][7], [0.1 * raw, 0.0, 0.02 * raw], atol=1e-5)

    def test_the_other_views_carry_no_window(self, recordings):
        assert SixthSense_Dataset(recordings, split="train", verbose=False).windows is None
        assert SixthSense_Dataset(recordings, split="test", view="circle", verbose=False).windows is None
