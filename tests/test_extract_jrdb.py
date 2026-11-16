"""`utils/extract_jrdb.py`: JRDB's rosbags and 3D labels into DROW's per-recording format, the way DR-SPAAM reads them.

Built on a synthetic recording -- a real ROS1 bag with `segway/scan_multi` and the wheel odometry, plus a
`labels_3d` file and `frames_pc.json` -- so every DR-SPAAM choice the extractor makes is checked on numbers that
can be worked out by hand: the merged scan as recorded, each labelled frame on the scan nearest in time, and each
label rotated into the laser's frame by DR-SPAAM's `pi / 120`.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from extract_jrdb import LABEL_TO_LASER_YAW, LASER_TOPIC, ODOMETRY_TOPIC, extract  # noqa: E402

NAME = "synthetic-2019-01-01_0"
T0 = 1_550_000_000.0
PERIOD = 1 / 15
SCANS = 6
STORE = get_typestore(Stores.ROS1_NOETIC)
T = STORE.types


def _header(seq, t, frame):
    return T["std_msgs/msg/Header"](seq=seq, stamp=T["builtin_interfaces/msg/Time"](sec=int(t), nanosec=int(round((t % 1) * 1e9))),
                                    frame_id=frame)


def _odometry(seq, t):
    """The base drives along x at 1 m/s and turns at 0.5 rad/s."""
    s = t - T0
    yaw = 0.5 * s
    pose = T["geometry_msgs/msg/Pose"](position=T["geometry_msgs/msg/Point"](x=s, y=0.0, z=0.0),
                                       orientation=T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=np.sin(yaw / 2), w=np.cos(yaw / 2)))
    zero = T["geometry_msgs/msg/Vector3"](x=0.0, y=0.0, z=0.0)
    return T["nav_msgs/msg/Odometry"](
        header=_header(seq, t, "odom"), child_frame_id="base_link",
        pose=T["geometry_msgs/msg/PoseWithCovariance"](pose=pose, covariance=np.zeros(36)),
        twist=T["geometry_msgs/msg/TwistWithCovariance"](twist=T["geometry_msgs/msg/Twist"](linear=zero, angular=zero), covariance=np.zeros(36)))


def _scan(seq, t):
    """Every return missing (26.0 m) except beam 0, which reads 1 + seq so each scan can be told apart."""
    ranges = np.full(1091, 26.0, np.float32)
    ranges[0] = 1.0 + seq
    return T["sensor_msgs/msg/LaserScan"](header=_header(seq, t, "base_link"), angle_min=-np.pi, angle_max=np.pi,
                                          angle_increment=2 * np.pi / 1090, time_increment=0.0, scan_time=PERIOD,
                                          range_min=0.05, range_max=25.0, ranges=ranges, intensities=np.zeros(0, np.float32))


def _box(cx, cy):
    return {"box": {"cx": cx, "cy": cy, "cz": 0.0, "h": 1.7, "l": 0.5, "w": 0.5, "rot_z": 0.0}, "label_id": "pedestrian:1",
            "attributes": {"no_eval": False, "distance": float(np.hypot(cx, cy)), "num_points": 50, "interpolated": False}}


#: Three labelled frames: frame 0 lands on scan 0, frames 1 and 2 both nearest scan 1 -- frame 1 is the nearer and wins.
FRAMES = {"000000.pcd": (T0 + 0.010, [_box(3.0, 0.0)]),
          "000001.pcd": (T0 + PERIOD + 0.005, [_box(2.0, 1.0), _box(0.0, -4.0)]),
          "000002.pcd": (T0 + PERIOD + 0.020, [_box(9.0, 9.0)])}


@pytest.fixture()
def source(tmp_path):
    root = tmp_path / "train_dataset"
    (root / "rosbags").mkdir(parents=True)
    with Writer(root / "rosbags" / f"{NAME}.bag") as writer:
        scan = writer.add_connection(LASER_TOPIC, "sensor_msgs/msg/LaserScan", typestore=STORE)
        odom = writer.add_connection(ODOMETRY_TOPIC, "nav_msgs/msg/Odometry", typestore=STORE)
        stream = [(T0 - 0.05 + 0.01 * k, odom, _odometry, k) for k in range(60)]
        stream += [(T0 + i * PERIOD, scan, _scan, i) for i in range(SCANS)]
        for t, connection, build, seq in sorted(stream, key=lambda item: item[0]):
            msg = build(seq, t)
            writer.write(connection, int(round(t * 1e9)), STORE.serialize_ros1(msg, msg.__msgtype__))
    (root / "labels" / "labels_3d").mkdir(parents=True)
    (root / "labels" / "labels_3d" / f"{NAME}.json").write_text(json.dumps({"labels": {k: v[1] for k, v in FRAMES.items()}}))
    (root / "timestamps" / NAME).mkdir(parents=True)
    pcs = [{"pointclouds": [{"url": f"/somewhere/{NAME}/{k}", "name": "upper_velodyne", "timestamp": t}], "timestamp": t}
           for k, (t, _) in sorted(FRAMES.items())]
    (root / "timestamps" / NAME / "frames_pc.json").write_text(json.dumps({"data": pcs}))
    return root


def _rows(path):
    return [line.split(",", 2 if path.suffix == ".wp" else -1) for line in path.read_text().splitlines()]


class TestTheFilesItWrites:
    def test_one_csv_row_per_scan_with_time_from_the_first_scan(self, source, tmp_path):
        extract(source, tmp_path / "out", {"train": (NAME,)})
        rows = (tmp_path / "out" / "train" / f"{NAME}.bag.csv").read_text().splitlines()
        assert len(rows) == SCANS
        values = np.array([[float(v) for v in row.split(",")] for row in rows])
        assert values.shape == (SCANS, 2 + 1091)
        assert np.array_equal(values[:, 0], np.arange(SCANS))
        assert np.allclose(values[:, 1], np.arange(SCANS) * PERIOD, atol=1e-4)
        assert np.allclose(values[:, 2], 1.0 + np.arange(SCANS)) and np.all(values[:, 3:] == 26.0)

    def test_odometry_is_the_wheels_pose_at_each_scans_time(self, source, tmp_path):
        extract(source, tmp_path / "out", {"train": (NAME,)})
        odom = np.loadtxt(tmp_path / "out" / "train" / f"{NAME}.bag.odom2", delimiter=",")
        s = np.arange(SCANS) * PERIOD
        assert np.array_equal(odom[:, 0], np.arange(SCANS))
        assert np.allclose(odom[:, 2:], np.stack([s, np.zeros(SCANS), 0.5 * s], 1), atol=1e-3)

    def test_each_labelled_frame_lands_on_its_nearest_scan_rotated_by_pi_over_120(self, source, tmp_path):
        assert LABEL_TO_LASER_YAW == pytest.approx(-np.pi / 120)
        extract(source, tmp_path / "out", {"train": (NAME,)})
        lines = (tmp_path / "out" / "train" / f"{NAME}.bag.wp").read_text().splitlines()
        people = {int(line.split(",", 1)[0]): np.array(json.loads(line.split(",", 1)[1])) for line in lines}
        assert sorted(people) == [0, 1], "frame 2 shares scan 1 with the nearer frame 1 and is dropped"

        def polar(cx, cy):
            x = cx * np.cos(LABEL_TO_LASER_YAW) - cy * np.sin(LABEL_TO_LASER_YAW)
            y = cx * np.sin(LABEL_TO_LASER_YAW) + cy * np.cos(LABEL_TO_LASER_YAW)
            return [np.hypot(x, y), np.arctan2(y, x)]

        assert np.allclose(people[0], [polar(3.0, 0.0)])
        assert np.allclose(people[1], [polar(2.0, 1.0), polar(0.0, -4.0)])

    def test_the_summary_counts_what_was_dropped(self, source, tmp_path):
        (summary,) = extract(source, tmp_path / "out", {"train": (NAME,)})
        assert (summary["name"], summary["split"], summary["scans"], summary["frames"], summary["kept"], summary["shared_scan"]) == \
               (NAME, "train", SCANS, 3, 2, 1)
        assert summary["max_gap_s"] == pytest.approx(0.020, abs=1e-6), "over every labelled frame, the dropped one included"


class TestARerun:
    def test_a_recording_already_extracted_is_skipped(self, source, tmp_path):
        extract(source, tmp_path / "out", {"train": (NAME,)})
        (again,) = extract(source, tmp_path / "out", {"train": (NAME,)})
        assert again["skipped"] is True

    def test_force_extracts_it_again(self, source, tmp_path):
        extract(source, tmp_path / "out", {"train": (NAME,)})
        (again,) = extract(source, tmp_path / "out", {"train": (NAME,)}, force=True)
        assert again["skipped"] is False and again["kept"] == 2

    def test_a_split_names_only_recordings_on_disk(self, source, tmp_path):
        with pytest.raises(FileNotFoundError, match="missing-2019-01-01_0"):
            extract(source, tmp_path / "out", {"train": (NAME, "missing-2019-01-01_0")})
