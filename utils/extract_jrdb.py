"""
Extract JRDB's merged 2D laser, wheel odometry and 3D labels from the rosbags into DROW's per-recording format.

JRDB publishes its laser only inside the rosbags. This reads each recording once, following DR-SPAAM's
`bin/setup_jrdb_dataset.py` and `JRDBHandle`, and writes what `JRDB_Dataset` reads:

  - the scan is `segway/scan_multi`, the robot's front and rear lasers merged onto one 1,091-beam ring, as recorded;
  - each labelled Velodyne frame goes on the laser scan nearest it in time; where two land on one scan, the nearer
    keeps it;
  - a label's box centre is rotated into the laser's frame by DR-SPAAM's pi / 120, which a fit against the scans
    confirms (memory/data-model.md), and written as range and bearing;
  - the odometry, which DR-SPAAM does not use and this project's room frame does, is the wheels' pose interpolated
    to each scan's time.

Every label is written; which ones are ground truth is the loader's visibility rule, so changing that rule never
means reading 46 GB of bags again. Nothing is mirrored: DR-SPAAM flips the y axis to reuse DROW's code, which here
would also have to mirror the odometry the room frame reads.

Run from the repository root, after utils/unpack_jrdb.py:

    .venv/Scripts/python.exe -I utils/extract_jrdb.py            # every split of JRDB_SPLITS, skipping what exists
    .venv/Scripts/python.exe -I utils/extract_jrdb.py --force    # rewrite them all

--source is the unpacked train_dataset/, --dest the directory JRDB_Dataset reads. Each file is written under a
temporary name and renamed once complete, so a recording whose three files exist is finished and is skipped: an
interrupted run resumes at the recording it stopped in.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

from takheliped.datasets.jrdb_dataset import JRDB_SPLITS, N_BEAMS
from takheliped.utils.file_utils import JRDB_DATA_PATH

LASER_TOPIC = "segway/scan_multi"
ODOMETRY_TOPIC = "segway/feedback/wheel_odometry"
#: labels_3d -> the laser's frame: DR-SPAAM's `transform_pts_base_to_laser`, a rotation by -pi / 120 about the vertical.
LABEL_TO_LASER_YAW = -np.pi / 120

LIBRARY = Path(__file__).resolve().parents[1] / "library" / "takheliped"
DEFAULT_SOURCE = LIBRARY / JRDB_DATA_PATH / "train_dataset"
DEFAULT_DEST = LIBRARY / JRDB_DATA_PATH
OUTPUTS = (".bag.csv", ".bag.odom2", ".bag.wp")
STORE = get_typestore(Stores.ROS1_NOETIC)


def _seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def read_bag(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`LASER_TOPIC`'s scan times and ranges `[N, 1091]`, and `ODOMETRY_TOPIC`'s times and poses `[M, 3]` (x, y, yaw),
    each by its header stamp and in time order."""
    scan_t, scans, odom_t, odom = [], [], [], []
    with Reader(path) as reader:
        wanted = [c for c in reader.connections if c.topic in (LASER_TOPIC, ODOMETRY_TOPIC)]
        for topic in (LASER_TOPIC, ODOMETRY_TOPIC):
            if topic not in {c.topic for c in wanted}:
                raise ValueError(f"{path.name} has no {topic}")
        for connection, _, raw in reader.messages(connections=wanted):
            msg = STORE.deserialize_ros1(raw, connection.msgtype)
            if connection.topic == LASER_TOPIC:
                if len(msg.ranges) != N_BEAMS:
                    raise ValueError(f"{path.name}: a {LASER_TOPIC} scan of {len(msg.ranges)} beams, not {N_BEAMS}")
                scan_t.append(_seconds(msg.header.stamp))
                scans.append(np.asarray(msg.ranges, np.float32))
            else:
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                odom_t.append(_seconds(msg.header.stamp))
                odom.append((p.x, p.y, np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))))
    scan_order, odom_order = np.argsort(scan_t, kind="stable"), np.argsort(odom_t, kind="stable")
    return (np.asarray(scan_t)[scan_order], np.stack(scans)[scan_order],
            np.asarray(odom_t)[odom_order], np.asarray(odom, np.float64)[odom_order])


def odometry_at(times: np.ndarray, odom_t: np.ndarray, odom: np.ndarray) -> np.ndarray:
    """The pose `[N, 3]` at each of `times`, interpolated linearly; the heading through its unwrapped angle."""
    yaw = np.interp(times, odom_t, np.unwrap(odom[:, 2]))
    return np.stack([np.interp(times, odom_t, odom[:, 0]), np.interp(times, odom_t, odom[:, 1]),
                     np.angle(np.exp(1j * yaw))], 1)


def box_polar(boxes: Sequence[Mapping]) -> np.ndarray:
    """One labelled frame's box centres as `[K, 2]` (range, bearing) in the laser's frame, in the file's box order.

    The one place this arithmetic lives: `utils/trajectory_predictability.py` finds each written row's frame by
    recomputing exactly these values."""
    cos, sin = np.cos(LABEL_TO_LASER_YAW), np.sin(LABEL_TO_LASER_YAW)
    xy = np.array([[b["box"]["cx"], b["box"]["cy"]] for b in boxes], np.float64).reshape(-1, 2)
    x, y = cos * xy[:, 0] - sin * xy[:, 1], sin * xy[:, 0] + cos * xy[:, 1]
    return np.stack([np.hypot(x, y), np.arctan2(y, x)], 1)


def labels_on_scans(labels: Mapping[str, list], frame_times: Mapping[str, float],
                    scan_t: np.ndarray) -> Tuple[Dict[int, np.ndarray], Dict[str, float]]:
    """Each labelled frame's boxes as (range, bearing) in the laser's frame, on the scan nearest the frame in time.

    Where two frames are nearest one scan, the nearer keeps it. Returns the people per scan index and the counts:
    labelled frames, frames kept, frames that lost a shared scan, and the largest frame-to-scan gap of any frame."""
    nearest: Dict[int, Tuple[float, np.ndarray]] = {}
    gaps = []
    for name, boxes in labels.items():
        t = frame_times[name]
        i = int(np.argmin(np.abs(scan_t - t)))
        gap = abs(float(scan_t[i]) - t)
        gaps.append(gap)
        if i not in nearest or gap < nearest[i][0]:
            nearest[i] = (gap, box_polar(boxes))
    stats = dict(frames=len(labels), kept=len(nearest), shared_scan=len(labels) - len(nearest),
                 max_gap_s=max(gaps) if gaps else float("nan"))
    return {i: people for i, (_, people) in nearest.items()}, stats


def _write(path: Path, lines) -> None:
    """`lines` to `path`, through a temporary name so a file under its final name is always complete."""
    part = path.with_name(path.name + ".part")
    with part.open("w", newline="\n") as stream:
        stream.writelines(lines)
    part.replace(path)


def write_recording(directory: Path, name: str, scan_t: np.ndarray, scans: np.ndarray, pose: np.ndarray,
                    people: Mapping[int, np.ndarray]) -> None:
    """DROW's three files: one scan row and one pose row per scan, and one label row per labelled scan."""
    directory.mkdir(parents=True, exist_ok=True)
    t = scan_t - scan_t[0]
    _write(directory / f"{name}.bag.csv",
           (f"{i},{t[i]:.4f}," + ",".join(f"{r:.3f}" for r in scans[i]) + "\n" for i in range(len(scans))))
    _write(directory / f"{name}.bag.odom2",
           (f"{i},{t[i]:.4f},{x:.4f},{y:.4f},{a:.5f}\n" for i, (x, y, a) in enumerate(pose)))
    _write(directory / f"{name}.bag.wp", (f"{i},{json.dumps(people[i].tolist())}\n" for i in sorted(people)))


def extract(source: Path, dest: Path, splits: Mapping[str, Sequence[str]] = JRDB_SPLITS, force: bool = False) -> List[Dict]:
    """Every recording of `splits` from `source` into `dest/<split>/`; one summary per recording, in order."""
    missing = [n for names in splits.values() for n in names if not (source / "rosbags" / f"{n}.bag").is_file()]
    if missing:
        raise FileNotFoundError(f"not in {source / 'rosbags'}: {', '.join(missing)}")
    summaries = []
    for split, names in splits.items():
        for name in names:
            directory = dest / split
            if not force and all((directory / f"{name}{suffix}").is_file() for suffix in OUTPUTS):
                summaries.append(dict(name=name, split=split, skipped=True))
                print(f"{split:5s} {name}: already extracted", flush=True)
                continue
            start = time.monotonic()
            scan_t, scans, odom_t, odom = read_bag(source / "rosbags" / f"{name}.bag")
            labels = json.loads((source / "labels" / "labels_3d" / f"{name}.json").read_text())["labels"]
            frames = json.loads((source / "timestamps" / name / "frames_pc.json").read_text())["data"]
            frame_times = {Path(f["pointclouds"][0]["url"]).name: f["timestamp"] for f in frames}
            people, stats = labels_on_scans(labels, frame_times, scan_t)
            write_recording(directory, name, scan_t, scans, odometry_at(scan_t, odom_t, odom), people)
            summary = dict(name=name, split=split, skipped=False, scans=len(scan_t), **stats,
                           odometry_span_s=(float(odom_t[0] - scan_t[0]), float(odom_t[-1] - scan_t[-1])),
                           seconds=round(time.monotonic() - start, 1))
            summaries.append(summary)
            print(f"{split:5s} {name}: {summary['scans']} scans, {stats['kept']} of {stats['frames']} labelled frames kept "
                  f"({stats['shared_scan']} shared a scan), largest gap {1e3 * stats['max_gap_s']:.1f} ms, "
                  f"{summary['seconds']:.0f} s", flush=True)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="the unpacked train_dataset/ (default: %(default)s)")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="where the split directories go (default: %(default)s)")
    parser.add_argument("--force", action="store_true", help="extract recordings whose files already exist")
    args = parser.parse_args()
    summaries = extract(args.source, args.dest, force=args.force)
    (args.dest / "extract_summary.json").write_text(json.dumps(summaries, indent=1))
    done = [s for s in summaries if not s["skipped"]]
    print(f"done: {len(done)} extracted, {len(summaries) - len(done)} already there; summary in {args.dest / 'extract_summary.json'}")


if __name__ == "__main__":
    main()
