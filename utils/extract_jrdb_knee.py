"""
Extract a knee-height 2D scan from JRDB's two Velodynes into DROW's per-recording format: Li2Former's JRDB input.

Li2Former (its Section IV-A1) reads JRDB not from the robot's 2D lasers but from "a 10 cm horizontal slice around
human knee position" of the 3D point clouds, as a 360 deg scan, and ignores labels under four points. Which height,
which sensor and which binning are in neither the paper nor its code, so they are chosen here:

  - both Velodynes, each moved into the 3D labels' frame by its yaw from `calibration/defaults.yaml` and then its
    translation from there subtracted -- the file's transform is lidar to camera, and that this order and sign put the
    returns inside the label boxes was measured (memory/data-model.md);
  - the floor at one height in the robot's frame, -0.925 m, since the robot stands on it: the median over JRDB's 27
    recordings of the lower Velodyne's floor, measured from its returns. The two sensors agree within 3 cm in 25 of
    them and the lower one reads -0.905 to -0.965 m in 24, but three outdoor recordings read 7-13 cm lower, a meeting
    room's tables hid the floor from the upper sensor (-0.195 m) and in another the upper reads 14 cm under the lower,
    so each recording's estimate is reported, not cut at. The label boxes are no guide: their bottoms sit ~19 cm above
    the floor;
  - the band 0.45-0.55 m above that floor, and in it the nearest return on each of the 1,091 bearings of DR-SPAAM's
    grid, so the slice drops into everything the laser's partition uses; an empty bearing reads the laser's 26.0 m
    marker, a return past the 25 m limit is read as none, as the laser's are;
  - one scan per point-cloud frame with both clouds, at the frame's time, and the frame's own labels as range and
    bearing in that frame, so nothing is matched across sensors in time; every label is written, and which are ground
    truth is the loader's rule, Li2Former's four returns (the `knee-slice` partition);
  - the wheels' odometry interpolated to each scan, as for the laser.

Run from the repository root, after utils/unpack_jrdb.py:

    .venv/Scripts/python.exe utils/extract_jrdb_knee.py            # every split of JRDB_SPLITS, skipping what exists
    .venv/Scripts/python.exe utils/extract_jrdb_knee.py --force    # rewrite them all

Each file is written under a temporary name and renamed once complete, so a recording whose three files exist is
finished and is skipped, and an interrupted run resumes at the recording it stopped in.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from rosbags.rosbag1 import Reader

from extract_jrdb import DEFAULT_SOURCE, ODOMETRY_TOPIC, OUTPUTS, STORE, _seconds, odometry_at, write_recording
from takheliped.datasets.jrdb_dataset import JRDB_SPLITS, KNEE_SLICE_PATH, N_BEAMS

#: Each Velodyne's yaw and vertical translation in `calibration/defaults.yaml` (its x and y translations are zero).
VELODYNES: Dict[str, Tuple[float, float]] = {"upper_velodyne": (0.085, -0.33529), "lower_velodyne": (0.0, 0.13511)}
#: The floor's height in the 3D labels' frame (the docstring), and the knee band above it.
FLOOR_M = -0.925
BAND_M = (0.45, 0.55)
NO_RETURN_M = 26.0
#: The floor is looked for among returns this far out horizontally: nearer, a sensor sees the robot itself.
FLOOR_RANGE_M = (1.0, 10.0)
FLOOR_BIN_M = 0.01
#: The floor is the lowest height holding at least this share of the most crowded height, so table tops and seats,
#: which can outnumber it, are passed over.
FLOOR_SHARE = 0.25
FLOOR_FRAMES = 50


def to_label_frame(points: np.ndarray, sensor: str) -> np.ndarray:
    """`points` `[P, 3]` of one Velodyne, in the 3D labels' frame: rotated by its yaw, then its translation subtracted."""
    yaw, dz = VELODYNES[sensor]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.c_[c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1], points[:, 2] - dz]


def floor_height(points: np.ndarray) -> float:
    """The floor's height under `points` `[P, 3]`: the lowest crowded height among returns `FLOOR_RANGE_M` out."""
    r = np.hypot(points[:, 0], points[:, 1])
    z = points[(r >= FLOOR_RANGE_M[0]) & (r < FLOOR_RANGE_M[1]), 2]
    counts, edges = np.histogram(z, bins=np.arange(-3.0, 1.0 + FLOOR_BIN_M / 2, FLOOR_BIN_M))
    lowest = int(np.nonzero(counts >= FLOOR_SHARE * counts.max())[0][0])
    return float(edges[lowest] + FLOOR_BIN_M / 2)


def knee_scan(points: np.ndarray, floor: float) -> np.ndarray:
    """`[N_BEAMS]` ranges: the nearest return of `points` `[P, 3]` in the knee band above `floor` on each bearing of
    `jrdb_laser_angles`, `NO_RETURN_M` where there is none."""
    band = points[(points[:, 2] > floor + BAND_M[0]) & (points[:, 2] < floor + BAND_M[1])]
    scan = np.full(N_BEAMS, NO_RETURN_M, np.float32)
    beam = np.rint((np.arctan2(band[:, 1], band[:, 0]) + np.pi) / (2 * np.pi) * (N_BEAMS - 1)).astype(np.int64)
    np.minimum.at(scan, beam, np.hypot(band[:, 0], band[:, 1]).astype(np.float32))
    return scan


def label_polar(boxes: Sequence[Mapping]) -> np.ndarray:
    """One frame's box centres as `[K, 2]` (range, bearing), in the labels' own frame, which is the slice's."""
    xy = np.array([[b["box"]["cx"], b["box"]["cy"]] for b in boxes], np.float64).reshape(-1, 2)
    return np.stack([np.hypot(xy[:, 0], xy[:, 1]), np.arctan2(xy[:, 1], xy[:, 0])], 1)


def _points(msg) -> np.ndarray:
    """A PointCloud2's finite x, y, z as `[P, 3]`."""
    offset = {f.name: f.offset for f in msg.fields}
    raw = np.frombuffer(bytes(msg.data), np.uint8).reshape(-1, msg.point_step)
    p = np.stack([raw[:, offset[k]:offset[k] + 4].copy().view(np.float32).ravel() for k in "xyz"], 1)
    return p[np.isfinite(p).all(1)]


def _clouds(reader: Reader, frame_of: Mapping[Tuple[str, float], int], limit: int = 0):
    """Each Velodyne message that belongs to a frame, as (frame index, sensor, points in the label frame); with `limit`,
    stops once every sensor has given that many."""
    topics = {f"{sensor}/velodyne_points": sensor for sensor in VELODYNES}
    seen = dict.fromkeys(VELODYNES, 0)
    for connection, _, raw in reader.messages(connections=[c for c in reader.connections if c.topic in topics]):
        msg = STORE.deserialize_ros1(raw, connection.msgtype)
        sensor = topics[connection.topic]
        frame = frame_of.get((sensor, round(_seconds(msg.header.stamp), 4)))
        if frame is None:
            continue
        yield frame, sensor, to_label_frame(_points(msg), sensor)
        seen[sensor] += 1
        if limit and min(seen.values()) >= limit:
            return


def read_recording(bag: Path, frames: Sequence[Mapping]) -> Tuple[np.ndarray, np.ndarray, List[int], Dict[str, float], np.ndarray, np.ndarray]:
    """The slice of every frame of `frames` (frames_pc.json) with both clouds: their times, scans `[N, N_BEAMS]`, which
    frames they are, the floor each sensor measures here (reported, not cut at), and the wheels' odometry."""
    frame_of = {(pc["name"], round(pc["timestamp"], 4)): k for k, f in enumerate(frames) for pc in f["pointclouds"]}
    with Reader(bag) as reader:
        sample: Dict[str, List[np.ndarray]] = {sensor: [] for sensor in VELODYNES}
        for _, sensor, points in _clouds(reader, frame_of, FLOOR_FRAMES):
            sample[sensor].append(points)
        floors = {sensor: floor_height(np.concatenate(p)) for sensor, p in sample.items()}
        pending: Dict[int, Dict[str, np.ndarray]] = {}
        slices: Dict[int, np.ndarray] = {}
        for frame, sensor, points in _clouds(reader, frame_of):
            pending.setdefault(frame, {})[sensor] = knee_scan(points, FLOOR_M)
            if len(pending[frame]) == len(VELODYNES):
                slices[frame] = np.minimum.reduce(list(pending.pop(frame).values()))
        odom_t, odom = [], []
        for connection, _, raw in reader.messages(connections=[c for c in reader.connections if c.topic == ODOMETRY_TOPIC]):
            msg = STORE.deserialize_ros1(raw, connection.msgtype)
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            odom_t.append(_seconds(msg.header.stamp))
            odom.append((p.x, p.y, np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))))
    kept = sorted(slices)
    order = np.argsort(odom_t, kind="stable")
    return (np.array([frames[k]["timestamp"] for k in kept], np.float64), np.stack([slices[k] for k in kept]), kept, floors,
            np.asarray(odom_t)[order], np.asarray(odom, np.float64)[order])


def extract(source: Path, dest: Path, splits: Mapping[str, Sequence[str]] = JRDB_SPLITS, force: bool = False) -> List[Dict]:
    """Every recording of `splits` from `source` into `dest/<split>/`; one summary per recording, in order."""
    summaries = []
    for split, names in splits.items():
        for name in names:
            directory = dest / split
            if not force and all((directory / f"{name}{suffix}").is_file() for suffix in OUTPUTS):
                summaries.append(dict(name=name, split=split, skipped=True))
                print(f"{split:5s} {name}: already extracted", flush=True)
                continue
            start = time.monotonic()
            frames = json.loads((source / "timestamps" / name / "frames_pc.json").read_text())["data"]
            labels = json.loads((source / "labels" / "labels_3d" / f"{name}.json").read_text())["labels"]
            scan_t, scans, kept, floors, odom_t, odom = read_recording(source / "rosbags" / f"{name}.bag", frames)
            people = {i: label_polar(labels[pcd]) for i, k in enumerate(kept)
                      if (pcd := Path(frames[k]["pointclouds"][0]["url"]).name) in labels}
            write_recording(directory, name, scan_t, scans, odometry_at(scan_t, odom_t, odom), people)
            filled = float(np.mean(scans < NO_RETURN_M))
            summary = dict(name=name, split=split, skipped=False, frames=len(frames), scans=len(scans), labelled_scans=len(people),
                           labelled_frames=len(labels), floors_m={s: round(f, 3) for s, f in floors.items()},
                           bearings_filled=round(filled, 4), seconds=round(time.monotonic() - start, 1))
            summaries.append(summary)
            print(f"{split:5s} {name}: {len(scans)} of {len(frames)} frames with both clouds, {len(people)} of {len(labels)} "
                  f"labelled frames kept, floors measured {summary['floors_m']}, {100 * filled:.1f}% of bearings filled, "
                  f"{summary['seconds']:.0f} s", flush=True)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="the unpacked train_dataset/ (default: %(default)s)")
    parser.add_argument("--dest", type=Path, default=KNEE_SLICE_PATH, help="where the split directories go (default: %(default)s)")
    parser.add_argument("--force", action="store_true", help="extract recordings whose files already exist")
    args = parser.parse_args()
    summaries = extract(args.source, args.dest, force=args.force)
    (args.dest / "extract_summary.json").write_text(json.dumps(summaries, indent=1))
    done = [s for s in summaries if not s["skipped"]]
    print(f"done: {len(done)} extracted, {len(summaries) - len(done)} already there; summary in {args.dest / 'extract_summary.json'}")


if __name__ == "__main__":
    main()
