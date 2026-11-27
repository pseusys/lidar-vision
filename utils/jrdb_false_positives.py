#!/usr/bin/env python3
"""What JRDB's false positives on no one sit on, read against the panorama and the Velodyne clouds.

A JRDB false positive "on no one" has no label, seen or unseen, within 1 m (`jrdb_visibility.py`). Each is given two
cues from the test recordings' own rosbags, which carry the stitched 360-degree panorama and both Velodynes:

- **the panorama**: does its bearing fall inside a 2D person box (`labels_2d_stitched`)? A box whose person has no 3D
  label in the frame, and whose height fits a person at the detection's range, is a person JRDB labelled in 2D only.
  A box whose person is 3D-labelled elsewhere puts the detection on that person's bearing at another depth;
- **the clouds**: how tall is what stands within 0.25 m of it, above the floor? A person reaches 1.2-2 m, a table or a
  chair under 1.2 m, and nothing above 0.2 m means the laser's return is the only thing there.

Both mappings are fitted and checked on the labelled people first, and the sort refuses to run if either fails: the
bearing-to-column map against each 3D label's own 2D box (same `label_id`), the cloud's transform against the points
standing on each seen label. Each share is read beside its chance: the panorama's share covered by boxes.

A stratified sample is rendered for the owner to read by eye: the panorama around the detection with the boxes drawn,
beside the laser's top-down view.

    python jrdb_false_positives.py --stage2 <run>/step2_calibration.best.pth --memory <step3a best> \\
        --cutout ../checkpoints_jrdb/drow_t1_drspaam_jrdb.pth --out ../results/jrdb_false_positives.json
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

UTILS = Path(__file__).resolve().parent
REPO = UTILS.parent
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

#: The stitched panorama (`calibration/defaults.yaml`): a cylinder, 3760 columns round the full circle.
WIDTH = 3760
FOCAL = WIDTH / (2 * math.pi)
PERSON_M = 1.7
#: A 2D box fits a person at the detection's range when its height is within this factor of a person's there.
HEIGHT_FACTOR = 2.0
NEAR_M = 0.25
TALL_M = 1.2
LOW_M = 0.2
#: The fits must hold on the labelled people before anything is sorted.
COLUMN_LIMIT_PX = 20.0
CLOUD_HEIGHT_LIMIT_M = 0.35
STITCHED_TOPIC = "ros_indigosdk_node/stitched_image0/compressed"
CLOUD_TOPICS = ("upper_velodyne/velodyne_points", "lower_velodyne/velodyne_points")
CATEGORIES = ("a person labelled in 2D only", "on a labelled person's bearing, at another depth", "a tall structure",
              "a low object", "nothing above the laser")


def column(bearing, sign: int, offset: float, width: int = WIDTH):
    """The panorama column of a laser bearing (radians, counter-clockwise from forward)."""
    return (offset + sign * width / (2 * math.pi) * np.asarray(bearing, np.float64)) % width


def _circular(values: np.ndarray, width: int) -> Tuple[float, np.ndarray]:
    angle = 2 * np.pi * np.asarray(values, np.float64) / width
    mean = float(np.angle(np.exp(1j * angle).mean()) * width / (2 * np.pi)) % width
    gap = (np.asarray(values, np.float64) - mean + width / 2) % width - width / 2
    return mean, gap


def fit_columns(bearings, columns, width: int = WIDTH) -> Tuple[int, float, float]:
    """The sign and offset mapping bearings to panorama columns, and the median residual in pixels: the scale is the
    cylinder's own, so only the direction and where forward falls are fitted."""
    best = None
    for sign in (-1, 1):
        offset, gap = _circular(np.asarray(columns, np.float64) - sign * width / (2 * math.pi) * np.asarray(bearings, np.float64), width)
        residual = float(np.median(np.abs(gap)))
        if best is None or residual < best[2]:
            best = (sign, offset, residual)
    return best


def boxes_at(col: float, boxes: np.ndarray, width: int = WIDTH) -> np.ndarray:
    """Indices of the boxes `[K, 4]` (x, y, w, h) whose columns hold `col`, a box past the seam wrapping round."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    return np.flatnonzero((col - boxes[:, 0]) % width <= boxes[:, 2])


def expected_height_px(range_m: float, person_m: float = PERSON_M, width: int = WIDTH) -> float:
    """How many rows a standing person spans at `range_m` on the cylinder."""
    return width / (2 * math.pi) * 2 * math.atan(person_m / 2 / range_m)


def laser_bearing(xy: np.ndarray) -> np.ndarray:
    """Bearings of points in this project's Cartesian frame (x = -r sin(phi), y = r cos(phi))."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return np.arctan2(-xy[:, 0], xy[:, 1])


def parse_cloud(raw: bytes, fields: Sequence[Tuple[str, int]], point_step: int) -> np.ndarray:
    """A PointCloud2's x, y, z `[N, 3]` from its bytes, its (name, offset) fields and its point step, float32 each."""
    offsets = dict(fields)
    dtype = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3, "offsets": [offsets[k] for k in "xyz"], "itemsize": point_step})
    points = np.frombuffer(raw, dtype=dtype)
    return np.stack([points["x"], points["y"], points["z"]], 1).astype(np.float64)


def height_near(cloud: np.ndarray, xy: np.ndarray, radius: float, ground_z: float) -> Tuple[int, float]:
    """How many points stand within `radius` of `xy`, and the tallest one's height above `ground_z`."""
    near = np.hypot(cloud[:, 0] - xy[0], cloud[:, 1] - xy[1]) <= radius
    return (int(near.sum()), float(cloud[near, 2].max() - ground_z)) if near.any() else (0, 0.0)


def category(box_kind: Optional[str], n_points: int, height: float) -> str:
    """One false positive's category from its cues: the panorama first, then what the clouds show standing there."""
    if box_kind == "2d_only":
        return CATEGORIES[0]
    if box_kind == "labelled_elsewhere":
        return CATEGORIES[1]
    if n_points == 0 or height < LOW_M:
        return CATEGORIES[4]
    return CATEGORIES[2] if height >= TALL_M else CATEGORIES[3]


def stratified(items: Sequence[dict], per: int, seed: int = 0) -> List[dict]:
    """At most `per` items of each category, drawn reproducibly, in their original order."""
    rng = np.random.default_rng(seed)
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, item in enumerate(items):
        groups[item["category"]].append(i)
    kept = sorted(int(i) for key in sorted(groups) for i in rng.choice(groups[key], min(per, len(groups[key])), replace=False))
    return [items[i] for i in kept]


# ---- the real files ---------------------------------------------------------------------------------------------------

def _rotation(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def recording_frames(source: Path, recording: str, rows: Sequence[np.ndarray], scan_ids: Sequence[int]):
    """Each extracted label row's labelled frame stem ("000123"), by the row's exact `box_polar` values, as
    `trajectory_predictability.identities` finds them; an empty row has no content to match and gets None. Also the
    frame's 3D labels and 2D stitched boxes, and its point-cloud and image times."""
    from extract_jrdb import box_polar
    labels3 = json.loads((source / "labels" / "labels_3d" / f"{recording}.json").read_text())["labels"]
    labels2 = json.loads((source / "labels" / "labels_2d_stitched" / f"{recording}.json").read_text())["labels"]
    pc = json.loads((source / "timestamps" / recording / "frames_pc.json").read_text())["data"]
    img = json.loads((source / "timestamps" / recording / "frames_img.json").read_text())["data"]
    pc_time = {Path(f["pointclouds"][0]["url"]).stem: f["timestamp"] for f in pc}
    img_time = {Path(c["url"]).stem: c["timestamp"] for f in img for c in f["cameras"] if c["name"] == "stitched_image0"}
    ordered = sorted(labels3, key=lambda n: pc_time[Path(n).stem])
    values = [box_polar(labels3[n]) for n in ordered]
    stems, k = {}, 0
    for scan, row in zip(scan_ids, rows):
        if not len(row):
            stems[int(scan)] = None
            continue
        while k < len(ordered) and not (values[k].shape == row.shape and np.array_equal(values[k], row)):
            k += 1
        if k == len(ordered):
            raise ValueError(f"{recording}: a label row matches no labelled frame")
        stems[int(scan)] = Path(ordered[k]).stem
        k += 1
    frames = {}
    for name in ordered:
        stem = Path(name).stem
        boxes2 = labels2.get(f"{stem}.jpg", [])
        frames[stem] = dict(
            ids3=[b["label_id"] for b in labels3[name]], polar3=box_polar(labels3[name]),
            box3=np.array([[b["box"]["cx"], b["box"]["cy"], b["box"]["cz"], b["box"]["h"]] for b in labels3[name]], np.float64).reshape(-1, 4),
            ids2=[b["label_id"] for b in boxes2], boxes2=np.array([b["box"] for b in boxes2], np.float64).reshape(-1, 4),
            pc_time=pc_time[stem], img_time=img_time.get(stem))
    return stems, frames


def nearest_messages(bag: Path, topics: Sequence[str], times: Sequence[float]) -> Dict[str, Dict[float, Tuple[object, bytes]]]:
    """For each topic, the message received nearest each of `times` (seconds): (connection, raw bytes)."""
    from rosbags.rosbag1 import Reader
    wanted = np.sort(np.asarray(sorted(set(times)), np.float64))
    best: Dict[str, Dict[float, Tuple[float, object, bytes]]] = {t: {} for t in topics}
    with Reader(bag) as reader:
        connections = [c for c in reader.connections if c.topic in topics]
        for connection, stamp, raw in reader.messages(connections=connections):
            t = stamp * 1e-9
            i = int(np.clip(np.searchsorted(wanted, t), 1, len(wanted) - 1)) if len(wanted) > 1 else 0
            for j in {max(i - 1, 0), i}:
                gap = abs(t - wanted[j])
                held = best[connection.topic].get(float(wanted[j]))
                if held is None or gap < held[0]:
                    best[connection.topic][float(wanted[j])] = (gap, connection, raw)
    return {topic: {t: (c, raw) for t, (_, c, raw) in held.items()} for topic, held in best.items()}


def decode_cloud(connection, raw: bytes) -> np.ndarray:
    from extract_jrdb import STORE
    msg = STORE.deserialize_ros1(raw, connection.msgtype)
    points = parse_cloud(bytes(msg.data), [(f.name, f.offset) for f in msg.fields], msg.point_step)
    return points[np.isfinite(points).all(1)]


#: The Velodynes' mounts on the panorama's frame, the one `labels_3d` is in (`calibration/defaults.yaml`): a height
#: each and the upper one's yaw, whose sign the labelled people decide (`cloud_yaw`).
UPPER_Z, LOWER_Z, UPPER_YAW = -0.33529, 0.13511, 0.085


def merged_cloud(clouds: Sequence[np.ndarray], upper_yaw: float) -> np.ndarray:
    upper, lower = clouds
    return np.concatenate([upper @ _rotation(upper_yaw).T + [0, 0, UPPER_Z], lower + [0, 0, LOWER_Z]])


def label_heights(cloud: np.ndarray, frame: dict) -> List[Tuple[int, float, float]]:
    """For each 3D label: points within `NEAR_M` of its centre, the tallest's height above its own floor, its height."""
    out = []
    for cx, cy, cz, h in frame["box3"]:
        floor = cz - h / 2
        out.append((*height_near(cloud, np.array([cx, cy]), NEAR_M, floor), h))
    return out


def to_label_frame(xy_project: np.ndarray) -> np.ndarray:
    """Detections from this project's laser frame into `labels_3d`'s, undoing `extract_jrdb`'s rotation."""
    from extract_jrdb import LABEL_TO_LASER_YAW
    xy = np.asarray(xy_project, np.float64).reshape(-1, 2)
    x, y = xy[:, 1], -xy[:, 0]                                  # forward, left in the laser's frame
    c, s = math.cos(-LABEL_TO_LASER_YAW), math.sin(-LABEL_TO_LASER_YAW)
    return np.stack([c * x - s * y, s * x + c * y], 1)


def on_no_one(frames, hidden, threshold: float):
    """Per frame, the indices of detections at `threshold` or more that sit on no label within `BESIDE_M`."""
    from jrdb_visibility import BESIDE_M, RADII_M, _xy, assign
    from scipy.spatial.distance import cdist
    out = []
    for (scores, det, seen), unseen in zip(frames, hidden):
        kept = np.flatnonzero(np.asarray(scores).reshape(-1) >= threshold)
        det_k, seen, unseen = _xy(det)[kept], _xy(seen), _xy(unseen)
        to_seen, to_hidden = assign(det_k, seen, unseen, RADII_M[0])
        rest = ~to_seen & (to_hidden < 0)
        labels = np.concatenate([seen, unseen])
        near = cdist(det_k, labels).min(1) <= BESIDE_M if len(labels) else np.zeros(len(det_k), bool)
        out.append(kept[rest & ~near])
    return out


def main(argv=None) -> int:
    import torch
    from extract_jrdb import DEFAULT_SOURCE
    from jrdb_visibility import cutout_side, peak_f1_threshold, takheliped_sides, OPERATING_THRESHOLD, RADII_M
    from takheliped.datasets.jrdb_dataset import JRDB_Dataset
    from train_takheliped import detect_device

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", type=Path, required=True)
    ap.add_argument("--memory", type=Path, required=True)
    ap.add_argument("--cutout", type=Path)
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--sample", type=int, default=6, help="rendered false positives per category and detector")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "jrdb_false_positives.json")
    args = ap.parse_args(argv)

    device, _ = detect_device()
    order: Dict[str, List[int]] = {}
    sides = {"whole_detector": takheliped_sides(args.stage2, args.memory, "test", device, 32, 64, order_out=order)["whole_detector"]}
    ds = JRDB_Dataset(split="test", verbose=False)
    pairs = [(s, d) for s in range(len(ds.det_id)) for d in range(len(ds.det_id[s]))]
    where = {"whole_detector": [pairs[a] for a in order["whole_detector"]]}
    if args.cutout:
        cut_pairs: list = []
        sides["cutout"] = cutout_side(args.cutout, "test", "cpu", pairs_out=cut_pairs)
        where["cutout"] = cut_pairs
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # Each annotated row's labelled frame, and the frames' labels and times.
    stems, frames = {}, {}
    for s, name in enumerate(ds.filenames):
        recording = Path(name).name[:-len(".bag")]
        scan_ids, rows = JRDB_Dataset._load_det(name + ".wp")
        stems[s], frames[s] = recording_frames(args.source, recording, rows, scan_ids)

    # The bearing-to-column map, fitted and checked on every 3D label with its own 2D box.
    bearings, cols = [], []
    for s in frames:
        for f in frames[s].values():
            box_of = dict(zip(f["ids2"], f["boxes2"]))
            for label, (_, phi) in zip(f["ids3"], f["polar3"]):
                if label in box_of:
                    x, _, w, _ = box_of[label]
                    bearings.append(phi)
                    cols.append((x + w / 2) % WIDTH)
    sign, offset, residual = fit_columns(np.array(bearings), np.array(cols))
    print(f"column map on {len(bearings)} labelled people: sign {sign:+d}, forward at column {offset:.1f}, median residual "
          f"{residual:.1f} px", flush=True)
    if residual > COLUMN_LIMIT_PX:
        raise SystemExit(f"the bearing-to-column map misses the labelled people by {residual:.1f} px, over {COLUMN_LIMIT_PX}")

    result = dict(column_map=dict(sign=sign, offset=offset, median_residual_px=residual, people=len(bearings)), detectors={})
    samples = {}
    for side, (side_frames, hidden, _) in sides.items():
        thresholds = {"at_0.3": OPERATING_THRESHOLD, "at_peak_f1": peak_f1_threshold(side_frames, RADII_M[0])}
        found = {k: on_no_one(side_frames, hidden, t) for k, t in thresholds.items()}
        result["detectors"][side] = dict(thresholds=thresholds, frames=len(side_frames), items={k: [] for k in found})
        for key, indices in found.items():
            for f_index, (picked, (s, d)) in enumerate(zip(indices, where[side])):
                scan_id = int(ds.det_id[s][d])
                stem = stems[s].get(scan_id)
                for i in picked:
                    xy = np.asarray(side_frames[f_index][1], np.float64).reshape(-1, 2)[i]
                    result["detectors"][side]["items"][key].append(dict(
                        recording=s, annotation=d, scan=scan_id, stem=stem, detection=i, xy=xy.tolist(),
                        range_m=float(np.hypot(*xy)), bearing=float(laser_bearing(xy)[0]),
                        score=float(np.asarray(side_frames[f_index][0]).reshape(-1)[i])))

    # The clouds and the panorama, recording by recording: each wanted frame's two clouds, read once.
    upper_yaw, checks = None, {}
    for s, name in enumerate(ds.filenames):
        recording = Path(name).name[:-len(".bag")]
        wanted = {it["stem"] for side in result["detectors"].values() for items in side["items"].values() for it in items
                  if it["recording"] == s and it["stem"]}
        stem_frames = [frames[s][k] for k in sorted(wanted)]
        if not stem_frames:
            continue
        times = [f["pc_time"] for f in stem_frames]
        messages = nearest_messages(args.source / "rosbags" / f"{recording}.bag", CLOUD_TOPICS, times)
        for stem, f in zip(sorted(wanted), stem_frames):
            clouds = [decode_cloud(*messages[topic][float(f["pc_time"])]) for topic in CLOUD_TOPICS]
            if upper_yaw is None:
                # The upper Velodyne's yaw sign, and the transform itself, read off the labelled people of the first
                # frame with people: the sign whose merged cloud stands most points on them.
                scored = {yaw: label_heights(merged_cloud(clouds, yaw), f) for yaw in (UPPER_YAW, -UPPER_YAW)}
                upper_yaw = max(scored, key=lambda yaw: sum(n for n, _, _ in scored[yaw]))
            cloud = merged_cloud(clouds, upper_yaw)
            people = label_heights(cloud, f)
            checks.setdefault("label_errors", []).extend(abs(t - h) for n, t, h in people if n)
            checks.setdefault("labels_with_points", []).extend(n > 0 for n, _, _ in people)
            floor = float(np.median(f["box3"][:, 2] - f["box3"][:, 3] / 2)) if len(f["box3"]) else None
            covered = np.zeros(WIDTH, bool)
            for x, _, w, _ in f["boxes2"]:
                covered[(int(x) + np.arange(int(math.ceil(w)) + 1)) % WIDTH] = True
            only2 = [k for k, label in enumerate(f["ids2"]) if label not in set(f["ids3"])]
            for side in result["detectors"].values():
                for items in side["items"].values():
                    for it in items:
                        if it["recording"] != s or it["stem"] != stem:
                            continue
                        col = float(column(it["bearing"], sign, offset))
                        hits = boxes_at(col, f["boxes2"])
                        fits = [k for k in hits if k in only2 and
                                1 / HEIGHT_FACTOR <= f["boxes2"][k][3] / expected_height_px(it["range_m"]) <= HEIGHT_FACTOR]
                        kind = "2d_only" if fits else ("labelled_elsewhere" if any(k not in only2 for k in hits) else None)
                        xy = to_label_frame(np.array(it["xy"]))[0]
                        n, height = height_near(cloud, xy, NEAR_M, floor) if floor is not None else (0, 0.0)
                        it.update(column=col, box_kind=kind, points=n, height_m=height, category=category(kind, n, height),
                                  panorama_covered=float(covered.mean()), img_time=f["img_time"])
        print(f"{recording}: {len(wanted)} frames read", flush=True)

    errors = np.array(checks.get("label_errors", [np.nan]))
    with_points = float(np.mean(checks.get("labels_with_points", [False])))
    result["cloud_check"] = dict(upper_yaw=upper_yaw, labels_with_points=with_points, median_height_error_m=float(np.median(errors)))
    print(f"clouds: upper yaw {upper_yaw}, {with_points:.1%} of labelled people have points within {NEAR_M} m, the tallest "
          f"of them {np.median(errors):.2f} m from the label's height (median)", flush=True)
    if not np.median(errors) <= CLOUD_HEIGHT_LIMIT_M:
        raise SystemExit(f"the merged clouds miss the labelled people's heights by {np.median(errors):.2f} m")

    for name, side in result["detectors"].items():
        side["summary"] = {}
        for key, items in side["items"].items():
            sorted_items = [it for it in items if "category" in it]
            counts = Counter(it["category"] for it in sorted_items)
            side["summary"][key] = dict(
                on_no_one_per_frame=len(items) / side["frames"], unresolved=len(items) - len(sorted_items),
                shares={c: counts[c] / max(len(sorted_items), 1) for c in CATEGORIES},
                panorama_covered=float(np.mean([it["panorama_covered"] for it in sorted_items])) if sorted_items else float("nan"))
            print(f"{name} {key}: {len(items) / side['frames']:.2f} on no one a frame; " +
                  "; ".join(f"{c} {side['summary'][key]['shares'][c]:.1%}" for c in CATEGORIES) +
                  f" (boxes cover {side['summary'][key]['panorama_covered']:.1%} of the panorama)", flush=True)
        samples[name] = stratified([it for it in side["items"]["at_peak_f1"] if "category" in it], args.sample)

    render(samples, ds, args.source, args.out.with_suffix(""), sign, offset, frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


def render(samples: Dict[str, List[dict]], ds, source: Path, directory: Path, sign: int, offset: float, frames) -> None:
    """Each sampled false positive as a PNG: the panorama about its column with the 2D boxes drawn, beside the laser's
    top-down view of its scan with the labels and the detection."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from takheliped.datasets.jrdb_dataset import jrdb_laser_angles

    directory.mkdir(parents=True, exist_ok=True)
    angles = jrdb_laser_angles()
    by_recording: Dict[int, List[Tuple[str, dict]]] = defaultdict(list)
    for side, items in samples.items():
        for it in items:
            by_recording[it["recording"]].append((side, it))
    for s, wanted in by_recording.items():
        recording = Path(ds.filenames[s]).name[:-len(".bag")]
        times = [it["img_time"] for _, it in wanted if it["img_time"] is not None]
        images = nearest_messages(source / "rosbags" / f"{recording}.bag", (STITCHED_TOPIC,), times)[STITCHED_TOPIC]
        from extract_jrdb import STORE
        for side, it in wanted:
            if it["img_time"] is None:
                continue
            connection, raw = images[float(it["img_time"])]
            msg = STORE.deserialize_ros1(raw, connection.msgtype)
            image = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
            f = frames[s][it["stem"]]
            shift = int(WIDTH / 2 - it["column"])
            strip = np.roll(image, shift, axis=1)[:, WIDTH // 2 - 500:WIDTH // 2 + 500]
            fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw=dict(height_ratios=[1, 1.4]))
            top.imshow(strip)
            only3 = set(f["ids3"])
            for label, (x, y, w, h) in zip(f["ids2"], f["boxes2"]):
                left = (x + shift) % WIDTH - (WIDTH // 2 - 500)
                top.add_patch(plt.Rectangle((left, y), w, h, fill=False, lw=1.5, color="tab:orange" if label not in only3 else "tab:green"))
            top.axvline(500, color="red", lw=1)
            top.set_title(f"{side}: {it['category']} -- {recording} frame {it['stem']}, {it['range_m']:.1f} m, score {it['score']:.2f}, "
                          f"points {it['points']}, tallest {it['height_m']:.2f} m (green: 3D-labelled, orange: 2D only)", fontsize=8)
            top.axis("off")
            r = ds.idet2iscan[s][it["annotation"]]
            scan = np.asarray(ds.scans[s][r], np.float64)
            keep = scan < 25.0
            bottom.scatter(-scan[keep] * np.sin(angles[keep]), scan[keep] * np.cos(angles[keep]), s=1, c="k")
            for people, colour in ((ds.det_wp[s][it["annotation"]], "tab:green"), (ds.det_hidden[s][it["annotation"]], "tab:blue")):
                people = np.asarray(people, np.float64).reshape(-1, 2)
                bottom.scatter(-people[:, 0] * np.sin(people[:, 1]), people[:, 0] * np.cos(people[:, 1]), s=40, facecolors="none", edgecolors=colour)
            x, y = it["xy"]
            bottom.scatter([x], [y], s=120, marker="x", c="red")
            bottom.set_xlim(x - 6, x + 6)
            bottom.set_ylim(y - 6, y + 6)
            bottom.set_aspect("equal")
            bottom.set_title("laser, top-down, 12 m about the detection (green: seen labels, blue: unseen, red: the false positive)", fontsize=8)
            name = f"{side}_{CATEGORIES.index(it['category'])}_{recording}_{it['stem']}_{it['detection']}.png"
            fig.savefig(directory / name, dpi=90, bbox_inches="tight")
            plt.close(fig)
    print(f"rendered {sum(len(v) for v in samples.values())} false positives into {directory}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
