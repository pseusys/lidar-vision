#!/usr/bin/env python3
"""DROW's annotation bursts densified by interpolating its own labels (item 124, the owner's idea, 2026-11-14).

DROW annotates every 5th scan in bursts of about twenty, 0.39 s apart -- 5% of its frames. Between two consecutive
annotations of a burst each class's labels are matched one to one in world coordinates (the robot's odometry, as the
oracle links them, `utils/drow_oracle.py`), and every scan strictly between them gains labels interpolated along the
matches: linearly in world coordinates and time, then put back into that scan's own sensor frame by its pose.

**An interval is densified only where every label at both ends is matched within the gate.** A person who enters or
leaves between two annotations has no position there, and a frame missing them would teach them as background. The
matching is the Hungarian assignment rather than the oracle's greedy linker: with all labels required to match, the
one-to-one optimum is what "linked" has to mean.

**Validated before any training**, by leave-one-out inside a burst: the middle annotation of every three consecutive
ones is dropped, interpolated from its neighbours 0.78 s apart, and compared with the real one (`leave_one_out`);
and the matcher's accuracy is measured where identities are known, on JRDB's labels taken at DROW's annotation
interval (`associator_accuracy`).

    python densify_bursts.py              # the leave-one-out on DROW's training split, and the matcher on JRDB's
                                          # labels, into results/densify_bursts.json

It loads the splits' scans: run it only with no training job alive (`memory/gotchas.md`).
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

#: DROW annotates every 5th scan inside a burst; a larger gap between two annotations is a burst boundary.
BURST_STEP_SCANS = 5
#: The oracle's association gate (`utils/drow_oracle.py`): a walker covers about 0.55 m in 0.39 s.
GATE_M = 1.25
#: The radius a label has to be found within to count as a person (`MATCH_RADIUS_M`).
MATCH_RADIUS_M = 0.5
#: DROW's three label files, the person class first.
CLASSES = ("det_wp", "det_wc", "det_wa")


def polar_to_xy(polar: np.ndarray) -> np.ndarray:
    """DROW's `(range, bearing)` labels `[K, 2]` as the project's detection-frame `(x right, y forward)`."""
    polar = np.asarray(polar, np.float64).reshape(-1, 2)
    return np.stack([-polar[:, 0] * np.sin(polar[:, 1]), polar[:, 0] * np.cos(polar[:, 1])], 1)


def xy_to_polar(xy: np.ndarray) -> np.ndarray:
    """The inverse of `polar_to_xy`."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return np.stack([np.hypot(xy[:, 0], xy[:, 1]), np.arctan2(-xy[:, 0], xy[:, 1])], 1)


def to_world(xy: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Detection-frame points `[K, 2]` seen from `pose` (x, y, heading) -> world: `motion_analysis.to_world`."""
    fwd, left = xy[:, 1], -xy[:, 0]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.stack([pose[0] + c * fwd - s * left, pose[1] + s * fwd + c * left], 1)


def to_sensor(world: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """The inverse of `to_world`: world points `[K, 2]` in the detection frame of a sensor at `pose`."""
    dx, dy = world[:, 0] - pose[0], world[:, 1] - pose[1]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    fwd, left = c * dx + s * dy, -s * dx + c * dy
    return np.stack([-left, fwd], 1)


def bursts(scan_rows: Sequence[int], step: int = BURST_STEP_SCANS) -> List[List[int]]:
    """Positions into `scan_rows` (sorted) grouped into bursts: runs whose consecutive rows are exactly `step` apart."""
    out: List[List[int]] = []
    for i, row in enumerate(scan_rows):
        if out and row - scan_rows[out[-1][-1]] == step:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def match_all(a: np.ndarray, b: np.ndarray, gate: float) -> Optional[np.ndarray]:
    """Indices into `b` for every row of `a`, one to one and each within `gate` metres, or None if no such matching
    covers both sets -- an unequal count, or a pair the optimal assignment can only make past the gate."""
    if len(a) != len(b):
        return None
    if not len(a):
        return np.zeros(0, int)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    rows, cols = linear_sum_assignment(cost)
    if (cost[rows, cols] > gate).any():
        return None
    out = np.empty(len(a), int)
    out[rows] = cols
    return out


def interpolate(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """Matched world points `a` and `b` (rows paired) at the fraction `w` of the way from `a`'s time to `b`'s."""
    return (1.0 - w) * a + w * b


def densify_recording(times: np.ndarray, poses: np.ndarray, rows: Sequence[int],
                      labels: Dict[str, Sequence[np.ndarray]], gate: float = GATE_M) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[str, int]]:
    """One recording's interpolated labels, `{scan row: {class: (range, bearing) [K, 2]}}`, for every scan strictly
    between two consecutive annotations of a burst whose labels all match, and the counts of intervals seen and kept.

    `rows` are the annotated scan rows in order, `labels[class][i]` the labels on `rows[i]`, `times` and `poses` the
    recording's per-scan time and odometry."""
    added: Dict[int, Dict[str, np.ndarray]] = {}
    counts = dict(intervals=0, kept=0, scans_added=0)
    for burst in bursts(rows):
        for i, j in zip(burst[:-1], burst[1:]):
            counts["intervals"] += 1
            ra, rb = rows[i], rows[j]
            pairs = {}
            for name in labels:
                wa = to_world(polar_to_xy(labels[name][i]), poses[ra])
                wb = to_world(polar_to_xy(labels[name][j]), poses[rb])
                matched = match_all(wa, wb, gate)
                if matched is None:
                    break
                pairs[name] = (wa, wb[matched])
            else:
                counts["kept"] += 1
                for row in range(ra + 1, rb):
                    w = (times[row] - times[ra]) / (times[rb] - times[ra])
                    added[row] = {name: xy_to_polar(to_sensor(interpolate(wa, wb, w), poses[row])) for name, (wa, wb) in pairs.items()}
                    counts["scans_added"] += 1
    return added, counts


def densify(ds, gate: float = GATE_M) -> Dict[str, int]:
    """`ds` (a `DROW_Dataset`) densified in place: every interpolated scan becomes an annotation of its recording, with
    `det_id`, the three label lists and `idet2iscan` rebuilt in scan order. Returns the totals of `densify_recording`."""
    totals = dict(intervals=0, kept=0, scans_added=0)
    for s in range(len(ds.det_id)):
        dets = sorted(range(len(ds.det_id[s])), key=lambda d: ds.idet2iscan[s][d])
        rows = [int(ds.idet2iscan[s][d]) for d in dets]
        labels = {name: [np.asarray(getattr(ds, name)[s][d], np.float64).reshape(-1, 2) for d in dets] for name in CLASSES}
        added, counts = densify_recording(np.asarray(ds.scan_time[s], np.float64), np.asarray(ds.odoms[s]["xya"], np.float64), rows, labels, gate)
        for key in totals:
            totals[key] += counts[key]
        merged = sorted([(row, {name: labels[name][k] for name in CLASSES}) for k, row in enumerate(rows)] + list(added.items()),
                        key=lambda entry: entry[0])
        scan_id = np.asarray(ds.scan_id[s])
        ds.det_id[s] = np.asarray([scan_id[row] for row, _ in merged], dtype=np.asarray(ds.det_id[s]).dtype)
        for name in CLASSES:
            getattr(ds, name)[s] = [entry[name].astype(np.float32) for _, entry in merged]
        ds.idet2iscan[s] = {d: row for d, (row, _) in enumerate(merged)}
    return totals


def leave_one_out(times: np.ndarray, poses: np.ndarray, rows: Sequence[int], labels: Sequence[np.ndarray],
                  gate: float = 2 * GATE_M) -> Tuple[List[float], Dict[str, int]]:
    """For every three consecutive annotations of a burst, the middle one's labels interpolated from its neighbours and
    their errors against the real ones (metres, matched one to one), and the counts of triples seen and kept.

    The gate is doubled: the neighbours are two intervals apart, 0.78 s, and a walker covers twice as far."""
    errors: List[float] = []
    counts = dict(triples=0, kept=0)
    for burst in bursts(rows):
        for i, j, k in zip(burst[:-2], burst[1:-1], burst[2:]):
            counts["triples"] += 1
            ra, rb, rc = rows[i], rows[j], rows[k]
            wa, wc = to_world(polar_to_xy(labels[i]), poses[ra]), to_world(polar_to_xy(labels[k]), poses[rc])
            matched = match_all(wa, wc, gate)
            truth = to_world(polar_to_xy(labels[j]), poses[rb])
            if matched is None or len(truth) != len(wa):
                continue
            guess = interpolate(wa, wc[matched], (times[rb] - times[ra]) / (times[rc] - times[ra]))
            if not len(guess):
                counts["kept"] += 1
                continue
            cost = np.linalg.norm(guess[:, None, :] - truth[None, :, :], axis=-1)
            r, c = linear_sum_assignment(cost)
            errors.extend(cost[r, c].tolist())
            counts["kept"] += 1
    return errors, counts


def associator_accuracy(frames: Sequence[Tuple[np.ndarray, Sequence[str]]], gate: float = GATE_M) -> Dict[str, float]:
    """`match_all`'s accuracy where identities are known: `frames` are consecutive labelled frames `(world xy [K, 2],
    identities [K])`; for each consecutive pair the matching is attempted, and where it covers both frames each pair it
    makes is checked against the identities."""
    tried = kept = links = right = 0
    for (a, ida), (b, idb) in zip(frames[:-1], frames[1:]):
        tried += 1
        matched = match_all(a, b, gate)
        if matched is None:
            continue
        kept += 1
        links += len(matched)
        right += sum(ida[i] == idb[m] for i, m in enumerate(matched))
    return dict(pairs=tried, kept=kept, share_kept=kept / tried if tried else float("nan"), links=links,
                precision=right / links if links else float("nan"))


def _summary(errors: Sequence[float]) -> Dict[str, float]:
    e = np.asarray(errors, np.float64)
    if not len(e):
        return dict(labels=0)
    return dict(labels=int(len(e)), median_m=float(np.median(e)), p90_m=float(np.percentile(e, 90)),
                share_within_match_radius=float(np.mean(e <= MATCH_RADIUS_M)), share_within_0_3m=float(np.mean(e <= 0.3)))


def main() -> int:
    from train_takheliped import DATASETS

    out: Dict[str, object] = {}
    spec = DATASETS["drow"]
    ds = spec.load("train", None, "official")
    errors: List[float] = []
    loo = dict(triples=0, kept=0)
    for s in range(len(ds.det_id)):
        dets = sorted(range(len(ds.det_id[s])), key=lambda d: ds.idet2iscan[s][d])
        rows = [int(ds.idet2iscan[s][d]) for d in dets]
        e, c = leave_one_out(np.asarray(ds.scan_time[s], np.float64), np.asarray(ds.odoms[s]["xya"], np.float64), rows,
                             [np.asarray(ds.det_wp[s][d], np.float64).reshape(-1, 2) for d in dets])
        errors += e
        for key in loo:
            loo[key] += c[key]
    out["drow_leave_one_out_people"] = {**loo, **_summary(errors)}
    out["drow_densify"] = densify(ds)
    out["drow_annotated_after"] = int(sum(len(d) for d in ds.det_id))
    del ds

    from trajectory_predictability import identities
    from extract_jrdb import DEFAULT_SOURCE, box_polar
    from takheliped.datasets.jrdb_dataset import JRDB_Dataset, VISIBLE_MIN_RETURNS, jrdb_laser_angles, returns_near
    spec = DATASETS["jrdb"]
    ds = spec.load("train", None, spec.partitions[0])
    angles, every = jrdb_laser_angles(), round(spec.rate_hz * BURST_STEP_SCANS / DATASETS["drow"].rate_hz)
    results = []
    for s, name in enumerate(ds.filenames):
        recording = Path(name).name[:-len(".bag")]
        labels = json.loads((DEFAULT_SOURCE / "labels" / "labels_3d" / f"{recording}.json").read_text())["labels"]
        stamps = json.loads((DEFAULT_SOURCE / "timestamps" / recording / "frames_pc.json").read_text())["data"]
        frame_times = {Path(f["pointclouds"][0]["url"]).name: f["timestamp"] for f in stamps}
        frames = [([b["label_id"] for b in labels[n]], box_polar(labels[n])) for n in sorted(labels, key=frame_times.__getitem__)]
        scan_ids, rows = JRDB_Dataset._load_det(name + ".wp")
        where = {int(i): r for r, i in enumerate(ds.scan_id[s])}
        seen_frames = []
        for scan, row, ids in list(zip(scan_ids, rows, identities(rows, frames)))[::every]:
            r = where[int(scan)]
            seen = returns_near(ds.scans[s][r], angles, row) > VISIBLE_MIN_RETURNS if len(row) else np.zeros(0, bool)
            # JRDB's bearings share DROW's convention -- zero ahead, counter-clockwise positive (`odometry_alignment.py`).
            world = to_world(polar_to_xy(row), np.asarray(ds.odoms[s]["xya"][r], np.float64))
            seen_frames.append((world[seen], [i for i, v in zip(ids, seen) if v]))
        results.append(associator_accuracy(seen_frames))
    pairs, kept, links = (sum(r[k] for r in results) for k in ("pairs", "kept", "links"))
    right = sum(r["precision"] * r["links"] for r in results if r["links"])
    out["jrdb_associator_at_drows_interval"] = dict(scans_apart=every, pairs=pairs, kept=kept, share_kept=kept / pairs,
                                                    links=links, precision=right / links if links else float("nan"))
    print(json.dumps(out, indent=1))
    target = _HERE.parent / "results" / "densify_bursts.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
