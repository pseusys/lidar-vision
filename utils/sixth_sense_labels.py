#!/usr/bin/env python3
"""Sixth-Sense: how far its labels can be trusted, read against its motion-capture markers (decided 2026-12-04).

Sixth-Sense has no camera images to check a label by eye. What it has instead, on its test recording alone, is the
motion-capture pose of each of the three marked people (`optitrack__person_marker_1..3`) and of the robot
(`optitrack__base_footprint_optitrack`), each row of zeros where the marker was lost. Those carry identity, which the
per-ray labels do not, and they are the one source the other two can be held against. Four readings:

1. **Support**: every label's distance to the nearest laser return, per split and source, by range and by place in the
   crop. A person the laser shows has returns within a few decimetres of the label; one it cannot show has none. On
   test the crop's labels are read in the full scan too, which separates the crop cutting a person's returns off from
   the laser not showing them.
2. **OptiTrack's per-ray labels against its markers** (test, full circle): the markers placed in the robot's frame, at
   the row lag that fits them best, paired with the decoded labels -- whether the labels are the markers, and how
   often a marked person carries no label.
3. **The head camera's tracker against the markers** (test, the camera's crop): each marker inside the crop, paired
   with the tracker's labels on the same row -- how often the tracker misses a marked person in its own view and for
   how long, and how many of its labels are on no marker, split by whether every marker was present on that row (an
   unmarked person or a ghost) or one was lost (possibly the lost one).
4. **The marked people's own paths**: `trajectory_predictability`'s constant-velocity forecast and in-view spans over
   the markers, one track per marker, in three scopes -- every row it was tracked, the rows the laser shows it, and the
   rows the camera's crop holds it too.

    python sixth_sense_labels.py --out ../results/sixth_sense_labels.json

It loads every split's scans: run it only with no training job alive (`memory/gotchas.md`).
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from train_takheliped import MATCH_RADIUS_M, _gated_assignment  # noqa: E402

NO_RETURN_M = 9.99
SUPPORT_M = (0.2, 0.4)
RANGE_EDGES_M = (1.0, 3.0)
MARKERS = 3
LAGS = (-2, -1, 0, 1, 2)
RUN_MARKS_S = (0.5, 1.0, 2.0)


def wrap(angle):
    return (np.asarray(angle, np.float64) + np.pi) % (2 * np.pi) - np.pi


def _yaw(rows: np.ndarray) -> np.ndarray:
    return 2 * np.arctan2(rows[:, 5], rows[:, 6])


def marker_polar(marker: np.ndarray, robot: np.ndarray) -> np.ndarray:
    """Each marker row `[R, 7]` (x y z qx qy qz qw) as (range, bearing) `[R, 2]` in the robot's frame from the robot's
    own pose `[R, 7]`, bearing 0 ahead and counter-clockwise positive, as the fused scan's rays are; NaN where the marker
    was lost (a row of zeros)."""
    marker, robot = np.asarray(marker, np.float64), np.asarray(robot, np.float64)
    d = marker[:, :2] - robot[:, :2]
    yaw = _yaw(robot)
    x, y = np.cos(yaw) * d[:, 0] + np.sin(yaw) * d[:, 1], -np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 1]
    out = np.stack([np.hypot(x, y), np.arctan2(y, x)], 1)
    out[~np.abs(marker[:, :3]).any(1)] = np.nan
    return out


def in_window(bearing: np.ndarray, frame: np.ndarray, half: float) -> np.ndarray:
    """Whether each bearing lies within `half` of its row's crop axis `frame`; a lost marker (NaN) lies in none."""
    off = np.abs(wrap(np.asarray(bearing, np.float64) - np.asarray(frame, np.float64)))
    return np.nan_to_num(off, nan=np.inf) <= half


def _xy(polar: np.ndarray) -> np.ndarray:
    polar = np.asarray(polar, np.float64).reshape(-1, 2)
    return np.stack([polar[:, 0] * np.cos(polar[:, 1]), polar[:, 0] * np.sin(polar[:, 1])], 1)


def nearest_return(scan: np.ndarray, angles: np.ndarray, people: np.ndarray, no_return_m: float = NO_RETURN_M) -> np.ndarray:
    """Each person's (range, bearing) `[P, 2]` distance to the nearest of the scan's returns, a reading at or past
    `no_return_m` being none; infinite with no return at all."""
    people = np.asarray(people, np.float64).reshape(-1, 2)
    scan = np.asarray(scan, np.float64)
    real = scan < no_return_m
    if not len(people) or not real.any():
        return np.full(len(people), np.inf)
    hits = _xy(np.stack([scan[real], np.asarray(angles, np.float64)[real]], 1))
    return np.linalg.norm(_xy(people)[:, None] - hits[None], axis=-1).min(axis=1)


def runs(mask: np.ndarray) -> np.ndarray:
    """The lengths of the stretches of consecutive `True`."""
    m = np.r_[False, np.asarray(mask, bool), False].astype(np.int8)
    edges = np.flatnonzero(np.diff(m))
    return edges[1::2] - edges[0::2]


def pair(a: np.ndarray, b: np.ndarray, radius: float = MATCH_RADIUS_M) -> Tuple[List[Tuple[int, int]], List[float]]:
    """One-to-one pairs of points `a` `[P, 2]` and `b` `[Q, 2]` within `radius`, and each pair's distance."""
    a, b = np.asarray(a, np.float64).reshape(-1, 2), np.asarray(b, np.float64).reshape(-1, 2)
    pairs = _gated_assignment(a, np.ones(len(a), bool), b, radius)
    return pairs, [float(np.linalg.norm(a[i] - b[j])) for i, j in pairs]


def _band(r: np.ndarray) -> np.ndarray:
    names = np.array([f"<{RANGE_EDGES_M[0]:g}", f"{RANGE_EDGES_M[0]:g}-{RANGE_EDGES_M[1]:g}", f">={RANGE_EDGES_M[1]:g}"])
    return names[np.searchsorted(RANGE_EDGES_M, r, side="right")]


def support_summary(distance: np.ndarray, rng: np.ndarray) -> Dict[str, object]:
    """The share of labels with a return within each of `SUPPORT_M`, overall and by range band."""
    def one(d):
        return dict(n=int(len(d)), median_m=float(np.median(d)) if len(d) else math.nan,
                    **{f"within_{m:g}m": float(np.mean(d <= m)) if len(d) else math.nan for m in SUPPORT_M})
    bands = _band(rng)
    return dict(all=one(distance), **{b: one(distance[bands == b]) for b in sorted(set(bands.tolist()))})


def run_summary(lengths: np.ndarray, period_s: float) -> Dict[str, object]:
    """Runs of frames as seconds: how many, their median, and the share of frames in runs past each of `RUN_MARKS_S`."""
    s = np.asarray(lengths, np.float64) * period_s
    total = float(s.sum())
    return dict(runs=int(len(s)), frames=int(np.sum(lengths)), median_s=float(np.median(s)) if len(s) else math.nan,
                **{f"frames_in_runs_over_{m:g}s": float(s[s > m].sum() / total) if total else math.nan for m in RUN_MARKS_S})


def main(argv=None) -> int:
    import h5py
    from takheliped.datasets.sixth_sense_dataset import (CROP_RAYS, RATE_HZ, RAY_ANGLES, SixthSense_Dataset, crop_angles,
                                                         crop_window, mask_centre)
    from trajectory_predictability import summarise

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partition", default="official")
    ap.add_argument("--out", type=Path, default=_HERE.parent / "results" / "sixth_sense_labels.json")
    args = ap.parse_args(argv)
    period = 1.0 / RATE_HZ
    result: Dict[str, object] = dict(partition=args.partition)

    # 1. Support. On test the crop's labels are read twice: in the crop, and in the full scan they were cut from -- a
    # label near the crop's edge can have its returns outside the 64 rays, which is the crop's doing, not the laser's.
    circle = SixthSense_Dataset(split="test", partition=args.partition, view="circle", labels="optitrack", verbose=False)
    result["support"] = {}
    for split, sources in (("train", ("sensor",)), ("val", ("sensor",)), ("test", ("sensor", "optitrack"))):
        for source in sources:
            ds = SixthSense_Dataset(split=split, partition=args.partition, view="crop", labels=source, verbose=False)
            d = [nearest_return(scan, crop_angles(), p) for scans, people in zip(ds.scans, ds.det_wp) for scan, p in zip(scans, people)]
            r = np.concatenate([p[:, 0] for people in ds.det_wp for p in people])
            result["support"][f"{split} crop {source}"] = support_summary(np.concatenate(d), r)
            off = np.degrees(np.abs(np.concatenate([p[:, 1] for people in ds.det_wp for p in people])))
            result["support"][f"{split} crop {source}"]["by_window"] = {
                name: support_summary(np.concatenate(d)[m], r[m])["all"]
                for name, m in (("<16", off < 16), ("16-24", (off >= 16) & (off < 24)), (">=24", off >= 24))}
            if split == "test":
                frame = np.array([crop_window(c)[1] for c in mask_centre(ds.camera_masks[0])])
                full = [nearest_return(circle.scans[0][i], RAY_ANGLES, np.stack([p[:, 0], wrap(p[:, 1] + frame[i])], 1))
                        for i, p in enumerate(ds.det_wp[0])]
                result["support"][f"test crop {source}, in the full scan"] = support_summary(np.concatenate(full), r)
    d = [nearest_return(scan, RAY_ANGLES, p) for scan, p in zip(circle.scans[0], circle.det_wp[0])]
    result["support"]["test circle optitrack"] = support_summary(np.concatenate(d), np.concatenate([p[:, 0] for p in circle.det_wp[0]]))

    # 2. OptiTrack's labels against its markers, at the lag that fits.
    if len(circle.filenames) != 1:
        raise SystemExit(f"the markers are read on one test recording, not {len(circle.filenames)}")
    with h5py.File(circle.filenames[0], "r") as f:
        markers = [np.asarray(f[f"optitrack__person_marker_{k}"][:], np.float64) for k in range(1, MARKERS + 1)]
        robot = np.asarray(f["optitrack__base_footprint_optitrack"][:], np.float64)
    rows, offset = len(circle.scans[0]), int(circle.offsets[0])
    labels = circle.det_wp[0]

    def placed(lag: int) -> List[np.ndarray]:
        raw = np.clip(np.arange(rows) + offset + lag, 0, len(robot) - 1)
        return [marker_polar(m[raw], robot[raw]) for m in markers]

    def on_row(polar: List[np.ndarray], i: int) -> Tuple[np.ndarray, np.ndarray]:
        """The markers present on row `i` and their (range, bearing)."""
        ks = np.array([k for k in range(MARKERS) if not np.isnan(polar[k][i]).any()], int)
        return ks, np.array([polar[k][i] for k in ks], np.float64).reshape(-1, 2)

    fit = {}
    for lag in LAGS:
        polar = placed(lag)
        dist = [dd for i in range(rows) for dd in pair(_xy(on_row(polar, i)[1]), _xy(labels[i]))[1]]
        fit[lag] = float(np.median(dist)) if dist else math.inf
    lag = min(fit, key=fit.get)
    polar = placed(lag)
    present = np.stack([~np.isnan(p[:, 0]) for p in polar], 1)            # [R, 3]
    dist, unlabelled, unmarked = [], np.zeros(MARKERS, int), 0
    for i in range(rows):
        ks, here = on_row(polar, i)
        pairs, dd = pair(_xy(here), _xy(labels[i]))
        dist += dd
        for a in set(range(len(ks))) - {a for a, _ in pairs}:
            unlabelled[ks[a]] += 1
        unmarked += len(labels[i]) - len(pairs)
    result["optitrack_against_markers"] = dict(
        lag_rows=lag, median_distance_by_lag_m={str(k): v for k, v in fit.items()}, rows=rows,
        marker_lost_share=[float(1 - present[:, k].mean()) for k in range(MARKERS)],
        paired=len(dist), distance_median_m=float(np.median(dist)), distance_p90_m=float(np.percentile(dist, 90)),
        marked_but_unlabelled=unlabelled.tolist(), labels_on_no_marker=int(unmarked), labels=int(sum(len(p) for p in labels)))

    # 3. The tracker against the markers inside the camera's crop.
    tracker = SixthSense_Dataset(split="test", partition=args.partition, view="crop", labels="sensor", verbose=False)
    frame = np.array([crop_window(c)[1] for c in mask_centre(tracker.camera_masks[0])])
    half = np.radians(CROP_RAYS / 2)
    in_view = np.stack([in_window(p[:, 1], frame, half) for p in polar], 1)       # [R, 3]
    hit = np.zeros_like(in_view)
    tracker_only = dict(all_markers_present=[], a_marker_lost=[])
    offsets_m = []
    for i in range(rows):
        ks = np.flatnonzero(in_view[i])
        mine = np.stack([[polar[k][i][0], wrap(polar[k][i][1] - frame[i])] for k in ks]) if len(ks) else np.zeros((0, 2))
        theirs = tracker.det_wp[0][i]
        pairs, dd = pair(_xy(mine), _xy(theirs))
        offsets_m += dd
        for a, _ in pairs:
            hit[i, ks[a]] = True
        lone = sorted(set(range(len(theirs))) - {b for _, b in pairs})
        tracker_only["all_markers_present" if present[i].all() else "a_marker_lost"] += [float(theirs[b][0]) for b in lone]
    seen_rng = np.concatenate([polar[k][in_view[:, k], 0] for k in range(MARKERS)])
    seen_hit = np.concatenate([hit[in_view[:, k], k] for k in range(MARKERS)])
    bands = _band(seen_rng)
    miss_runs = np.concatenate([runs(in_view[:, k] & ~hit[:, k]) for k in range(MARKERS)])
    view_runs = np.concatenate([runs(in_view[:, k]) for k in range(MARKERS)])
    result["tracker_against_markers"] = dict(
        markers_in_view=int(in_view.sum()), found=int(hit.sum()), found_share=float(hit.sum() / max(in_view.sum(), 1)),
        found_share_by_range={b: dict(n=int((bands == b).sum()), found=float(seen_hit[bands == b].mean())) for b in sorted(set(bands.tolist()))},
        offset_median_m=float(np.median(offsets_m)), offset_p90_m=float(np.percentile(offsets_m, 90)),
        tracker_labels=int(sum(len(p) for p in tracker.det_wp[0])),
        tracker_labels_on_no_marker={k: dict(n=len(v), range_median_m=float(np.median(v)) if v else math.nan,
                                             by_range={b: int((_band(np.array(v)) == b).sum()) for b in sorted(set(_band(np.array(v)).tolist()))} if v else {})
                                     for k, v in tracker_only.items()},
        rows_every_marker_present=int(present.all(1).sum()),
        miss_runs=run_summary(miss_runs, period), in_view_runs=run_summary(view_runs, period))

    # 4. The marked people's paths, in the motion-capture room frame.
    raw = np.clip(np.arange(rows) + offset + lag, 0, len(robot) - 1)
    support = np.stack([nearest_return(circle.scans[0][i], RAY_ANGLES, np.stack([polar[k][i] for k in range(MARKERS)]))
                        for i in range(rows)])                                   # [R, 3], inf where lost
    t = np.arange(rows) * period
    paths = {}
    for scope, keep in (("tracked", present), ("laser shows", present & (support <= SUPPORT_M[1])),
                        ("laser shows, in the camera's crop", present & (support <= SUPPORT_M[1]) & in_view)):
        tracks = [(t, markers[k][raw][:, :2], keep[:, k]) for k in range(MARKERS)]
        paths[scope] = summarise(tracks, seen_only=True)
    result["marker_paths"] = paths

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
