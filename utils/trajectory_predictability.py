#!/usr/bin/env python3
"""How predictable are the labelled people's paths? A constant-velocity oracle over the ground-truth tracks.

A world-frame memory pays off where people move along paths it can carry from one scan to the next. On JRDB the
memory adds nothing (`CHANGELOG.md`, 2026-11-18) while the odometry lines static structure up to a few centimetres
(`odometry_alignment.py`), so this asks the next question: are JRDB's people less predictable than DROW's and FROG's?

**Tracks.** JRDB's labels carry their identities ("pedestrian:12"), which the extraction drops. They are read back from
the label files (`labels_3d/<recording>.json`) and attached to the extracted rows by content: each row holds exactly
the values the extraction computed from one labelled frame, in the file's box order (`extract_jrdb.box_polar`). DROW
and FROG carry none, so their annotations are linked greedily (`motion_analysis.build_tracks`), the gate scaled to
each recording's annotation interval as `motion_analysis.py` scales it.

**The forecast.** At each observation with another `VELOCITY_WINDOW_S` earlier, the velocity over that window carries
the person forward to the observation nearest `t + h` (`HORIZONS_S`), and the error is the distance to where they
are. Standing still -- the position at `t` -- is the baseline: a path is predictable where the forecast beats it.
JRDB is read twice: every label within the sensor's rated range, and only those the laser sees (the loader's
visibility rule), which is the population DROW's and FROG's annotations are.

**In view.** How long a person stays continuously seen: a track split wherever `MAX_GAP_S` passes without it.

    python trajectory_predictability.py --dataset jrdb
    python trajectory_predictability.py --dataset drow
    python trajectory_predictability.py --dataset frog

It loads the split's scans: run it only with no training job alive (`memory/gotchas.md`).
"""

import json
import sys
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

HORIZONS_S = (0.5, 1.0, 2.0)
VELOCITY_WINDOW_S = 0.5
#: A partner observation counts within this fraction of the interval it stands for.
TOLERANCE = 0.2
MAX_GAP_S = 1.0
#: `motion_analysis.py`'s gate: a walker at this speed over one annotation interval, never under the floor.
GATE_SPEED_M_S = 2.5
GATE_FLOOR_M = 0.6
SPAN_MARKS_S = (2.0, 5.0, 10.0)

Track = Tuple[np.ndarray, np.ndarray, np.ndarray]       # times [N], world xy [N, 2], seen by the laser [N]


def identities(rows: Sequence[np.ndarray], frames: Sequence[Tuple[Sequence[str], np.ndarray]]) -> List[List[str]]:
    """Each extracted row's label ids. `rows`: one recording's rows in scan order, `[K, 2]` each; `frames`: its
    labelled frames in time order, as (ids, `box_polar` values). The rows are a subsequence of the frames -- a frame
    that lost a shared scan has none -- so each row takes the next frame whose values it equals exactly."""
    out, k = [], 0
    for row in rows:
        if not len(row):
            out.append([])
            continue
        while k < len(frames) and not (frames[k][1].shape == row.shape and np.array_equal(frames[k][1], row)):
            k += 1
        if k == len(frames):
            raise ValueError(f"row {len(out)} matches no labelled frame")
        out.append(list(frames[k][0]))
        k += 1
    return out


def _partners(t: np.ndarray, targets: np.ndarray, tol: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For each target time, the index of the nearest observation, and whether it lies within `tol` of the target."""
    k = np.searchsorted(t, targets)
    lo, hi = np.clip(k - 1, 0, len(t) - 1), np.clip(k, 0, len(t) - 1)
    pick = np.where(np.abs(t[lo] - targets) <= np.abs(t[hi] - targets), lo, hi)
    return pick, np.abs(t[pick] - targets) <= tol


def forecast_errors(t: np.ndarray, xy: np.ndarray, horizons: Sequence[float] = HORIZONS_S,
                    window_s: float = VELOCITY_WINDOW_S, tol: float = TOLERANCE) -> Dict[float, Tuple[list, list]]:
    """`{h: (forecast errors, standing-still errors)}` in metres over one track: `t` sorted seconds, `xy` `[N, 2]`."""
    t, xy = np.asarray(t, np.float64), np.asarray(xy, np.float64)
    out = {h: ([], []) for h in horizons}
    if len(t) < 2:
        return out
    j, has_velocity = _partners(t, t - window_s, np.full(len(t), window_s * tol))
    velocity = (xy - xy[j]) / np.maximum(t - t[j], 1e-9)[:, None]
    for h in horizons:
        k, has_outcome = _partners(t, t + h, np.full(len(t), h * tol))
        use = has_velocity & has_outcome
        ahead = (t[k] - t)[use, None]
        out[h] = (np.linalg.norm(xy[use] + velocity[use] * ahead - xy[k][use], axis=1).tolist(),
                  np.linalg.norm(xy[use] - xy[k][use], axis=1).tolist())
    return out


def continuous_spans(t: np.ndarray, max_gap_s: float = MAX_GAP_S) -> np.ndarray:
    """The durations, in seconds, of the stretches of sorted times `t` with no gap over `max_gap_s`."""
    t = np.asarray(t, np.float64)
    if not len(t):
        return np.zeros(0)
    cuts = np.flatnonzero(np.diff(t) > max_gap_s)
    return t[np.r_[cuts, len(t) - 1]] - t[np.r_[0, cuts + 1]]


def _detection_xy(polar: np.ndarray) -> np.ndarray:
    polar = np.asarray(polar, np.float64).reshape(-1, 2)
    return np.stack([-polar[:, 0] * np.sin(polar[:, 1]), polar[:, 0] * np.cos(polar[:, 1])], 1)


def jrdb_tracks(ds, spec) -> Tuple[List[Track], Dict[str, int]]:
    """One track per labelled identity per recording, every label kept with whether the laser sees it."""
    from extract_jrdb import DEFAULT_SOURCE, box_polar
    from motion_analysis import to_world
    from takheliped.datasets.jrdb_dataset import JRDB_Dataset, VISIBLE_MIN_RETURNS, jrdb_laser_angles, returns_near

    angles = jrdb_laser_angles()
    tracks, counts = [], dict(rows=0, labels=0, labels_seen=0)
    for s, name in enumerate(ds.filenames):
        recording = Path(name).name[:-len(".bag")]
        labels = json.loads((DEFAULT_SOURCE / "labels" / "labels_3d" / f"{recording}.json").read_text())["labels"]
        stamps = json.loads((DEFAULT_SOURCE / "timestamps" / recording / "frames_pc.json").read_text())["data"]
        frame_times = {Path(f["pointclouds"][0]["url"]).name: f["timestamp"] for f in stamps}
        frames = [([b["label_id"] for b in labels[n]], box_polar(labels[n])) for n in sorted(labels, key=frame_times.__getitem__)]
        scan_ids, rows = JRDB_Dataset._load_det(name + ".wp")       # the rows unfiltered, in the file's box order
        where = {int(i): r for r, i in enumerate(ds.scan_id[s])}
        by_id = defaultdict(list)
        for scan, row, ids in zip(scan_ids, rows, identities(rows, frames)):
            r = where[int(scan)]
            seen = returns_near(ds.scans[s][r], angles, row) > VISIBLE_MIN_RETURNS
            near = row[:, 0] <= spec.rated_range_m if len(row) else np.zeros(0, bool)
            world = to_world(_detection_xy(row), ds.odoms[s]["xya"][r])
            for i, label in enumerate(ids):
                if near[i]:
                    by_id[label].append((float(ds.scan_time[s][r]), world[i], bool(seen[i])))
            counts["rows"] += 1
            counts["labels"] += int(near.sum())
            counts["labels_seen"] += int((seen & near).sum())
        for observations in by_id.values():
            observations.sort(key=lambda o: o[0])
            tracks.append((np.array([o[0] for o in observations]), np.stack([o[1] for o in observations]),
                           np.array([o[2] for o in observations])))
    return tracks, counts


def linked_tracks(ds, spec) -> Tuple[List[Track], Dict[str, int]]:
    """DROW's and FROG's annotations linked greedily per recording; every annotation is one the laser shows."""
    from motion_analysis import build_tracks, to_world

    tracks, counts = [], dict(rows=0, labels=0, labels_seen=0)
    for s in range(len(ds.det_id)):
        scans = [int(ds.idet2iscan[s][d]) for d in range(len(ds.det_id[s]))]
        if len(scans) < 2:
            continue
        times = np.asarray(ds.scan_time[s], np.float64)
        gate = max(GATE_SPEED_M_S * float(np.median(np.diff(times[scans]))), GATE_FLOOR_M)
        per_frame = [to_world(_detection_xy(spec.real_people(ds.det_wp[s][d])), ds.odoms[s][i]["xya"]) for d, i in enumerate(scans)]
        counts["rows"] += len(scans)
        counts["labels"] += sum(len(p) for p in per_frame)
        for track in build_tracks(per_frame, scan_index=scans, gate=gate):
            f = sorted(track)
            tracks.append((times[f], np.stack([track[i] for i in f]), np.ones(len(f), bool)))
    counts["labels_seen"] = counts["labels"]
    return tracks, counts


def summarise(tracks: Sequence[Track], seen_only: bool) -> Dict[str, object]:
    """The forecast per horizon and the in-view spans over `tracks`, the observations the laser misses dropped first
    when `seen_only`."""
    errors = {h: ([], []) for h in HORIZONS_S}
    spans = []
    for t, xy, seen in tracks:
        keep = seen if seen_only else np.ones(len(t), bool)
        for h, (forecast, still) in forecast_errors(t[keep], xy[keep]).items():
            errors[h][0].extend(forecast)
            errors[h][1].extend(still)
        spans.extend(continuous_spans(t[seen]))
    out = {"tracks": len(tracks), "forecast": {}}
    for h, (forecast, still) in errors.items():
        f, s = np.asarray(forecast), np.asarray(still)
        out["forecast"][f"{h:g}s"] = dict(pairs=len(f)) if not len(f) else dict(
            pairs=len(f), forecast_median_m=float(np.median(f)), forecast_p75_m=float(np.percentile(f, 75)),
            forecast_p90_m=float(np.percentile(f, 90)), still_median_m=float(np.median(s)),
            still_p75_m=float(np.percentile(s, 75)), share_forecast_beats_still=float(np.mean(f < s)),
            share_moved_over_0_5m=float(np.mean(s > 0.5)))
    spans = np.asarray(spans)
    out["in_view"] = dict(spans=len(spans), median_s=float(np.median(spans)) if len(spans) else None,
                          **{f"share_over_{m:g}s": float(np.mean(spans > m)) if len(spans) else None for m in SPAN_MARKS_S})
    return out


def main() -> int:
    from train_takheliped import DATASETS

    ap = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="jrdb")
    ap.add_argument("--mode", default=None, help="the partition; the dataset's own default when left out")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    spec = DATASETS[args.dataset]
    ds = spec.load(args.split, None, args.mode or spec.partitions[0])
    tracks, counts = (jrdb_tracks if args.dataset == "jrdb" else linked_tracks)(ds, spec)
    out = {"dataset": args.dataset, "split": args.split, **counts,
           "identities": "the label files'" if args.dataset == "jrdb" else "linked greedily",
           "seen": summarise(tracks, seen_only=True)}
    if args.dataset == "jrdb":
        out["all_within_rated_range"] = summarise(tracks, seen_only=False)
    print(json.dumps(out, indent=1))
    target = _HERE.parent / "results" / f"trajectory_predictability_{args.dataset}_{args.split}.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
