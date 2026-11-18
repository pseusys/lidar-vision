#!/usr/bin/env python3
"""Does a dataset's odometry agree with its own scans? Model-free, and the first thing to check when the memory fails.

The memory keeps its slots in world coordinates, built from each scan with the pose recorded beside it
(`sensor_to_world`). If the laser's frame and the odometry's disagree -- a yaw offset, a mirrored laser, a clock
offset -- a static wall seen from two poses lands in two places, and so does a standing person: the memory then sees
everything move whenever the robot does. On JRDB the memory scores below its own candidates under every stage 2
(`CHANGELOG.md`, 2026-11-18), so this checks the frames before anything else.

**The measurement.** Pairs of scans of one recording `gap_s` apart, kept where the robot moved (`min_move_m` or
`min_turn_deg`): both scans' returns within `max_range_m` put into the world frame, and the median distance from each
point of the later scan to the nearest point of the earlier one. Static structure dominates a scan, so the right
conventions give the smallest residual. Each alternative changes one thing: no odometry at all (the earlier pose for
both), the laser turned by a fixed yaw, the laser mirrored, the pose's heading negated, and the poses read a few scans
early or late.

    python odometry_alignment.py --dataset jrdb
    python odometry_alignment.py --dataset frog --mode official

It loads the split's scans: run it only with no training job alive (`memory/gotchas.md`).
"""

import json
import sys
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.spatial import cKDTree

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

#: The alternatives, each one change from the conventions the memory uses: (yaw offset of the laser, mirrored laser,
#: negated heading, ignore the odometry).
CONVENTIONS: Dict[str, Tuple[float, bool, bool, bool]] = {
    "as used": (0.0, False, False, False),
    "no odometry": (0.0, False, False, True),
    "laser yaw +90": (np.pi / 2, False, False, False),
    "laser yaw -90": (-np.pi / 2, False, False, False),
    "laser yaw 180": (np.pi, False, False, False),
    "laser mirrored": (0.0, True, False, False),
    "heading negated": (0.0, False, True, False),
}


def world_points(ranges: np.ndarray, bearings: np.ndarray, pose: np.ndarray, yaw: float = 0.0, mirror: bool = False,
                 negate_heading: bool = False) -> np.ndarray:
    """Returns `[P, 2]` in the world frame the way `sensor_to_world` builds them -- detection frame x right, y forward,
    the beam at bearing `phi` at `(-r sin phi, r cos phi)` -- after the alternative's change to the laser or the pose."""
    phi = (-bearings if mirror else bearings) + yaw
    fwd, left = ranges * np.cos(phi), ranges * np.sin(phi)
    x0, y0, th = pose
    th = -th if negate_heading else th
    return np.stack([x0 + np.cos(th) * fwd - np.sin(th) * left, y0 + np.sin(th) * fwd + np.cos(th) * left], axis=1)


def residual(a: Tuple[np.ndarray, np.ndarray, np.ndarray], b: Tuple[np.ndarray, np.ndarray, np.ndarray],
             convention: Tuple[float, bool, bool, bool]) -> float:
    """The median distance from scan `b`'s world points to scan `a`'s nearest, each scan `(ranges, bearings, pose)`."""
    yaw, mirror, negate, ignore = convention
    pose_b = a[2] if ignore else b[2]
    pa = world_points(*a, yaw=yaw, mirror=mirror, negate_heading=negate)
    pb = world_points(b[0], b[1], pose_b, yaw=yaw, mirror=mirror, negate_heading=negate)
    return float(np.median(cKDTree(pa).query(pb)[0]))


def pairs(split, rate_hz: float, gap_s: float, min_move_m: float, min_turn_deg: float, limit: int, seed: int = 0):
    """Frame pairs `(i, i + gap)` inside one recording where the robot moved, at most `limit` of them, drawn evenly."""
    gap = max(1, round(gap_s * rate_hz))
    i = np.arange(len(split.scans) - gap)
    same = split.start[i] == split.start[i + gap]
    move = np.hypot(*(split.poses[i + gap, :2] - split.poses[i, :2]).T)
    turn = np.degrees(np.abs(np.angle(np.exp(1j * (split.poses[i + gap, 2] - split.poses[i, 2])))))
    keep = i[same & ((move >= min_move_m) | (turn >= min_turn_deg))]
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(keep, min(limit, len(keep)), replace=False)) if len(keep) else keep, gap, float(np.mean(same & (move >= min_move_m)))


def main() -> int:
    from train_takheliped import DATASETS, load_frames

    ap = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="jrdb")
    ap.add_argument("--mode", default=None, help="the partition; the dataset's own default when left out")
    ap.add_argument("--split", default="test")
    ap.add_argument("--gap-s", type=float, default=0.5)
    ap.add_argument("--min-move-m", type=float, default=0.3)
    ap.add_argument("--min-turn-deg", type=float, default=10.0)
    ap.add_argument("--max-range-m", type=float, default=15.0)
    ap.add_argument("--pairs", type=int, default=400)
    ap.add_argument("--shifts", type=int, default=6, help="poses read up to this many scans early and late")
    args = ap.parse_args()
    spec = DATASETS[args.dataset]
    split = load_frames(args.split, args.mode or spec.partitions[0], spec)
    bearings = np.asarray(spec.angles(), np.float64)
    chosen, gap, moving = pairs(split, spec.rate_hz, args.gap_s, args.min_move_m, args.min_turn_deg, args.pairs)

    def scan(f, pose_index=None):
        r = np.asarray(split.scans[f], np.float64)
        ok = np.isfinite(r) & (r > 0.05) & (r < args.max_range_m)
        return r[ok], bearings[ok], split.poses[f if pose_index is None else pose_index]

    out = {"dataset": args.dataset, "split": args.split, "pairs": int(len(chosen)), "gap_scans": gap,
           "share_of_pairs_moving": moving}
    if not len(chosen):
        print(json.dumps(out, indent=1))
        return 0
    out["median_residual_m"] = {name: float(np.median([residual(scan(f), scan(f + gap), c) for f in chosen]))
                                for name, c in CONVENTIONS.items()}
    last = len(split.scans) - 1
    out["clock_shift_scans"] = {
        str(shift): float(np.median([residual(scan(f, min(max(f + shift, 0), last)), scan(f + gap, min(max(f + gap + shift, 0), last)),
                                              CONVENTIONS["as used"]) for f in chosen]))
        for shift in range(-args.shifts, args.shifts + 1)}
    print(json.dumps(out, indent=1))
    target = _HERE.parent / "results" / f"odometry_alignment_{args.dataset}_{args.split}.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
