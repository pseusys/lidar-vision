#!/usr/bin/env python3
"""The no-training readings that decide whether a rejected idea's reopen condition holds (decided 2026-11-28).

`memory/rejected-ideas.md` was reviewed against FROG, DROW, JRDB and Sixth-Sense, and several conditions turned out to be
met on paper by a dataset added after the entry was written, without ever being measured. Each reading here answers one,
from a dataset's test candidates as stage 3 receives them -- every candidate down to the floor, the labels, the poses:

- **floor coverage**: the share of annotated people with any candidate within 0.5 m -- the parallel decoders' entry
  reopens only well below 98%;
- **displaced**: the share with none within 0.5 m but one within 0.8 m -- what a position correction scored at 0.5 m
  could recover;
- **close pairs**: the share with another label within 0.6 m -- the range-split decoder's entry reopens on a dataset
  where most people have one (FROG has 9%);
- **stationary**: the share of test time the robot stands still (under 0.05 m/s and 2 deg/s over a second) --
  world-location persistence reopens on a platform that does.

The association entries' reading -- a live slot within 0.5 m at three gates -- is `memory_diagnosis.py --slot-rules`'s.

    python reopen_audit.py --dataset jrdb --stage2 ../checkpoints_three_horizon/jrdb_field_k5_enclose_s0/step2_calibration.best.pth \\
        --out ../results/reopen_audit_jrdb.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from train_takheliped import (DATASETS, DEFAULT_DATASET, DEFAULT_MODE, MATCH_RADIUS_M, PARTITIONS, Split,  # noqa: E402
                              dataset_spec, detect_device, load_split)

CHUNK = 512


def _nearest_candidate(split: Split) -> np.ndarray:
    """Each annotated frame's labels' distance to their nearest valid candidate `[A, G]`, inf where a label is absent."""
    d = split.data
    frames = np.nonzero(d.annotated)[0]
    out = []
    for chunk in np.array_split(frames, max(1, len(frames) // CHUNK)):
        gap = np.linalg.norm(d.gt_xy[chunk][:, :, None].astype(np.float32) - d.xy[chunk][:, None].astype(np.float32), axis=-1)
        gap = np.where(d.valid[chunk][:, None], gap, np.inf)
        nearest = gap.min(axis=-1) if gap.shape[-1] else np.full(gap.shape[:2], np.inf)
        out.append(np.where(d.gt_valid[chunk], nearest, np.nan))
    return np.concatenate(out) if out else np.zeros((0, 0))


def floor_coverage(split: Split, radius: float = MATCH_RADIUS_M) -> float:
    nearest = _nearest_candidate(split)
    people = ~np.isnan(nearest)
    return float((nearest[people] <= radius).mean()) if people.any() else float("nan")


def displaced_share(split: Split, inner: float = MATCH_RADIUS_M, outer: float = 0.8) -> float:
    nearest = _nearest_candidate(split)
    people = ~np.isnan(nearest)
    return float(((nearest[people] > inner) & (nearest[people] <= outer)).mean()) if people.any() else float("nan")


def close_pair_share(split: Split, gap_m: float = 0.6) -> float:
    d = split.data
    frames = np.nonzero(d.annotated)[0]
    close, people = 0, 0
    for chunk in np.array_split(frames, max(1, len(frames) // CHUNK)):
        xy, valid = d.gt_xy[chunk].astype(np.float32), d.gt_valid[chunk]
        gap = np.linalg.norm(xy[:, :, None] - xy[:, None], axis=-1)
        other = valid[:, :, None] & valid[:, None] & ~np.eye(xy.shape[1], dtype=bool)[None]
        close += int((valid & (np.where(other, gap, np.inf).min(axis=-1) <= gap_m)).sum())
        people += int(valid.sum())
    return close / people if people else float("nan")


def stationary_share(split: Split, window_s: float = 1.0, speed_m_per_s: float = 0.05, turn_deg_per_s: float = 2.0) -> float:
    """The share of frames, with a pose at least `window_s` before them, over which the robot moved and turned less than
    those rates."""
    d = split.data
    still, counted = 0, 0
    for o, n in zip(split.offsets, split.lengths):
        t, pose = d.time[o:o + n], d.pose[o:o + n].astype(np.float64)
        ref = np.searchsorted(t, t - window_s, side="right") - 1
        ok = ref >= 0
        if not ok.any():
            continue
        i, j = np.nonzero(ok)[0], ref[ok]
        span = t[i] - t[j]
        moved = np.linalg.norm(pose[i, :2] - pose[j, :2], axis=1)
        turned = np.abs(np.angle(np.exp(1j * (pose[i, 2] - pose[j, 2]))))
        still += int(((moved < speed_m_per_s * span) & (turned < np.radians(turn_deg_per_s) * span)).sum())
        counted += len(i)
    return still / counted if counted else float("nan")


def audit(split: Split) -> Dict[str, float]:
    d = split.data
    people = int(d.gt_valid[d.annotated].sum())
    frames = int(d.annotated.sum())
    return dict(people=people, annotated_frames=frames, people_per_frame=people / max(frames, 1),
                floor_coverage_0_5m=floor_coverage(split), displaced_0_5_to_0_8m=displaced_share(split),
                close_pairs_0_6m=close_pair_share(split), stationary_share=stationary_share(split))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", type=Path, required=True, help="the stage 2 whose test candidates are read (from its cache)")
    ap.add_argument("--dataset", choices=tuple(DATASETS), default=DEFAULT_DATASET)
    ap.add_argument("--frog-mode", choices=PARTITIONS, default=DEFAULT_MODE)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    device, _ = detect_device()
    split = load_split(args.split, 0, args.stage2, device, args.frog_mode, dataset_spec(args))
    result = dict(dataset=args.dataset, stage2=str(args.stage2), split=args.split, **audit(split))
    for key, value in result.items():
        print(f"{key:>24}: {value}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
