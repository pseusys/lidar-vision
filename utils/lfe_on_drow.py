#!/usr/bin/env python3
"""LFE trained on DROW by its authors' own code: DROW written in their HDF5 layout, their detections scored here.

LFE (robotics-upo/2DLaserPeopleBenchmark) was published on FROG alone. Its `DataLoader` already knows a 450-beam scan
as DROW's (0.2-15 m, 225 deg, a 0.35 m person), but the repository ships no DROW converter, so this writes one the way
their FROG converter writes FROG: every annotated scan with its people as circles of (x, y, r, distance, angle,
angular radius), people outside their scan limits dropped, the rest ordered back to front. Training, inference and
the peak and anchor parsing are theirs, run as released by `lfe_upstream.py`; what comes back here is their test
scripts' detections, scored by `score_detections` against the same person labels at the same 0.5 m radius as
`evaluate.py` scores every other DROW model.

Their frame is x forward and y left, beam i at -112.5 + 0.5 i deg; this project's beam i sits at -112.25 + 0.5 i deg,
x right and y forward. The same beam is therefore 0.25 deg lower in theirs, and every label and detection crosses
between the two with that one rotation, so a person stays on the beams that saw it.

    python lfe_on_drow.py export                     # drow_train_val.h5, drow_train.h5, drow_test.h5
    python lfe_on_drow.py score DETECTIONS.npz --split test --json ../results/lfe_drow_seg_test.json
"""
import argparse
import json
from pathlib import Path
from typing import Sequence, Tuple

import h5py
import numpy as np

from takheliped.utils.drow_utils import laser_angles
from train_takheliped import DROW, MATCH_RADIUS_M, load_frames, score_detections

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "library" / "takheliped" / "include" / "lfe_upstream" / "drow"

#: Their `DataLoader`'s constants for a 450-beam scan.
PERSON_RADIUS_M = 0.35
SCAN_NEAR_M, SCAN_FAR_M = 0.2, 15.0
SCAN_FOV = np.radians(225)
LFE_ANGLES = np.linspace(-SCAN_FOV / 2, SCAN_FOV / 2, 450, endpoint=False)
#: Their bearing of a beam minus ours: -0.25 deg.
SHIFT = float(LFE_ANGLES[0] - np.float64(laser_angles(450)[0]))

#: One split as `write_h5` takes it: every scan `[F, 450]`, its time `[F]`, the annotated scans' indices, their
#: people as (range, bearing) in this project's frame, and the value written to their `split` field (0 train, 1 val).
Part = Tuple[np.ndarray, np.ndarray, np.ndarray, Sequence[np.ndarray], int]


def to_lfe_xy(polar: np.ndarray) -> np.ndarray:
    """People `[P, 2]` of (range, bearing) in this project's frame, as (x, y) in LFE's."""
    polar = np.asarray(polar, np.float64).reshape(-1, 2)
    angle = polar[:, 1] + SHIFT
    return np.c_[polar[:, 0] * np.cos(angle), polar[:, 0] * np.sin(angle)]


def from_lfe_xy(xy: np.ndarray) -> np.ndarray:
    """Points `[P, 2]` in LFE's frame, as this project's (x right, y forward) -- `project_cartesian_from_polar`'s frame."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    r, phi = np.hypot(xy[:, 0], xy[:, 1]), np.arctan2(xy[:, 1], xy[:, 0]) - SHIFT
    return np.c_[-r * np.sin(phi), r * np.cos(phi)]


def circles(polar: np.ndarray) -> np.ndarray:
    """One scan's people as their FROG converter writes a scan's circles: (x, y, r, distance, angle, angular radius)
    `[P, 6]`, people outside the scan's range and field of view dropped, back to front and then counterclockwise."""
    xy = to_lfe_xy(polar)
    dist, angle = np.hypot(xy[:, 0], xy[:, 1]), np.arctan2(xy[:, 1], xy[:, 0])
    keep = (dist >= SCAN_NEAR_M) & (dist < SCAN_FAR_M) & (angle >= -SCAN_FOV / 2) & (angle < SCAN_FOV / 2)
    rows = np.c_[xy, np.full(len(xy), PERSON_RADIUS_M), dist, angle, np.arctan2(PERSON_RADIUS_M, dist)][keep].astype(np.float32)
    return rows[np.lexsort((rows[:, 4], -rows[:, 3]))]


def write_h5(path: Path, parts: Sequence[Part]) -> None:
    """The annotated scans of `parts`, in order, as one file their `DataLoader` reads."""
    scans, times, rows, split = [], [], [], []
    for part_scans, part_times, annotated, people, split_id in parts:
        annotated = np.asarray(annotated, np.int64)
        scans.append(np.asarray(part_scans, np.float32)[annotated])
        times.append(np.asarray(part_times, np.float64)[annotated])
        rows.extend(circles(p) for p in people)
        split.append(np.full(len(annotated), split_id, np.uint8))
    num = np.array([len(r) for r in rows], np.uint32)
    with h5py.File(path, "w") as f:
        f.create_dataset("timestamps", data=np.concatenate(times))
        f.create_dataset("scans", data=np.concatenate(scans))
        f.create_dataset("circles", data=np.concatenate(rows) if rows else np.zeros((0, 6), np.float32))
        f.create_dataset("circle_idx", data=(np.cumsum(num) - num).astype(np.uint32))
        f.create_dataset("circle_num", data=num)
        f.create_dataset("split", data=np.concatenate(split))


def score(npz: Path, people_xy: Sequence[np.ndarray], radius: float = MATCH_RADIUS_M) -> dict:
    """Their test script's detections (`people` of score, x, y, with `idxs` and `nums` per scan), scored against
    `people_xy` -- one array per scan of the file, in this project's frame."""
    with np.load(npz) as f:
        people, idxs, nums = f["people"].reshape(-1, 3), f["idxs"], f["nums"]
    if len(nums) != len(people_xy):
        raise ValueError(f"{npz} holds {len(nums)} scans and the split {len(people_xy)}")
    frames = [(people[i:i + n, 0], from_lfe_xy(people[i:i + n, 1:3]), np.asarray(gt, np.float32).reshape(-1, 2))
              for i, n, gt in zip(idxs.astype(np.int64), nums.astype(np.int64), people_xy)]
    return score_detections(frames, radius)


def _part(name: str, split_id: int) -> Part:
    split = load_frames(name, "official", DROW)
    return split.scans, split.time, split.annotated, split.people_polar, split_id


def export(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    train = _part("train", 0)
    write_h5(out / "drow_train_val.h5", [train, _part("val", 1)])
    write_h5(out / "drow_train.h5", [train])
    del train
    write_h5(out / "drow_test.h5", [_part("test", 0)])
    for name in ("drow_train_val.h5", "drow_train.h5", "drow_test.h5"):
        with h5py.File(out / name, "r") as f:
            print(f"wrote {out / name}: {len(f['scans'])} scans, {len(f['circles'])} people", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("export", help="write DROW's official splits in their layout").add_argument("--out", type=Path, default=DATA)
    scoring = commands.add_parser("score", help="score one of their test scripts' outputs")
    scoring.add_argument("npz", type=Path)
    scoring.add_argument("--split", choices=("train", "test"), required=True)
    scoring.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "export":
        export(args.out)
        return
    result = dict(score(args.npz, load_frames(args.split, "official", DROW).people_xy), npz=args.npz.name, split=args.split)
    print(f"{args.npz.name} on DROW {args.split}: AP {result['ap']:.2%} over {result['frames']} frames, {result['people']} people")
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
