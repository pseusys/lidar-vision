#!/usr/bin/env python3
"""LFE trained on DROW and JRDB by its authors' own code: each written in their HDF5 layout, their detections scored here.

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

JRDB is the same with one more scan their loader knows (`lfe_upstream.JRDB_SCAN`): DR-SPAAM's 1,091 beams on
`linspace(-pi, pi)`, widened by the beam after pi -- beam 1, wrapped -- to 1,092, which their network's pools divide.
Their grid then starts one beam's spacing below this project's, and the same single rotation carries every label across.
Its people are scored as every JRDB cell is, DR-SPAAM's way: the labels the laser sees, at 0.5 m.

Sixth-Sense is two scans: training and val read the camera's crop widened to 66 rays -- one more ray of the same fused
scan each side of the 64 every other model reads, the camera's 65 deg rounded up to the multiple of 6 their network's
pools take (decided 2026-12-18) -- and test reads the test recording's full 360-ray circle against OptiTrack, the stalled
laser's rows unscored, as every cell of that row is read. Their network takes any width, so the model trained on the
one reads the other; each split is written on its own grid and scored on it (`Layout.of`).

`sixth-sense-window` trains on the whole circle the way TAKHeLiPeD's memory does (decided 2026-12-19): training and val
are the 360 rays in the camera's frame with the 66-ray crop's labels, turned three rays further so that crop -- rays
144-209 as written -- lies on whole sectors of their 6-ray grid, 24 to 34, and their loss keeps to it
(`lfe_upstream.py --window`, `lfe_window.py`); test is the same circle the crop-trained model is read on.

`sixth-sense-window-blanked` is its control (decided 2026-12-23): the same layout, trained the same way, with every
training ray outside the window written as the fused scan's empty 10 m, which their loader reads as no return -- the
crop's view at the circle's width. Back near the crop-trained figure says the circle's context collapses the window
run; still collapsed says the masked loss does. A test circle's score is also split at the camera's window (`by_window`).

    python lfe_on_drow.py export                     # drow_train_val.h5, drow_train.h5, drow_test.h5
    python lfe_on_drow.py export --dataset jrdb      # jrdb_train_val.h5, jrdb_train.h5, jrdb_test.h5
    python lfe_on_drow.py export --dataset sixth-sense
    python lfe_on_drow.py export --dataset sixth-sense-window
    python lfe_on_drow.py export --dataset sixth-sense-window-blanked
    python lfe_on_drow.py score DETECTIONS.npz --split test --json ../results/lfe_drow_seg_test.json
"""
import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Sequence, Tuple

import h5py
import numpy as np

from lfe_upstream import (DROW_DATA, JRDB_DATA, JRDB_SCAN, SIXTH_SENSE_CIRCLE_SCAN, SIXTH_SENSE_CROP_SCAN, SIXTH_SENSE_DATA,
                          SIXTH_SENSE_TURN, SIXTH_SENSE_WINDOW)
from takheliped.datasets.jrdb_dataset import jrdb_laser_angles
from takheliped.datasets.sixth_sense_dataset import N_RAYS, SixthSense_Dataset, circle_angles, crop_angles
from takheliped.utils.drow_utils import laser_angles
from sixth_sense_parts import window_frames
from train_takheliped import (DROW, JRDB, MATCH_RADIUS_M, SIXTH_SENSE, SIXTH_SENSE_CIRCLE, DatasetSpec, load_frames,
                              score_detections)

#: Their `DataLoader`'s constants for a 450-beam scan.
PERSON_RADIUS_M = 0.35
SCAN_NEAR_M, SCAN_FAR_M = 0.2, 15.0
SCAN_FOV = np.radians(225)
LFE_ANGLES = np.linspace(-SCAN_FOV / 2, SCAN_FOV / 2, 450, endpoint=False)
#: Their bearing of a beam minus ours: -0.25 deg.
SHIFT = float(LFE_ANGLES[0] - np.float64(laser_angles(450)[0]))


@dataclass(frozen=True, eq=False)
class Layout:
    """A dataset as their `DataLoader` reads it: this project's beam bearings, the width written -- more than the scan's
    on a closed circle, the extra beams wrapped from its start -- their constants for it, and the partition its splits
    are read from. `test` is the test split's own layout where it is read on another scan than training's. `turn`
    writes a closed circle that many beams on, written beam `j` being the scan's `j + turn` and `ours` its bearing; and
    `window`, (first, count), the written beams the labels cover, to which training keeps its loss; `blank_outside`
    writes every other beam of a training file as `far_m`, no return."""
    name: str
    ours: np.ndarray
    width: int
    near_m: float
    far_m: float
    fov: float
    person_radius_m: float
    data: Path
    spec: DatasetSpec
    partition: str = "official"
    test: Optional["Layout"] = None
    turn: int = 0
    window: Optional[Tuple[int, int]] = None
    blank_outside: bool = False

    def of(self, split: str) -> "Layout":
        """The layout `split` is written and scored on."""
        return self.test if split == "test" and self.test is not None else self

    @property
    def shift(self) -> float:
        """Their bearing of a beam minus ours."""
        return float(-self.fov / 2 - self.ours[0])

    def widen(self, scans: np.ndarray) -> np.ndarray:
        extra = self.width - len(self.ours)
        return scans if extra == 0 else np.concatenate([scans, scans[:, 1:1 + extra]], axis=1)


def _sixth_sense_circle_labelled_as_crop(split: str, missing_return_m: Optional[float], mode: str):
    """Sixth-Sense's whole circle in the camera's frame, with the labels of LFE's 66-ray crop."""
    return SixthSense_Dataset(split=split, partition=mode, view="crop", crop_rays=N_RAYS,
                              label_rays=SIXTH_SENSE_CROP_SCAN[0], verbose=False)


def _sixth_sense_crop(split: str, missing_return_m: Optional[float], mode: str):
    """Sixth-Sense's camera crop at LFE's width, `SIXTH_SENSE_CROP_SCAN`'s 66 rays."""
    return SixthSense_Dataset(split=split, partition=mode, view="crop", crop_rays=SIXTH_SENSE_CROP_SCAN[0], verbose=False)


def _layout(name: str, ours: np.ndarray, scan: tuple, data: Path, spec: DatasetSpec, **kw) -> Layout:
    """A layout from `lfe_upstream.py --scan`'s entry: (width, near m, far m, field of view in degrees, person radius m)."""
    width, near, far, fov_deg, radius = scan
    return Layout(name, np.asarray(ours, np.float64), int(width), near, far, float(np.radians(fov_deg)), radius, data, spec, **kw)


SIXTH_SENSE_LFE_CROP = replace(SIXTH_SENSE, name="sixth-sense-lfe-crop", source_beams=SIXTH_SENSE_CROP_SCAN[0],
                               fov_deg=float(SIXTH_SENSE_CROP_SCAN[3]), loader=_sixth_sense_crop)
SIXTH_SENSE_LFE_WINDOW = replace(SIXTH_SENSE, name="sixth-sense-lfe-window", source_beams=N_RAYS, fov_deg=360.0,
                                 loader=_sixth_sense_circle_labelled_as_crop)
_SIXTH_SENSE_TEST = _layout("sixth-sense", circle_angles(), SIXTH_SENSE_CIRCLE_SCAN, SIXTH_SENSE_DATA, SIXTH_SENSE_CIRCLE,
                            partition="official-stall-unscored")
LAYOUTS = {"drow": Layout("drow", laser_angles(450).astype(np.float64), 450, SCAN_NEAR_M, SCAN_FAR_M, float(SCAN_FOV),
                          PERSON_RADIUS_M, DROW_DATA, DROW),
           "jrdb": _layout("jrdb", jrdb_laser_angles(), JRDB_SCAN, JRDB_DATA, JRDB),
           "sixth-sense": _layout("sixth-sense", crop_angles(SIXTH_SENSE_CROP_SCAN[0]), SIXTH_SENSE_CROP_SCAN, SIXTH_SENSE_DATA,
                                  SIXTH_SENSE_LFE_CROP, test=_SIXTH_SENSE_TEST),
           "sixth-sense-window": _layout("sixth-sense-window",
                                         crop_angles(N_RAYS) + np.radians(float(SIXTH_SENSE_TURN)),
                                         SIXTH_SENSE_CIRCLE_SCAN, SIXTH_SENSE_DATA, SIXTH_SENSE_LFE_WINDOW,
                                         test=_SIXTH_SENSE_TEST, turn=SIXTH_SENSE_TURN, window=SIXTH_SENSE_WINDOW)}
LAYOUTS["sixth-sense-window-blanked"] = replace(LAYOUTS["sixth-sense-window"], name="sixth-sense-window-blanked",
                                                blank_outside=True)
#: A detection this confident or more counts as reported, the 2026-12-20 table's confident column.
CONFIDENT = 0.5

#: One split as `write_h5` takes it: every scan `[F, 450]`, its time `[F]`, the annotated scans' indices, their
#: people as (range, bearing) in this project's frame, and the value written to their `split` field (0 train, 1 val).
Part = Tuple[np.ndarray, np.ndarray, np.ndarray, Sequence[np.ndarray], int]


def to_lfe_xy(polar: np.ndarray, layout: Layout = LAYOUTS["drow"]) -> np.ndarray:
    """People `[P, 2]` of (range, bearing) in this project's frame, as (x, y) in LFE's."""
    polar = np.asarray(polar, np.float64).reshape(-1, 2)
    angle = polar[:, 1] + layout.shift
    return np.c_[polar[:, 0] * np.cos(angle), polar[:, 0] * np.sin(angle)]


def from_lfe_xy(xy: np.ndarray, layout: Layout = LAYOUTS["drow"]) -> np.ndarray:
    """Points `[P, 2]` in LFE's frame, as this project's (x right, y forward) -- `project_cartesian_from_polar`'s frame."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    r, phi = np.hypot(xy[:, 0], xy[:, 1]), np.arctan2(xy[:, 1], xy[:, 0]) - layout.shift
    return np.c_[-r * np.sin(phi), r * np.cos(phi)]


def circles(polar: np.ndarray, layout: Layout = LAYOUTS["drow"]) -> np.ndarray:
    """One scan's people as their FROG converter writes a scan's circles: (x, y, r, distance, angle, angular radius)
    `[P, 6]`, people outside the scan's range and field of view dropped, back to front and then counterclockwise."""
    xy = to_lfe_xy(polar, layout)
    dist, angle = np.hypot(xy[:, 0], xy[:, 1]), np.arctan2(xy[:, 1], xy[:, 0])
    keep = (dist >= layout.near_m) & (dist < layout.far_m) & (angle >= -layout.fov / 2) & (angle < layout.fov / 2)
    radius = layout.person_radius_m
    rows = np.c_[xy, np.full(len(xy), radius), dist, angle, np.arctan2(radius, dist)][keep].astype(np.float32)
    return rows[np.lexsort((rows[:, 4], -rows[:, 3]))]


def write_h5(path: Path, parts: Sequence[Part], layout: Layout = LAYOUTS["drow"]) -> None:
    """The annotated scans of `parts`, in order, as one file their `DataLoader` reads."""
    scans, times, rows, split = [], [], [], []
    for part_scans, part_times, annotated, people, split_id in parts:
        annotated = np.asarray(annotated, np.int64)
        written = layout.widen(np.roll(np.asarray(part_scans, np.float32)[annotated], -layout.turn, axis=1))
        if layout.blank_outside:
            first, count = layout.window
            written[:, :first] = written[:, first + count:] = layout.far_m
        scans.append(written)
        times.append(np.asarray(part_times, np.float64)[annotated])
        rows.extend(circles(p, layout) for p in people)
        split.append(np.full(len(annotated), split_id, np.uint8))
    num = np.array([len(r) for r in rows], np.uint32)
    with h5py.File(path, "w") as f:
        f.create_dataset("timestamps", data=np.concatenate(times))
        f.create_dataset("scans", data=np.concatenate(scans))
        f.create_dataset("circles", data=np.concatenate(rows) if rows else np.zeros((0, 6), np.float32))
        f.create_dataset("circle_idx", data=(np.cumsum(num) - num).astype(np.uint32))
        f.create_dataset("circle_num", data=num)
        f.create_dataset("split", data=np.concatenate(split))


def npz_frames(npz: Path, people_xy: Sequence[np.ndarray], layout: Layout = LAYOUTS["drow"]) -> list:
    """Their test script's detections (`people` of score, x, y, with `idxs` and `nums` per scan) as one (scores, xy,
    people) per scan, against `people_xy` -- one array per scan of the file, in this project's frame."""
    with np.load(npz) as f:
        people, idxs, nums = f["people"].reshape(-1, 3), f["idxs"], f["nums"]
    if len(nums) != len(people_xy):
        raise ValueError(f"{npz} holds {len(nums)} scans and the split {len(people_xy)}")
    return [(people[i:i + n, 0], from_lfe_xy(people[i:i + n, 1:3], layout), np.asarray(gt, np.float32).reshape(-1, 2))
            for i, n, gt in zip(idxs.astype(np.int64), nums.astype(np.int64), people_xy)]


def score(npz: Path, people_xy: Sequence[np.ndarray], radius: float = MATCH_RADIUS_M, layout: Layout = LAYOUTS["drow"]) -> dict:
    """`npz_frames` scored."""
    return score_detections(npz_frames(npz, people_xy, layout), radius)


def by_window(frames: Sequence[tuple]) -> dict:
    """Person AP inside the camera's window and outside it, detections and people cut alike at its edge
    (`sixth_sense_parts.window_frames`), with each side's detections at `CONFIDENT` or more a frame."""
    split = {}
    for side in ("inside", "outside"):
        part = window_frames(frames, inside=side == "inside")
        confident = float(np.mean([np.count_nonzero(np.asarray(s) >= CONFIDENT) for s, _, _ in part]))
        split[side] = dict(score_detections(part), confident_per_frame=confident)
    return split


def scored(npz: Path, people_xy: Sequence[np.ndarray], layout: Layout) -> dict:
    """`score`, and on Sixth-Sense's test circle `by_window` too."""
    frames = npz_frames(npz, people_xy, layout)
    result = score_detections(frames)
    if layout is _SIXTH_SENSE_TEST:
        result["window"] = by_window(frames)
    return result


def _part(name: str, split_id: int, layout: Layout) -> Part:
    layout = layout.of(name)
    split = load_frames(name, layout.partition, layout.spec)
    return split.scans, split.time, split.annotated, split.people_polar, split_id


def export(out: Path, layout: Layout) -> None:
    out.mkdir(parents=True, exist_ok=True)
    names = [f"{layout.name}_{part}.h5" for part in ("train_val", "train", "test")]
    train = _part("train", 0, layout)
    write_h5(out / names[0], [train, _part("val", 1, layout)], layout)
    write_h5(out / names[1], [train], layout)
    del train
    write_h5(out / names[2], [_part("test", 0, layout)], layout.of("test"))
    for name in names:
        with h5py.File(out / name, "r") as f:
            print(f"wrote {out / name}: {len(f['scans'])} scans, {len(f['circles'])} people", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    exporting = commands.add_parser("export", help="write a dataset's official splits in their layout")
    exporting.add_argument("--dataset", choices=tuple(LAYOUTS), default="drow")
    exporting.add_argument("--out", type=Path, default=None, help="default: the dataset's folder in their repository")
    scoring = commands.add_parser("score", help="score one of their test scripts' outputs")
    scoring.add_argument("npz", type=Path)
    scoring.add_argument("--dataset", choices=tuple(LAYOUTS), default="drow")
    scoring.add_argument("--split", choices=("train", "test"), required=True)
    scoring.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    layout = LAYOUTS[args.dataset]
    if args.command == "export":
        export(args.out or layout.data, layout)
        return
    layout = layout.of(args.split)
    people = load_frames(args.split, layout.partition, layout.spec).people_xy
    result = dict(scored(args.npz, people, layout), npz=args.npz.name, dataset=args.dataset, split=args.split)
    print(f"{args.npz.name} on {args.dataset} {args.split}: AP {result['ap']:.2%} over {result['frames']} frames, {result['people']} people")
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
