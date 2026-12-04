#!/usr/bin/env python3
"""Sixth-Sense: the full-circle run scored inside each frame's camera window, and outside it.

Their released model reads the full circle and is scored inside the camera's 64 degrees afterwards (44.94% by this
project's AP, `sixth_sense_baseline.py`). This is TAKHeLiPeD read the same way: a stage 2 + memory pair replayed on
all 360 rays of the test recording, its detections and OptiTrack's labels then kept inside each frame's window by the
crop's own rule (`SixthSense_Dataset`), stage 2's candidates and the whole detector alike. The labels kept must number
the crop view's own, which checks the window against the real data; a mismatch raises.

`--window-only-input` is the diagnosis that placed the crop run's memory loss (`CHANGELOG.md`, 2026-11-27): the memory
is handed only the candidates inside the window, in the circle's plain room frame, as the camera's moving view would
hand them.

    python sixth_sense_window.py --stage2 <circular stage 2> --memory <memory> --out ../results/sixth_sense_window_s0.json
"""
import argparse
import json
from pathlib import Path
from typing import List, Sequence, Tuple

import h5py
import numpy as np

from takheliped.datasets.sixth_sense_dataset import CROP_RAYS, SixthSense_Dataset, _wrap, crop_window, mask_centre

#: Half the crop's width: a label at most this far from the frame's axis is in the crop.
HALF = float(np.radians(CROP_RAYS / 2))

Frame = Tuple[np.ndarray, np.ndarray, np.ndarray]


def bearing(xy: np.ndarray) -> np.ndarray:
    """Bearings of points `[P, 2]` in this project's laser frame, x = -r sin(phi), y = r cos(phi)."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return np.arctan2(-xy[:, 0], xy[:, 1])


def _inside(xy: np.ndarray, centre: float) -> np.ndarray:
    return np.abs(_wrap(bearing(xy) - centre)) <= HALF


def split_by_window(frames: Sequence[Frame], index: Sequence[int], centre: np.ndarray) -> Tuple[List[Frame], List[Frame]]:
    """Each scored frame (scores, detections, labels), whose packed index picks its window's centre, as the part inside
    the window and the part outside."""
    inside, outside = [], []
    for (scores, xy, people), f in zip(frames, index):
        scores, xy = np.asarray(scores), np.asarray(xy, np.float64).reshape(-1, 2)
        people = np.asarray(people, np.float64).reshape(-1, 2)
        keep, held = _inside(xy, centre[f]), _inside(people, centre[f])
        inside.append((scores[keep], xy[keep], people[held]))
        outside.append((scores[~keep], xy[~keep], people[~held]))
    return inside, outside


def window_valid(xy: np.ndarray, valid: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """The candidate mask `[F, P]` with every candidate outside its frame's window switched off."""
    xy = np.asarray(xy, np.float64)
    phi = np.arctan2(-xy[..., 0], xy[..., 1])
    return np.asarray(valid, bool) & (np.abs(_wrap(phi - centre[:len(xy), None])) <= HALF)


def window_centres() -> np.ndarray:
    """Each test row's window axis, from the camera mask, as the crop view takes it."""
    ds = SixthSense_Dataset(split="test", view="circle", verbose=False)
    with h5py.File(ds.filenames[0], "r") as f:
        mask = np.asarray(f["camera_fov_mask"][:])
    return np.array([crop_window(c)[1] for c in mask_centre(mask)])


def as_the_memory_reads(split, stored):
    """`split` as the memory with stored `args` was trained to read it: stage 2's decoder features kept for a memory that
    reads them, dropped for the featureless one, which serves any stage 2."""
    from train_takheliped import reads_candidate_features, without_features
    return split if reads_candidate_features(stored) else without_features(split)


def main() -> None:
    import torch
    from train_takheliped import DATASETS, DEFAULT_MODE, detect_device, evaluate, evaluation_segments, load_split, object_memory, score_detections

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage2", type=Path, required=True, help="the stage 2 the circle reads, wrapped where adopted")
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--window-only-input", action="store_true", help="hand the memory only the window's candidates")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    centre = window_centres()
    crop_labels = sum(len(p) for p in SixthSense_Dataset(split="test", view="crop", verbose=False).det_wp[0])
    device, _ = detect_device()
    spec = DATASETS["sixth-sense-circle"]
    checkpoint = torch.load(args.memory, map_location=device, weights_only=False)
    split = as_the_memory_reads(load_split("test", 0, args.stage2, device, DEFAULT_MODE, spec), checkpoint.get("args", {}))
    if args.window_only_input:
        split.data.valid = window_valid(split.data.xy, split.data.valid, centre)
    frames: dict = {}
    evaluate(object_memory(checkpoint, split.data.features.shape[-1]).to(device), split, device, 1, 32, evaluation_segments(split, 0, 0, 0),
             frames_out=frames, compute_metrics=False, spec=spec)
    result = dict(stage2=str(args.stage2), memory=str(args.memory), window_only_input=args.window_only_input)
    for name in ("candidates", "memory"):
        inside, outside = split_by_window(frames[name], frames["index"], centre)
        kept = sum(len(p) for _, _, p in inside)
        if kept != crop_labels:
            raise SystemExit(f"the window keeps {kept} labels where the crop view holds {crop_labels}: the window is not the crop's")
        result[name] = {part: {k: float(v) for k, v in score_detections(frames_part).items() if np.isscalar(v)}
                        for part, frames_part in (("circle", frames[name]), ("inside", inside), ("outside", outside))}
        print(f"{name:10s} circle {result[name]['circle']['ap']:.2%} | inside the window {result[name]['inside']['ap']:.2%} "
              f"({kept} labels) | outside {result[name]['outside']['ap']:.2%}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
