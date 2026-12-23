#!/usr/bin/env python3
"""World-location persistence on JRDB, where the robot stands still (decided 2026-11-29).

The false-positive filters keyed on a world location were rejected on FROG because a moving robot's observation span is
set by its own path: a chair it drives past looks as short-lived as a person. Their reopen condition is a platform that
stands still, and JRDB's robot does for 56.5% of its test (`reopen_audit.py`), while JRDB's false positives are
structures (2026-11-27). So both filters are read on JRDB's whole detector -- the adopted memory's own output, every
detection at its peak-F1 threshold -- causally, frame by frame in time order, on stationary and moving frames apart:

- **detection frequency** (`persistence_map.PersistenceMap`): a detection is dropped where earlier detections have
  piled up more than `tau` of exponentially forgetting evidence over a horizon;
- **a background from raw returns** (`persistence_map.BackgroundMap`): dropped where the scan has hit the same cell at
  a rate of at least `min_rate` for at least `min_span` seconds -- a surface, not a person.

Each setting's price is false positives removed per person lost, against the unfiltered detector on the same frames.
A screen on test, as FROG's was: the settings are swept, not chosen on val, which the write-up must say if one wins.

    python persistence_jrdb.py --dataset jrdb --stage2 <best> --memory <step3a best> --out ../results/persistence_jrdb.json
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from motion_analysis import to_world  # noqa: E402
from nms_sweep import _frame_metrics  # noqa: E402
from persistence_map import BackgroundMap, PersistenceMap, horizon_to_decay  # noqa: E402
from train_takheliped import (DATASETS, DEFAULT_MODE, PARTITIONS, dataset_spec, detect_device, evaluate,  # noqa: E402
                              evaluation_segments, load_split, object_memory, peak_f1_threshold, reads_candidate_features,
                              without_features)

HORIZONS_S = (10.0, 30.0, 60.0)
TAUS = (3.0, 10.0, 30.0)
CELLS_M = (0.25, 0.5)
MIN_RATES = (0.5, 0.7, 0.9)
MIN_SPANS_S = (10.0, 30.0, 100.0)
ASSOC_M = 0.5


def still_frames(t: np.ndarray, pose: np.ndarray, window_s: float = 1.0, speed_m_per_s: float = 0.05,
                 turn_deg_per_s: float = 2.0) -> np.ndarray:
    """Per frame of one recording, whether the robot moved and turned less than those rates since `window_s` before it
    (or since the recording began, for its first second)."""
    t, pose = np.asarray(t, np.float64), np.asarray(pose, np.float64)
    ref = np.maximum(np.searchsorted(t, t - window_s, side="right") - 1, 0)
    span = t - t[ref]
    moved = np.linalg.norm(pose[:, :2] - pose[ref, :2], axis=1)
    turned = np.abs(np.angle(np.exp(1j * (pose[:, 2] - pose[ref, 2]))))
    return (span > 0) & (moved < speed_m_per_s * span) & (turned < np.radians(turn_deg_per_s) * span)


def frequency_pass(frames: Sequence[np.ndarray], cell: float, decay: float, tau: float, numbers: Sequence[int] = None) -> List[np.ndarray]:
    """Which detections `[K, 2]` (world xy) of each frame, in time order, survive the detection-frequency map: each is
    judged on the evidence already at its cell, then adds its own. `numbers` are the frames' raw indices, for the decay."""
    m, kept = PersistenceMap(cell=cell, decay=decay), []
    for f, xy in enumerate(frames):
        frame = f if numbers is None else int(numbers[f])
        keep = np.array([m.query(x, y, frame) <= tau for x, y in np.asarray(xy).reshape(-1, 2)], bool)
        for x, y in np.asarray(xy).reshape(-1, 2):
            m.add(x, y, frame)
        kept.append(keep)
    return kept


def exchange(base: Dict[str, int], filtered: Dict[str, int]) -> float:
    """False positives removed per person lost; inf where none is lost and some are removed."""
    removed, lost = base["fp"] - filtered["fp"], base["tp"] - filtered["tp"]
    if lost <= 0:
        return math.inf if removed > 0 else float("nan")
    return removed / lost


def tally(detections: Sequence[np.ndarray], people: Sequence[np.ndarray], kept: Sequence[np.ndarray], still: np.ndarray) -> Dict[str, Dict[str, int]]:
    out = {side: dict(tp=0, fp=0, people=0) for side in ("still", "moving")}
    for d, g, k, s in zip(detections, people, kept, still, strict=True):
        tp, dup, phantom, _ = _frame_metrics(np.asarray(d)[k], g, ASSOC_M)
        side = out["still" if s else "moving"]
        side["tp"] += tp
        side["fp"] += dup + phantom
        side["people"] += len(g)
    return out


def read(rows: Dict[str, Dict[str, int]], base: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, float]]:
    return {side: dict(**rows[side], exchange=exchange(base[side], rows[side]),
                       fp_removed=base[side]["fp"] - rows[side]["fp"], tp_lost=base[side]["tp"] - rows[side]["tp"]) for side in rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", type=Path, required=True)
    ap.add_argument("--memory", type=Path, required=True)
    ap.add_argument("--dataset", choices=tuple(DATASETS), default="jrdb")
    ap.add_argument("--frog-mode", choices=PARTITIONS, default=DEFAULT_MODE)
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    device, _ = detect_device()
    spec = dataset_spec(args)
    checkpoint = torch.load(args.memory, map_location=device, weights_only=False)
    split = load_split("test", 0, args.stage2, device, args.frog_mode, spec)
    if not reads_candidate_features(checkpoint.get("args", {})):
        split = without_features(split)
    model = object_memory(checkpoint, split.data.features.shape[-1]).to(device)
    played: Dict[str, list] = {}
    evaluate(model, split, device, 1, args.streams, evaluation_segments(split, 0, 0, 0), frames_out=played, spec=spec)
    threshold = peak_f1_threshold(played["memory"])
    order = np.argsort(played["index"], kind="stable")
    index = np.asarray(played["index"])[order]
    frames = [played["memory"][i] for i in order]
    detections = [np.asarray(xy, np.float64).reshape(-1, 2)[np.asarray(s) >= threshold] for s, xy, _ in frames]
    people = [np.asarray(g, np.float64).reshape(-1, 2) for _, _, g in frames]
    recording = np.searchsorted(split.offsets, index, side="right") - 1
    pose, time = split.data.pose[index], split.data.time[index]
    still = np.zeros(len(index), bool)
    for r in np.unique(recording):
        at = recording == r
        still[at] = still_frames(time[at], pose[at])
    world = [to_world(d, p) if len(d) else np.zeros((0, 2)) for d, p in zip(detections, pose, strict=True)]
    print(f"{spec.name} test: {len(frames)} scored frames, {100 * still.mean():.1f}% with the robot still; threshold {threshold:.3f}", flush=True)
    base = tally(detections, people, [np.ones(len(d), bool) for d in detections], still)
    result = dict(dataset=spec.name, threshold=threshold, frames=len(frames), still_share=float(still.mean()), base=base,
                  frequency=[], background=[])
    print(f"  unfiltered: {base}", flush=True)
    for cell in CELLS_M:
        for horizon in HORIZONS_S:
            for tau in TAUS:
                kept = []
                for r in np.unique(recording):
                    at = np.nonzero(recording == r)[0]
                    kept += frequency_pass([world[i] for i in at], cell, horizon_to_decay(horizon, spec.rate_hz), tau, index[at])
                row = dict(cell_m=cell, horizon_s=horizon, tau=tau, **read(tally(detections, people, kept, still), base))
                result["frequency"].append(row)
                print(f"  frequency cell {cell} horizon {horizon:g} s tau {tau:g}: still {row['still']['exchange']:.2f}, moving {row['moving']['exchange']:.2f} FP per FN", flush=True)
    ds = spec.load("test", None, args.frog_mode)
    angles = spec.angles().astype(np.float64)
    for r in np.unique(recording):
        if len(ds.scans[r]) != split.lengths[r]:
            raise SystemExit(f"recording {r}: {len(ds.scans[r])} scans and {split.lengths[r]} candidate frames -- not aligned")
    for cell in (0.25,):
        flags = {(rate, span): [] for rate in MIN_RATES for span in MIN_SPANS_S}
        for r in np.unique(recording):
            bg = BackgroundMap(cell=cell)
            for i in np.nonzero(recording == r)[0]:
                frame = int(index[i] - split.offsets[r])
                scan = np.asarray(ds.scans[r][frame], np.float64)
                hit = scan < spec.max_range_m - 1e-3
                points = np.stack([-scan[hit] * np.sin(angles[hit]), scan[hit] * np.cos(angles[hit])], 1)
                for (rate, span), out in flags.items():
                    span_frames = int(round(span * spec.rate_hz))
                    out.append(np.array([not bg.is_background(x, y, rate, span_frames, radius=0.4) for x, y in world[i]], bool))
                bg.observe(to_world(points, pose[i]) if len(points) else points, int(index[i]))
        for (rate, span), kept in flags.items():
            row = dict(cell_m=cell, min_rate=rate, min_span_s=span, **read(tally(detections, people, kept, still), base))
            result["background"].append(row)
            print(f"  background rate {rate} span {span:g} s: still {row['still']['exchange']:.2f}, moving {row['moving']['exchange']:.2f} FP per FN", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
