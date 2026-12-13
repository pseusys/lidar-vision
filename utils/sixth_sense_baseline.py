#!/usr/bin/env python3
"""Sixth-Sense's released model, scored by its own scorer and by this project's (the two-way comparison, owner 2026-11-26).

Their code and pretrained model are downloaded, never vendored (`library/setup.py`, pinned commit), and run as
released: their FCN reads the row's last 30 fused scans newest first (`scan_virtual_history[:, :30]`), and their
scorer (`detection_and_pose_metrics`) is their test protocol -- OptiTrack's per-ray labels over the full circle,
their own peak suppression, their 28-threshold AP. Its known defects are reported, not fixed (`docs/RESEARCH.md`).

The same outputs are then scored this project's way: their suppression's peaks at its lowest threshold (0.1) become
detections -- the peak's bearing, their distance and presence, each the mean of three rays as their code takes it --
and `score_detections` reads them at 0.5 m against `SixthSense_Dataset`'s people, over the full circle and inside the
camera's crop, the two views TAKHeLiPeD is tested on. `--split val` reads the crop alone, since val is labelled by
the body tracker inside the camera's view and has no OptiTrack.

`--partition official-sanitized` (or `-stall-unscored`) reads this project's way without the test's stalled front laser
(`STALL_S`, 2026-12-05): their model reads each row alone, so both variants score the same rows. Their own scorer stays
on the released file, as released.

`--latency N` instead times their model under this project's protocol: batch 1, `--threads` threads, N consecutive
test rows after a warm-up, their network and their peak suppression timed apart. The 30-scan history is read from
the file, where a robot would build it by moving 29 past scans into the current pose, so the figure is a floor.
`--device cuda` times it on the GPU: the network's phase then includes moving the row there and the prediction back,
since their suppression reads it with `.numpy()`, and the warm-up is 20 rows, since ROCm compiles its kernels on first use.

    python sixth_sense_baseline.py --out ../results/sixth_sense_baseline.json
    python sixth_sense_baseline.py --split val --out ../results/sixth_sense_baseline_val.json
    python sixth_sense_baseline.py --partition official-sanitized --out ../results/sixth_sense_baseline_sanitized.json
    python sixth_sense_baseline.py --latency 2000 --threads 4 --out ../results/sixth_sense_released_latency/latency_cpu_t4.json
    python sixth_sense_baseline.py --latency 2000 --threads 4 --device cuda --out ../results/latency/sixth_sense_gpu_t4.json
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
import yaml

from train_takheliped import score_detections
from takheliped.datasets.sixth_sense_dataset import (
    RAY_ANGLES, SIXTH_SENSE_SPLITS, SixthSense_Dataset, _DATASET_PATH, crop_window, mask_centre,
)

UPSTREAM = Path(__file__).resolve().parents[1] / "library" / "takheliped" / "include" / "sixth_sense_upstream"
#: Untimed rows before the timed ones: one on the CPU, as the published row of 2026-12-05 ran; on the GPU enough for ROCm
#: to have compiled its kernels.
LATENCY_WARMUP = dict(cpu=1, cuda=20)
#: Their threshold grid starts here; a peak below it is in none of their operating points.
LOWEST_THRESHOLD = 0.1


def readings(split: str) -> Tuple[str, ...]:
    """What a split can be scored on: OptiTrack's full circle, which their scorer reads too, exists on test alone."""
    return ("their_scorer", "ours_circle", "ours_crop") if split == "test" else ("ours_crop",)


def summarise(timings: Dict[str, List[float]]) -> Dict[str, object]:
    """Median, p99 and mean of each phase's per-row milliseconds and of their per-row sum."""
    total = np.sum([np.asarray(v, np.float64) for v in timings.values()], axis=0)
    result: Dict[str, object] = {k: dict(median=float(np.median(v)), p99=float(np.percentile(v, 99)), mean=float(np.mean(v)))
                                 for k, v in {**timings, "total": total}.items()}
    result["frames"] = int(len(total))
    return result


def latency(model: torch.nn.Module, history: h5py.Dataset, length: int, rows: int, device: str = "cpu",
            warmup: int = 1) -> Dict[str, object]:
    """Their network and their suppression, one row at a time on `device`, the first `warmup` rows untimed. On the GPU the
    network's phase moves the row there and the prediction back, which their suppression needs and a robot pays."""
    timings: Dict[str, List[float]] = {"network": [], "suppression": []}
    with torch.no_grad():
        for i in range(rows + warmup):
            x = torch.from_numpy(np.asarray(history[i:i + 1, :length], np.float32))
            t0 = time.perf_counter()
            pred = {k: v.cpu() for k, v in model(x.to(device)).items()}
            t1 = time.perf_counter()
            peaks(pred)
            t2 = time.perf_counter()
            if i >= warmup:
                timings["network"].append(1000 * (t1 - t0))
                timings["suppression"].append(1000 * (t2 - t1))
    return summarise(timings)


def their_model(upstream: Path, device: str) -> Tuple[torch.nn.Module, dict]:
    """Their FCN with their pretrained weights, built as their `core/test.py` builds it."""
    sys.path.insert(0, str(upstream))
    from lidar_human_pose_estimation.core.model import FCN
    with open(upstream / "model" / "model_pretrained" / "train_config.yaml", "r") as f:
        config = yaml.safe_load(f)
    model = FCN(input_channels=config["history_parameters"]["length"], use_skip_connection=config["fcn_configs"]["use_skip_connection"],
                layer_configs=config["fcn_configs"]["layer_configs"], loss_activation=config["train_configs"]["loss_function"]).to(device)
    model.load_state_dict(torch.load(upstream / "model" / "model_pretrained" / "best.pth", map_location=device))
    return model.eval(), config


@torch.no_grad()
def predict(model: torch.nn.Module, history: h5py.Dataset, length: int, device: str, batch: int = 256) -> Dict[str, torch.Tensor]:
    """Their outputs per ray `[R, 360]` for every row, its input the row's `length` newest fused scans, as their
    `subsample_history` takes them at stride 1."""
    out: Dict[str, List[torch.Tensor]] = {}
    for start in range(0, history.shape[0], batch):
        x = torch.from_numpy(np.asarray(history[start:start + batch, :length], np.float32)).to(device)
        for key, value in model(x).items():
            out.setdefault(key, []).append(value.cpu())
    return {key: torch.cat(values) for key, values in out.items()}


def peaks(pred: Dict[str, torch.Tensor]) -> List[np.ndarray]:
    """Their suppression at its lowest threshold, as detections `[P, 3]` (score, x, y) per row in the base frame."""
    from lidar_human_pose_estimation.utils.post_processing_utils import CircularTensorNMS
    kept = CircularTensorNMS(threshold=LOWEST_THRESHOLD).iterative_peak_nms({"presence": pred["presence"], "distance": pred["distance"]})
    rows = []
    for presence, distance in zip(kept["presence"].numpy(), kept["distance"].numpy()):
        rays = np.flatnonzero(presence > 0)
        bearing = RAY_ANGLES[rays].astype(np.float64)
        rows.append(np.stack([presence[rays], distance[rays] * np.cos(bearing), distance[rays] * np.sin(bearing)], 1))
    return rows


def xy(polar: np.ndarray) -> np.ndarray:
    polar = np.asarray(polar, np.float64).reshape(-1, 2)
    return np.stack([polar[:, 0] * np.cos(polar[:, 1]), polar[:, 0] * np.sin(polar[:, 1])], 1)


def in_crop(detections: np.ndarray, frame: float) -> np.ndarray:
    """`detections` (score, x, y) in the base frame, kept inside the 64-ray crop whose x axis lies at `frame`, and
    turned into that frame, as the crop's labels are."""
    bearing = np.arctan2(detections[:, 2], detections[:, 1]) - frame
    bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
    keep = np.abs(bearing) <= np.radians(32)
    rng = np.hypot(detections[keep, 1], detections[keep, 2])
    return np.stack([detections[keep, 0], rng * np.cos(bearing[keep]), rng * np.sin(bearing[keep])], 1)


def ours(detections: List[np.ndarray], people: List[np.ndarray]) -> Dict[str, float]:
    frames = [(d[:, 0], d[:, 1:], xy(p)) for d, p in zip(detections, people)]
    return {k: float(v) for k, v in score_detections(frames).items() if np.isscalar(v)}


def theirs(pred: Dict[str, torch.Tensor], f: h5py.File) -> Dict[str, float]:
    """Their scorer as released, on their test protocol: OptiTrack's per-ray labels."""
    from lidar_human_pose_estimation.core.metrics import detection_and_pose_metrics
    metrics = detection_and_pose_metrics(
        presence_pred_raw=pred["presence"], presence_true=torch.from_numpy(f["humans_presence_optitrack"][:]),
        dist_pred=pred["distance"], dist_true=torch.from_numpy(f["humans_distance_optitrack"][:]),
        ori_pred=torch.atan2(pred["sine"], pred["cosine"]), ori_true=torch.from_numpy(f["humans_relative_bearing_optitrack"][:]))
    return {"ap": float(metrics["ap"]), "precisions": np.asarray(metrics["precisions"]).tolist(),
            "recalls": np.asarray(metrics["recalls"]).tolist(), "thresholds": np.asarray(metrics["thresholds"]).tolist()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=_DATASET_PATH)
    parser.add_argument("--upstream", type=Path, default=UPSTREAM, help="their package and pretrained model, as setup.py unpacks them")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--partition", choices=("official", "official-sanitized", "official-stall-unscored"), default="official",
                        help="this project's readings on official's rows, or without its stalled laser's")
    parser.add_argument("--latency", type=int, default=0, metavar="N", help="time N consecutive test rows instead of scoring")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for --latency, as this project's protocol")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.latency:
        torch.set_num_threads(args.threads)
    model, config = their_model(args.upstream, args.device)
    name = SIXTH_SENSE_SPLITS[args.split][0]
    path = args.data / name.split("_20")[0] / f"{name}.h5"
    length = config["history_parameters"]["length"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.latency:
        with h5py.File(path, "r") as f:
            result = latency(model, f["scan_virtual_history"], length, args.latency, args.device,
                             LATENCY_WARMUP["cuda" if args.device.startswith("cuda") else "cpu"])
        result.update(device=args.device, threads=torch.get_num_threads(), recording=name, history_read_from_file=True)
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"{args.device}, {torch.get_num_threads()} threads: " + "  ".join(f"{k} {v['median']:.2f} ms (p99 {v['p99']:.2f})"
                                                                 for k, v in result.items() if isinstance(v, dict)), flush=True)
        return
    wanted = readings(args.split)
    with h5py.File(path, "r") as f:
        pred = predict(model, f["scan_virtual_history"], length, args.device)
        frames = [crop_window(c)[1] for c in mask_centre(f["camera_fov_mask"][:])]
        result = {}
        if "their_scorer" in wanted:
            print("their scorer (their protocol) ...", flush=True)
            result["their_scorer"] = theirs(pred, f)
    detections = peaks(pred)
    if "ours_circle" in wanted:
        circle = SixthSense_Dataset(args.data, split=args.split, view="circle", verbose=False, partition=args.partition)
        result["ours_circle"] = ours([detections[r] for r in circle.scored_rows(0)], circle.det_wp[0])
    crop = SixthSense_Dataset(args.data, split=args.split, view="crop", verbose=False, partition=args.partition)
    result["ours_crop"] = ours([in_crop(detections[r], frames[r]) for r in crop.scored_rows(0)], crop.det_wp[0])
    result["model"] = dict(parameters=sum(p.numel() for p in model.parameters()), receptive_field_rays=model.receptive_field,
                           history=config["history_parameters"], split=args.split, recording=name, partition=args.partition)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("this project's AP at 0.5 m: " + ", ".join(f"{k[5:]} {result[k]['ap']:.2%}" for k in wanted if k.startswith("ours"))
          + (f"; their scorer: AP {result['their_scorer']['ap']:.2%}" if "their_scorer" in result else ""), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
