#!/usr/bin/env python3
"""A cutout detector trained by `train.py`, scored band by band of range on any dataset.

The cutout normalises every window to a fixed width in metres, where TAKHeLiPeD reads beams; on JRDB it reads 80.26%
under 1.5 m against TAKHeLiPeD's 75.44%, and leads by nothing beyond. This reads the same split on any dataset: the
detections `evaluate_auc` scores, rejoined to their frames and people, then `train_takheliped.range_bands` -- each band's
labels and detections cut alike, its AP, and its misses, duplicates and detections on no one at the whole range's
peak F1. Our detector's side of the same reading is `train_takheliped.py score --eval-range-edges`.

    python cutout_range_split.py --cutout ../checkpoints_drow/drow_t1_drspaam_recipe.pth --dataset drow \\
        --edges 1 1.5 3 5 10 --out ../results/near_range_cutout_drow.json
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List, Tuple

import numpy as np

UTILS = Path(__file__).resolve().parent
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from train_takheliped import MATCH_RADIUS_M, peak_f1_threshold, range_bands, score_detections  # noqa: E402

from takheliped.utils.drow_utils import project_cartesian_from_polar  # noqa: E402

Frame = Tuple[np.ndarray, np.ndarray, np.ndarray]


def frames_from_detections(det: dict, people: Callable[[int, int], np.ndarray]) -> List[Frame]:
    """`evaluate_auc`'s flat detections as one (scores, xy, people) per scored frame, in its order; `people(s, d)` gives
    annotation `d` of recording `s` in the project's Cartesian frame."""
    xy = np.stack([det["x"], det["y"]], 1).astype(np.float64)
    frames = []
    for f, (s, d) in enumerate(det["pairs"]):
        here = det["frames"] == f
        frames.append((det["scores"][here].astype(np.float64), xy[here], np.asarray(people(int(s), int(d)), np.float64).reshape(-1, 2)))
    return frames


def main(argv=None) -> int:
    import torch
    import train as tr
    from evaluate import _load_dataset
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cutout", type=Path, required=True, help="a cutout detector's train.py checkpoint")
    ap.add_argument("--dataset", choices=("frog", "drow", "jrdb"), required=True)
    ap.add_argument("--frog-mode", default="official", help="the partition, FROG's or DROW's")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--edges", type=float, nargs="+", default=[1.0, 1.5, 3.0, 5.0, 10.0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    raw = torch.load(args.cutout, map_location="cpu")
    overrides = {k: raw[k] for k in ("person_only", "cutout_name") if k in raw}
    if "num_scans" in raw:
        overrides["time_frame"] = raw["num_scans"]
    net = tr._build_model(tr._default_args(detector="drow", dataset=args.dataset, **overrides))
    net.load_state_dict(raw["model"])
    ds, cfg = _load_dataset(SimpleNamespace(dataset=args.dataset, split=args.split, frog_mode=args.frog_mode,
                                            eval_time_frame=overrides.get("time_frame", 1)))
    result = tr.evaluate_auc(net, ds, cfg, eval_r=MATCH_RADIUS_M, device="cpu", batch_size=16, dtime=int(raw.get("dtime", 1)),
                             return_detections=True)

    def people(s: int, d: int) -> np.ndarray:
        return np.array([project_cartesian_from_polar(r, phi) for r, phi in np.asarray(ds.det_wp[s][d]).reshape(-1, 2)]).reshape(-1, 2)

    frames = frames_from_detections(result["detections"], people)
    whole = score_detections(frames)
    threshold = peak_f1_threshold(frames)
    bands = range_bands(frames, args.edges, threshold=threshold)
    print(f"{args.cutout.name} on {args.dataset} {args.split}: person AP {result['wp']:.2%} by evaluate_auc, {whole['ap']:.2%} "
          f"by score_detections over {len(frames)} frames; errors at its peak-F1 threshold {threshold:.3f}", flush=True)
    for name, b in bands.items():
        print(f"  {name:>9} m: AP {b['ap']:.2%} over {b['people']} people; missed {b['fn_per_frame']:.3f}, beside a person "
              f"{b['fp_beside_a_person_per_frame']:.3f}, on no one {b['fp_on_no_one_per_frame']:.3f} a frame", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(cutout=str(args.cutout), dataset=args.dataset, split=args.split, ap_evaluate_auc=result["wp"],
                                        whole=whole, threshold=threshold, bands=bands), indent=1, default=float), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
