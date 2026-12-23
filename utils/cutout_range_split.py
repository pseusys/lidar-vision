#!/usr/bin/env python3
"""A cutout detector trained by `train.py`, scored band by band of range on any dataset.

The cutout normalises every window to a fixed width in metres, where TAKHeLiPeD reads beams. This reads its score band
by band on any dataset: the detections `evaluate_auc` scores, rejoined to their frames and people, then
`train_takheliped.range_bands` -- each band's labels and detections cut alike, its AP, and its misses, duplicates and
detections on no one at the whole range's peak F1. `--decoder authors` decodes the same pass by the authors'
suppression instead of the vote grid, the way JRDB's cutout cells are read (decided 2026-12-23). Our detector's side
of the same reading is `train_takheliped.py score --eval-range-edges`.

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


def authors_detections(raw: dict, min_dist: float = 0.5) -> dict:
    """The same inference pass decoded by its authors' suppression (`upstream_scoring.decode_theirs`), in the layout
    `evaluate_auc` returns its own detections in, so `frames_from_detections` rejoins them alike."""
    from upstream_scoring import WP_COLUMN, decode_theirs
    det_x, det_y, det_p, det_f = decode_theirs(raw, min_dist)
    return dict(scores=det_p[:, WP_COLUMN].astype(np.float32), x=det_x, y=det_y, frames=det_f.astype(np.int64),
                n_frames=len(raw["pairs"]), pairs=list(raw["pairs"]))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cutout", type=Path, required=True, help="a cutout detector's train.py checkpoint")
    ap.add_argument("--dataset", choices=("frog", "drow", "jrdb"), required=True)
    ap.add_argument("--frog-mode", default="official", help="the partition, FROG's or DROW's")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--edges", type=float, nargs="+", default=[1.0, 1.5, 3.0, 5.0, 10.0])
    ap.add_argument("--decoder", choices=("vote-grid", "authors"), default="vote-grid",
                    help="decode by this project's vote grid, as `evaluate_auc` does, or by the authors' suppression, "
                         "as JRDB's cutout cells are read (decided 2026-12-23)")
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main(argv=None) -> int:
    import torch
    import train as tr
    from evaluate import _load_dataset
    args = parser().parse_args(argv)

    raw = torch.load(args.cutout, map_location="cpu")
    overrides = {k: raw[k] for k in ("person_only", "cutout_name") if k in raw}
    if "num_scans" in raw:
        overrides["time_frame"] = raw["num_scans"]
    net = tr._build_model(tr._default_args(detector="drow", dataset=args.dataset, **overrides))
    net.load_state_dict(raw["model"])
    ds, cfg = _load_dataset(SimpleNamespace(dataset=args.dataset, split=args.split, frog_mode=args.frog_mode,
                                            eval_time_frame=overrides.get("time_frame", 1)))
    authors = args.decoder == "authors"
    result = tr.evaluate_auc(net, ds, cfg, eval_r=MATCH_RADIUS_M, device="cpu", batch_size=16, dtime=int(raw.get("dtime", 1)),
                             return_detections=not authors, return_raw=authors)

    def people(s: int, d: int) -> np.ndarray:
        return np.array([project_cartesian_from_polar(r, phi) for r, phi in np.asarray(ds.det_wp[s][d]).reshape(-1, 2)]).reshape(-1, 2)

    frames = frames_from_detections(authors_detections(result.pop("raw")) if authors else result["detections"], people)
    whole = score_detections(frames)
    threshold = peak_f1_threshold(frames)
    bands = range_bands(frames, args.edges, threshold=threshold)
    print(f"{args.cutout.name} on {args.dataset} {args.split}: person AP {result['wp']:.2%} by evaluate_auc's vote grid, "
          f"{whole['ap']:.2%} by score_detections over {len(frames)} frames decoded by the {args.decoder}; "
          f"errors at its peak-F1 threshold {threshold:.3f}", flush=True)
    for name, b in bands.items():
        print(f"  {name:>9} m: AP {b['ap']:.2%} over {b['people']} people; missed {b['fn_per_frame']:.3f}, beside a person "
              f"{b['fp_beside_a_person_per_frame']:.3f}, on no one {b['fp_on_no_one_per_frame']:.3f} a frame", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(cutout=str(args.cutout), dataset=args.dataset, split=args.split, decoder=args.decoder,
                                        ap_evaluate_auc=result["wp"],
                                        whole=whole, threshold=threshold, bands=bands), indent=1, default=float), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
