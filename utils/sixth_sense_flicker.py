#!/usr/bin/env python3
"""Does the one-sided scan's gain follow the scan's flicker? (owner, 2026-11-29: "let's run the experiment b").

On Sixth-Sense's test full circle the one-sided scan gained 3.19 pp; on its val, the camera's crop, it lost 1.0. If the
gain sits where the scan flickers -- the hypothesis: the crop lies under the front laser, the flicker under the rear --
the rule can be keyed to a reading's own measured flicker, "in these circumstances use that", rather than to a dataset.
On the test recording's full circle, the adopted whole detector, three ways:

- the raw scan; the one-sided scan; and the **gated** scan -- the rule on the rays whose flicker (`ray_flicker`, the share
  of consecutive readings past 0.5 m, over the recording) exceeds `FLICKER_GATE`, fixed in advance at 6%;
- each read whole and sector by sector of bearing (`sector_bands`), beside each sector's mean flicker, and the rank
  correlation between a sector's flicker and its one-sided gain.

    python sixth_sense_flicker.py --stage2 <wrapped best> --memory <step3a best> --out ../results/sixth_sense_flicker.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from scipy.stats import spearmanr

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from takheliped.datasets.sixth_sense_dataset import FLICKER_GATE, RAY_ANGLES, SixthSense_Dataset, ray_flicker  # noqa: E402
from train_takheliped import (DATASETS, DEFAULT_MODE, detect_device, evaluate, evaluation_segments, load_split,  # noqa: E402
                              object_memory, reads_candidate_features, score_detections, sector_bands, without_features)

VIEWS = {"raw": "sixth-sense-circle", "one_sided": "sixth-sense-circle-one-sided", "gated": "sixth-sense-circle-one-sided-gated"}
SECTORS = 12


def sector_flicker(flicker: np.ndarray, angles: np.ndarray, n_sectors: int) -> np.ndarray:
    """The mean flicker of the rays whose bearing lies in each of `n_sectors` equal sectors from -180 deg."""
    edges = np.linspace(-np.pi, np.pi, n_sectors + 1)
    return np.array([np.asarray(flicker)[(angles >= lo) & (angles < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])])


def read(view: str, stage2: Path, checkpoint: dict, device) -> Dict[str, object]:
    spec = DATASETS[VIEWS[view]]
    split = load_split("test", 0, stage2, device, DEFAULT_MODE, spec)
    if not reads_candidate_features(checkpoint.get("args", {})):
        split = without_features(split)
    model = object_memory(checkpoint, split.data.features.shape[-1]).to(device)
    played: Dict[str, list] = {}
    evaluate(model, split, device, 1, 8, evaluation_segments(split, 0, 0, 0), frames_out=played, spec=spec)
    return dict(whole=float(score_detections(played["memory"])["ap"]), sectors=sector_bands(played["memory"], SECTORS))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage2", type=Path, required=True, help="the circle-wrapped stage 2")
    ap.add_argument("--memory", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    device, _ = detect_device()
    raw_scans = np.concatenate(SixthSense_Dataset(split="test", view="circle", verbose=False).scans)
    flicker = ray_flicker(raw_scans)
    angles = RAY_ANGLES.astype(np.float64)
    checkpoint = torch.load(args.memory, map_location=device, weights_only=False)
    views = {view: read(view, args.stage2, checkpoint, device) for view in VIEWS}
    per_sector = sector_flicker(flicker, angles, SECTORS)
    names = list(views["raw"]["sectors"])
    rows = []
    for k, name in enumerate(names):
        row = dict(sector=name, flicker=float(per_sector[k]), people=views["raw"]["sectors"][name]["people"],
                   **{f"ap_{view}": views[view]["sectors"][name]["ap"] for view in VIEWS})
        row["gain_one_sided"], row["gain_gated"] = row["ap_one_sided"] - row["ap_raw"], row["ap_gated"] - row["ap_raw"]
        rows.append(row)
    scored = [r for r in rows if r["people"] and not np.isnan(r["gain_one_sided"])]
    rho, p = spearmanr([r["flicker"] for r in scored], [r["gain_one_sided"] for r in scored]) if len(scored) > 2 else (float("nan"), float("nan"))
    result = dict(gate=FLICKER_GATE, rays_gated=int((flicker > FLICKER_GATE).sum()), ray_flicker=flicker.tolist(),
                  whole={view: views[view]["whole"] for view in VIEWS}, sectors=rows, spearman_flicker_gain=float(rho), spearman_p=float(p))
    print(f"whole detector: raw {100 * result['whole']['raw']:.2f}%, one-sided {100 * result['whole']['one_sided']:.2f}%, "
          f"gated {100 * result['whole']['gated']:.2f}%; {result['rays_gated']} of 360 rays past the {FLICKER_GATE:.0%} gate", flush=True)
    for r in rows:
        print(f"  {r['sector']:>10} deg: flicker {100 * r['flicker']:5.1f}%  people {r['people']:5d}  raw {100 * r['ap_raw']:6.2f}  "
              f"one-sided {100 * r['ap_one_sided']:6.2f}  gated {100 * r['ap_gated']:6.2f}", flush=True)
    print(f"  rank correlation, a sector's flicker against its one-sided gain: {rho:.2f} (p {p:.3f})", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
