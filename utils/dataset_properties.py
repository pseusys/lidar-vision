#!/usr/bin/env python3
"""Model-free properties of every dataset partition on file, train against test, for choosing a stage 2 before
training one.

The per-beam norm wins on DROW and loses on FROG (`docs/STAGE2_NORMALISATION.md`), so the condition that says which to
use has to be something a user can compute from scans and labels alone. This measures the candidates on DROW
`official` and `geometry-balanced` and on FROG `official` and `balanced`:

- **scan geometry**: each annotated scan's median return within 10 m, test's quartiles against train's, and the share
  of test scans under train's 10th and 25th percentiles;
- **people**: per annotated frame, the share of frames with nobody, the people's range and the share past 5 m;
- **look-alikes**: the share of annotated frames holding an annotated object of another class;
- **resolution**: the beams a 0.5 m-wide person spans at the median person's range and the sensor's spacing;
- **annotation density**: the share of scans that carry labels.

No network is loaded, so it runs on the CPU in minutes.

    python dataset_properties.py --out ../results/dataset_properties.json
"""
import json
import sys
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from math import atan, radians
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from drow_locality_property import others_xy, person_ranges, scan_statistics  # noqa: E402
from train_takheliped import DROW, FROG, load_frames  # noqa: E402

PARTITIONS = ((DROW, "official"), (DROW, "geometry-balanced"), (FROG, "official"), (FROG, "balanced"))
#: DROW is read at every annotated scan; FROG annotates every scan, so its train split is read at every 25th and its
#: test at every 5th, as the geometry reading did.
STRIDES = {"drow": {"train": 1, "test": 1}, "frog": {"train": 25, "test": 5}}
PERSON_WIDTH_M = 0.5
FAR_M = 5.0
NAN3 = [float("nan")] * 3


def geometry_shift(train_medians: np.ndarray, test_medians: np.ndarray) -> Dict[str, object]:
    """Test's per-scan median return range against train's: both quartiles, and the share of test scans under train's
    10th and 25th percentiles. A scan with no return in range has no median and is left out."""
    train = np.asarray(train_medians, np.float64)
    test = np.asarray(test_medians, np.float64)
    train, test = train[np.isfinite(train)], test[np.isfinite(test)]
    p10, p25 = np.percentile(train, [10, 25])
    return dict(train_scans=len(train), test_scans=len(test),
                train_quartiles_m=np.percentile(train, [25, 50, 75]).tolist(),
                test_quartiles_m=np.percentile(test, [25, 50, 75]).tolist(),
                train_p10_m=float(p10), train_p25_m=float(p25),
                test_under_train_p10=float(np.mean(test < p10)), test_under_train_p25=float(np.mean(test < p25)))


def people_summary(people_xy: Sequence[np.ndarray], others: Sequence[np.ndarray]) -> Dict[str, object]:
    """Per annotated frame: how many people, how often nobody, how often a look-alike; and over every person, how far."""
    counts = np.array([len(p) for p in people_xy])
    ranges = person_ranges(people_xy)
    return dict(frames=len(counts), people=int(counts.sum()), people_per_frame=float(counts.mean()),
                person_free_share=float(np.mean(counts == 0)),
                look_alike_share=float(np.mean([len(o) > 0 for o in others])),
                range_quartiles_m=np.percentile(ranges, [25, 50, 75]).tolist() if len(ranges) else NAN3,
                past_5m_share=float(np.mean(ranges > FAR_M)) if len(ranges) else float("nan"))


def beams_across(range_m: float, spacing_deg: float, width_m: float = PERSON_WIDTH_M) -> float:
    """How many beams a person `width_m` wide spans at `range_m`."""
    return 2 * atan(width_m / 2 / range_m) / radians(spacing_deg)


def split_properties(spec, mode: str, split_name: str) -> Dict[str, object]:
    split = load_frames(split_name, mode, spec)
    rows = np.arange(0, len(split.annotated), STRIDES[spec.name][split_name])
    people = [split.people_xy[a] for a in rows]
    others = others_xy(split)
    stats = scan_statistics(split.scans[split.annotated[rows]], people, spec.spacing_deg)
    out = people_summary(people, [others[a] for a in rows])
    out.update(annotated_share=len(split.annotated) / len(split.scans), median_range_m=stats["median_range_m"])
    return out


def main() -> int:
    ap = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=_HERE.parent / "results" / "dataset_properties.json")
    args = ap.parse_args()
    results = {}
    for spec, mode in PARTITIONS:
        name = f"{spec.name} {mode}"
        train, test = split_properties(spec, mode, "train"), split_properties(spec, mode, "test")
        shift = geometry_shift(train.pop("median_range_m"), test.pop("median_range_m"))
        results[name] = dict(train=train, test=test, geometry=shift, spacing_deg=spec.spacing_deg,
                             beams_across_median_person=beams_across(test["range_quartiles_m"][1], spec.spacing_deg))
        print(f"\n{name}: spacing {spec.spacing_deg} deg, a 0.5 m person at test's median range spans "
              f"{results[name]['beams_across_median_person']:.1f} beams", flush=True)
        print("  median return, p25 / p50 / p75: train " + " / ".join(f"{x:.2f}" for x in shift["train_quartiles_m"])
              + " m, test " + " / ".join(f"{x:.2f}" for x in shift["test_quartiles_m"])
              + f" m; test under train's p10 {shift['test_under_train_p10']:.1%}, under its p25 {shift['test_under_train_p25']:.1%}",
              flush=True)
        for split_name, s in (("train", train), ("test", test)):
            print(f"  {split_name:<5} {s['frames']} frames, {s['people_per_frame']:.2f} people per frame, "
                  f"{s['person_free_share']:.1%} with nobody, {s['look_alike_share']:.1%} with a look-alike, people at "
                  + " / ".join(f"{x:.2f}" for x in s["range_quartiles_m"])
                  + f" m, {s['past_5m_share']:.1%} past 5 m, {s['annotated_share']:.1%} of scans annotated", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
