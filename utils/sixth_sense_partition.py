#!/usr/bin/env python3
"""Sixth-Sense repartitioned by scan geometry: writes `takheliped/datasets/sixth_sense_partitions.py` (owner, 2026-12-04).

Measured on the files, a scan is enclosed when its median return within 10 m -- over the camera's crop, the view train
and val read -- is under official train's 10th percentile, DROW's rule (`drow_geometry_partition.py`). Sixth-Sense is
7.8% enclosed overall, but its official test, the OptiTrack `lab` recording, is 0%, so no split keeping that test can be
geometry-balanced; the owner let test change and asked for the tightest feasible sizes.

**`geometry-balanced`**: a session -- a room on a day -- never crosses a split; every split's enclosed share is within
2 points of the overall share; DROW's integer program moves the fewest rows from official; and the size tolerance is
the first of `SIZE_STEPS` that admits a partition. Eleven recordings in eight sessions cannot hold DROW's +-5%.

    python sixth_sense_partition.py
"""
import sys
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from collections import defaultdict
from pathlib import Path
from pprint import pformat
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))

from drow_geometry_partition import SPLITS, Group, solve_partition  # noqa: E402
from takheliped.datasets.sixth_sense_dataset import SIXTH_SENSE_SPLITS, SixthSense_Dataset, session  # noqa: E402

SHARE_TOLERANCE = 0.02
ENCLOSED_PERCENTILE = 10
#: The size tolerances tried, tightest first.
SIZE_STEPS = tuple(round(0.05 * k, 2) for k in range(1, 61))
NO_RETURN_M = 9.99
OUT = _HERE.parent / "library" / "takheliped" / "datasets" / "sixth_sense_partitions.py"


def tightest(groups: Sequence[Group], allowed: Mapping[str, Sequence[str]], targets: Mapping[str, int], *, share: float,
             steps: Sequence[float] = SIZE_STEPS) -> Tuple[float, Dict[str, str]]:
    """The first size tolerance in `steps` at which `solve_partition` finds a partition, and that partition."""
    for tolerance in steps:
        try:
            return tolerance, solve_partition(groups, allowed, targets, size_tolerance=tolerance, enclosed_share=share,
                                              share_tolerance=SHARE_TOLERANCE)
        except ValueError:
            continue
    raise ValueError(f"no size tolerance up to {steps[-1]} admits a geometry-balanced partition")


def measure(datapath=None) -> tuple:
    """Every recording's rows, enclosed rows, tracker people and official split; the enclosed threshold."""
    medians, people, split_of = {}, {}, {}
    for split in SPLITS:
        kwargs = {} if datapath is None else dict(datapath=datapath)
        ds = SixthSense_Dataset(split=split, view="crop", verbose=False, labels="sensor", **kwargs)
        for path, scans, frames in zip(ds.filenames, ds.scans, ds.det_wp):
            scans = scans.astype(np.float64)
            scans[scans >= NO_RETURN_M] = np.nan
            medians[path.stem] = np.nanmedian(scans, axis=1)
            people[path.stem] = int(sum(len(p) for p in frames))
            split_of[path.stem] = split
    threshold = float(np.nanpercentile(np.concatenate([medians[n] for n in SIXTH_SENSE_SPLITS["train"]]), ENCLOSED_PERCENTILE))
    rows = {n: dict(rows=len(m), enclosed=int(np.sum(m < threshold)), people=people[n], split=split_of[n]) for n, m in medians.items()}
    return rows, threshold


def summary(rows: Mapping[str, dict], split_of: Mapping[str, str]) -> Dict[str, dict]:
    out = {s: dict(recordings=0, rows=0, enclosed=0, people=0, rooms={}) for s in SPLITS}
    for name, row in rows.items():
        cell = out[split_of[name]]
        cell["recordings"] += 1
        for key in ("rows", "enclosed", "people"):
            cell[key] += row[key]
        room = name.split("_20")[0]
        cell["rooms"][room] = cell["rooms"].get(room, 0) + row["rows"]
    return out


def main(argv=None) -> int:
    ap = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    ap.add_argument("--datapath", default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    rows, threshold = measure(args.datapath)
    by_session = defaultdict(list)
    for name in rows:
        by_session[session(name)].append(name)
    groups = []
    for name, members in sorted(by_session.items()):
        official = defaultdict(int)
        for m in members:
            official[rows[m]["split"]] += rows[m]["rows"]
        groups.append(Group(name, name.split("_20")[0], sum(rows[m]["rows"] for m in members),
                            sum(rows[m]["enclosed"] for m in members), dict(official)))
    targets = {s: sum(r["rows"] for r in rows.values() if r["split"] == s) for s in SPLITS}
    share = sum(g.enclosed for g in groups) / sum(g.annotated for g in groups)
    tolerance, assignment = tightest(groups, {g.name: SPLITS for g in groups}, targets, share=share)
    split_of = {name: assignment[session(name)] for name in rows}
    table = {s: tuple(sorted(n for n, t in split_of.items() if t == s)) for s in SPLITS}
    summaries = {"official": summary(rows, {n: r["split"] for n, r in rows.items()}), "geometry-balanced": summary(rows, split_of)}
    moved = sum(r["rows"] for n, r in rows.items() if split_of[n] != r["split"])
    print(f"enclosed: median return within 10 m under {threshold:.3f} m (official train's p{ENCLOSED_PERCENTILE}); "
          f"Sixth-Sense-wide share {share:.1%}; size tolerance {tolerance:.0%}; {moved} rows moved", flush=True)
    for mode, cells in summaries.items():
        print(f"\n{mode}", flush=True)
        for s in SPLITS:
            c = cells[s]
            print(f"  {s:<6} {c['recordings']:>2} recordings {c['rows']:>6} rows  {c['enclosed'] / c['rows']:.1%} enclosed  "
                  f"{c['people'] / c['rows']:.2f} people/row  rooms {c['rooms']}", flush=True)
    header = ('"""Sixth-Sense\'s geometry-balanced partition, as recordings per split, and what each split holds. **Generated by\n'
              '`utils/sixth_sense_partition.py` -- do not edit by hand**; that script\'s docstring says how it is built.\n"""\n\n')
    body = (f"ENCLOSED_M = {threshold!r}\nSIZE_TOLERANCE = {tolerance!r}\nMOVED_ROWS = {moved!r}\n\n"
            f"GEOMETRY_BALANCED = {pformat(table, width=120)}\n\nSUMMARY = {pformat(summaries, width=120)}\n")
    args.out.write_text(header + body, encoding="utf-8")
    print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
