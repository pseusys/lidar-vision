#!/usr/bin/env python3
"""The geometry augmentation's checks on the real DROW files, before any training (`step2 --enclose`).

A synthetic test cannot catch a convention mismatch between the labels and the beams, so this reads official DROW:

1. **The conventions agree**: the share of labelled people, wheelchairs and walkers with a beam endpoint within
   `ENCLOSE_PROTECT_M`, read in the one convention `enclose` uses for both. Near 1 if they agree, near 0 if not.
2. **No labelled object's beam changes**: every annotated training scan enclosed (probability 1), and the beams within
   `ENCLOSE_PROTECT_M` of a label counted where their range moved. Must be 0.
3. **The asymmetry moves**: official test's share of scans under the training split's 10th percentile of median return
   (72.3% unaugmented), with the training split enclosed at probability 0.5 and at 1.
4. **A picture**: four enclosed training scans beside four enclosed test scans, `results/enclose_check.png`.

    python enclose_check.py
    python enclose_check.py --shape corridor

It loads DROW, about 5 GB of commit: run it only with no training job alive (`memory/gotchas.md`).
"""

import json
import sys
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from pathlib import Path

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from dataset_properties import geometry_shift  # noqa: E402
from drow_locality_property import scan_statistics  # noqa: E402
from train_takheliped import DROW, ENCLOSE_PROTECT_M, ENCLOSE_SHAPES, enclose, load_frames  # noqa: E402

OUT = _HERE.parent / "results"


def objects_of(split, a):
    return np.concatenate([np.asarray(split.people_polar[a], np.float64).reshape(-1, 2),
                           *(np.asarray(o, np.float64).reshape(-1, 2) for o in split.other_by_class[a])])


def near_mask(scan, objects, angles):
    if not len(objects):
        return np.zeros(len(scan), bool), np.zeros(0, bool)
    bx, by = scan * np.cos(angles), scan * np.sin(angles)
    ox, oy = objects[:, 0] * np.cos(objects[:, 1]), objects[:, 0] * np.sin(objects[:, 1])
    close = np.hypot(bx[:, None] - ox, by[:, None] - oy) <= ENCLOSE_PROTECT_M
    return close.any(axis=1), close.any(axis=0)


def enclosed(split, angles, probability, seed, shape):
    rng = np.random.default_rng(seed)
    out = []
    for a, frame in enumerate(split.annotated):
        scan = split.scans[frame].astype(np.float64)
        out.append(enclose(scan, split.people_polar[a], split.other_by_class[a], angles, rng, shape)
                   if rng.random() < probability else scan)
    return np.stack(out)


def main() -> int:
    ap = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    ap.add_argument("--shape", choices=ENCLOSE_SHAPES, default="room")
    shape = ap.parse_args().shape
    suffix = "" if shape == "room" else f"_{shape}"
    angles = DROW.angles()
    train, test = load_frames("train", "official", DROW), load_frames("test", "official", DROW)
    seen, total, changed, protected = 0, 0, 0, 0
    walled = enclosed(train, angles, 1.0, 0, shape)
    for a, frame in enumerate(train.annotated):
        objects = objects_of(train, a)
        on, hit = near_mask(train.scans[frame].astype(np.float64), objects, angles)
        seen, total = seen + int(hit.sum()), total + len(objects)
        protected += int(on.sum())
        changed += int((walled[a][on] != train.scans[frame].astype(np.float64)[on]).sum())
    people = [train.people_xy[a] for a in range(len(train.annotated))]
    test_people = [test.people_xy[a] for a in range(len(test.annotated))]
    test_median = scan_statistics(test.scans[test.annotated], test_people, DROW.spacing_deg)["median_range_m"]
    shift = {}
    for p in (0.0, 0.5, 1.0):
        scans = train.scans[train.annotated] if p == 0.0 else (walled if p == 1.0 else enclosed(train, angles, p, 1, shape))
        shift[str(p)] = geometry_shift(scan_statistics(scans, people, DROW.spacing_deg)["median_range_m"], test_median)
    result = dict(objects=total, objects_with_a_beam_within_protect=seen / total, protected_beams=protected,
                  protected_beams_changed=changed,
                  test_under_train_p10={p: s["test_under_train_p10"] for p, s in shift.items()},
                  train_p10_m={p: s["train_p10_m"] for p, s in shift.items()})
    print(json.dumps(result, indent=1))
    OUT.mkdir(exist_ok=True)
    (OUT / f"enclose_check{suffix}.json").write_text(json.dumps(result, indent=1))
    picture(train, test, angles, walled, test_median, OUT / f"enclose_check{suffix}.png")
    return 0


def picture(train, test, angles, walled, test_median, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    rng = np.random.default_rng(2)
    for ax, a in zip(axes[0], rng.choice(len(train.annotated), 4, replace=False)):
        raw = train.scans[train.annotated[a]]
        ax.scatter(raw * np.cos(angles), raw * np.sin(angles), s=1, c="0.75", label="recorded")
        ax.scatter(walled[a] * np.cos(angles), walled[a] * np.sin(angles), s=1, c="tab:blue", label="enclosed")
        obj = objects_of(train, a)
        ax.scatter(obj[:, 0] * np.cos(obj[:, 1]), obj[:, 0] * np.sin(obj[:, 1]), s=40, marker="x", c="tab:red", label="labels")
        ax.set_title(f"train scan {a}, enclosed")
    for ax, a in zip(axes[1], np.flatnonzero(test_median < np.nanpercentile(test_median, 30))[::200][:4]):
        raw = test.scans[test.annotated[a]]
        ax.scatter(raw * np.cos(angles), raw * np.sin(angles), s=1, c="tab:green")
        obj = objects_of(test, a)
        ax.scatter(obj[:, 0] * np.cos(obj[:, 1]), obj[:, 0] * np.sin(obj[:, 1]), s=40, marker="x", c="tab:red")
        ax.set_title(f"test scan {a}, recorded enclosed")
    for ax in axes.ravel():
        ax.set_xlim(-12, 12)
        ax.set_ylim(-12, 12)
        ax.set_aspect("equal")
    axes[0][0].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=90)


if __name__ == "__main__":
    raise SystemExit(main())
