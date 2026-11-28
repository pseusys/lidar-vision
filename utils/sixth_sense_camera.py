#!/usr/bin/env python3
"""The head camera's people on Sixth-Sense's test recording, against OptiTrack's: the labels online adaptation would learn from.

Online adaptation was rejected because the robot's own labels were all negatives; its reopen condition is a second
sensor that sees people, and Sixth-Sense's test recording carries one, an RGB-D body tracker on the head camera whose
people exist inside the camera's 65 deg (`TODO.md`, 2026-11-28). Before adapting on them: how far do they agree with
OptiTrack, which scores everything? Inside each row's camera window, one to one within the match radius --

- **recall**: the share of OptiTrack's people inside the window the tracker also has (its misses would be taught as
  background);
- **precision**: the share of the tracker's people OptiTrack has (its false people would be taught as people);

whole and band by band of range. `camera_frames` is the same labels as the adaptation reads them.

    python sixth_sense_camera.py --out ../results/sixth_sense_camera_agreement.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE.parent / "library"))
sys.path.insert(0, str(_HERE))

from takheliped.datasets.sixth_sense_dataset import RAY_ANGLES, SixthSense_Dataset  # noqa: E402
from takheliped.utils.drow_utils import project_cartesian_from_polar  # noqa: E402

MATCH_RADIUS_M = 0.5
EDGES_M = (1.0, 3.0)


def _bearing(xy: np.ndarray) -> np.ndarray:
    """Detection-frame xy (x = -r sin phi, y = r cos phi) to its bearing."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return np.arctan2(-xy[:, 0], xy[:, 1])


def in_window(xy: np.ndarray, window: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Whether each point `[P, 2]` lies in `window` `[N]`: the ray nearest its bearing is in it."""
    bearing = _bearing(xy)
    if not len(bearing):
        return np.zeros(0, bool)
    ray = np.argmin(np.abs(np.angle(np.exp(1j * (np.asarray(angles, np.float64)[None] - bearing[:, None])))), axis=1)
    return np.asarray(window, bool)[ray]


def window_people(xy: np.ndarray, window: np.ndarray, angles: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return xy[in_window(xy, window, angles)]


def _matches(a: np.ndarray, b: np.ndarray, radius: float) -> int:
    if not len(a) or not len(b):
        return 0
    d = np.linalg.norm(a[:, None] - b[None], axis=-1)
    rows, cols = linear_sum_assignment(np.where(d <= radius, d, 1e6))
    return int((d[rows, cols] <= radius).sum())


def agreement(tracker: Sequence[np.ndarray], optitrack: Sequence[np.ndarray], windows: Sequence[np.ndarray], angles: np.ndarray,
              radius: float = MATCH_RADIUS_M, edges: Sequence[float] = EDGES_M) -> Dict[str, object]:
    """The tracker's people against OptiTrack's inside each frame's window, whole and per band of range."""
    def read(lo: float, hi: float) -> Dict[str, float]:
        matched = n_track = n_opti = 0
        for t, o, w in zip(tracker, optitrack, windows, strict=True):
            t = np.asarray(t, np.float64).reshape(-1, 2)
            o = window_people(o, w, angles)
            t, o = t[(np.linalg.norm(t, axis=1) >= lo) & (np.linalg.norm(t, axis=1) < hi)], o[(np.linalg.norm(o, axis=1) >= lo) & (np.linalg.norm(o, axis=1) < hi)]
            matched += _matches(t, o, radius)
            n_track += len(t)
            n_opti += len(o)
        return dict(tracker=n_track, optitrack_in_window=n_opti, matched=matched,
                    recall=matched / n_opti if n_opti else float("nan"), precision=matched / n_track if n_track else float("nan"))
    out = read(0.0, np.inf)
    bounds = [0.0, *map(float, edges), np.inf]
    out["by_range"] = {f"{lo:g}-{hi:g}": read(lo, hi) for lo, hi in zip(bounds[:-1], bounds[1:])}
    return out


def _xy(polar: np.ndarray) -> np.ndarray:
    return np.array([project_cartesian_from_polar(r, phi) for r, phi in np.asarray(polar).reshape(-1, 2)], np.float64).reshape(-1, 2)


def camera_frames(source: str, datapath=None) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Every row of the test recording's full circle as `(window [360], people xy [P, 2])`: the tracker's people for
    `sensor`, OptiTrack's inside the window for `optitrack` -- the two label sources the adaptation's window arms read."""
    kwargs = {} if datapath is None else dict(datapath=datapath)
    ds = SixthSense_Dataset(split="test", view="circle", labels=source, verbose=False, **kwargs)
    out = []
    for masks, people in zip(ds.camera_masks, ds.det_wp, strict=True):
        for window, polar in zip(masks, people, strict=True):
            xy = _xy(polar)
            out.append((window, xy if source == "sensor" else window_people(xy, window, RAY_ANGLES)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    tracker, optitrack = camera_frames("sensor"), SixthSense_Dataset(split="test", view="circle", labels="optitrack", verbose=False)
    opti_xy = [_xy(p) for people in optitrack.det_wp for p in people]
    result = agreement([p for _, p in tracker], opti_xy, [w for w, _ in tracker], RAY_ANGLES)
    result["rows"] = len(tracker)
    result["optitrack_whole_circle"] = int(sum(len(p) for p in opti_xy))
    print(f"tracker against OptiTrack inside the camera window: recall {result['recall']:.1%}, precision {result['precision']:.1%} "
          f"({result['matched']} of {result['optitrack_in_window']} OptiTrack people, {result['tracker']} tracker people, {len(tracker)} rows)", flush=True)
    for band, r in result["by_range"].items():
        print(f"  {band:>6} m: recall {r['recall']:.1%}  precision {r['precision']:.1%}  ({r['optitrack_in_window']} / {r['tracker']})", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
