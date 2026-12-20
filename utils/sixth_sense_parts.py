#!/usr/bin/env python3
"""TAKHeLiPeD's Sixth-Sense gap split by data property, against the third parties' cells as they stand.

Sixth-Sense is the one row TAKHeLiPeD does not lead: 74.50 +- 4.11% over its three seeds, against DR-SPAAM's 79.69%,
trained the way TAKHeLiPeD is (the full circle in, the loss in the camera's window), and LFE-Peaks' 78.33%, trained on
the camera's crop. The write-up has to say where that gap lives, and whether it is the training regime or the model.

Each detector's detections on the test recording's full circle -- against OptiTrack, the stalled front laser's rows
unscored, every annotated frame -- are taken from the scoring pass its cell came from: the memory's replay for each
TAKHeLiPeD seed, `evaluate.py`'s streaming pass for DR-SPAAM (the queue's own command line), and LFE's own test
script's file for LFE-Peaks. Each must reproduce its cell, and all must be the same frames with the same people,
before any part is scored. Then person AP at 0.5 m part by part, as `drow_locality_property.py` reads DROW:

- **the window**: inside the camera's field against outside it, detections and people cut alike at its edge;
- **range**: four bands, each holding a quarter of the test's people, cut alike;
- **people per frame**: how many people the frame's whole circle holds.

Writes `results/sixth_sense_parts.json`. DR-SPAAM's streaming pass runs on the CPU, as `evaluate.py` always runs it,
~16 min; each seed's replay ~3.5 min on the GPU, where its cell was read.

    python sixth_sense_parts.py
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

UTILS = Path(__file__).resolve().parent
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from drow_locality_property import CROWDING_BINS, ap_by_bin, ap_by_range, crowding_bins, person_ranges  # noqa: E402
from train_takheliped import SIXTH_SENSE, SIXTH_SENSE_CIRCLE, score_detections  # noqa: E402

Frame = Tuple[np.ndarray, np.ndarray, np.ndarray]
RESULTS = UTILS.parent / "results"
PARTITION = "official-stall-unscored"
#: Half the camera's crop either side of forward: the window the crop-trained detectors' labels came from.
HALF_WINDOW_DEG = SIXTH_SENSE.fov_deg / 2
OURS = "TAKHeLiPeD"
SEEDS = (0, 1, 2)
REFERENCES = ("DR-SPAAM", "LFE-Peaks")
#: Each detector's cell: its result file and the keys down to its person AP.
OURS_CELL = "sixth_sense_stall/sixth_sense_window_memory_score_circle_window_trained_s{seed}_stall_unscored.json"
CELLS = {**{f"{OURS} s{seed}": (OURS_CELL.format(seed=seed), ("test", "stride_1", "memory", "ap")) for seed in SEEDS},
         "DR-SPAAM": ("drspaam_sixth_sense_window_test_circle_streaming.json", ("detectors", "drspaam", "wp")),
         "LFE-Peaks": ("lfe_sixth-sense_seg_test.json", ("ap",))}
#: How far a detector's AP over the frames read here may sit from its cell: rounding, not a different pass.
TOLERANCE = 5e-4


def _bearing_deg(xy) -> np.ndarray:
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return np.degrees(np.abs(np.arctan2(xy[:, 0], xy[:, 1])))


def window_frames(frames: Sequence[Frame], inside: bool, half_deg: float = HALF_WINDOW_DEG) -> List[Frame]:
    """`frames` with only the detections and the people inside the camera's window, or only those outside it, both cut
    alike as range bands are."""
    out = []
    for scores, xy, gt in frames:
        xy, gt = np.asarray(xy, np.float64).reshape(-1, 2), np.asarray(gt, np.float64).reshape(-1, 2)
        keep, people = _bearing_deg(xy) <= half_deg, _bearing_deg(gt) <= half_deg
        if not inside:
            keep, people = ~keep, ~people
        out.append((np.asarray(scores)[keep], xy[keep], gt[people]))
    return out


def quartile_edges(people_xy: Sequence[np.ndarray]) -> Tuple[float, ...]:
    """Range edges putting a quarter of the people in each band, from the labels alone."""
    return (0.0, *np.quantile(person_ranges(people_xy), (0.25, 0.5, 0.75)).tolist(), np.inf)


def read_parts(frames: Sequence[Frame], edges: Sequence[float]) -> Dict[str, Dict[str, dict]]:
    """Person AP part by part: the window, the range bands between `edges`, and people per frame."""
    return {"window": {side: score_detections(window_frames(frames, inside=side == "inside")) for side in ("inside", "outside")},
            "range": ap_by_range(list(frames), edges),
            "people per frame": ap_by_bin(list(frames), crowding_bins([g for _, _, g in frames]), CROWDING_BINS)}


def reproduces(name: str, ap: float, cell_ap: float, tolerance: float = TOLERANCE) -> None:
    """Stop unless `name`'s AP over the frames read here is its cell's."""
    if abs(ap - cell_ap) > tolerance:
        raise SystemExit(f"{name}: AP {ap:.4%} over the frames read here against its cell's {cell_ap:.4%} -- "
                         "not the pass its cell was read from, so no part of it is scored")


def _people_match(a: np.ndarray, b: np.ndarray, atol: float = 1e-3) -> bool:
    a, b = np.asarray(a, np.float64).reshape(-1, 2), np.asarray(b, np.float64).reshape(-1, 2)
    if len(a) != len(b):
        return False
    a, b = a[np.lexsort(a.T[::-1])], b[np.lexsort(b.T[::-1])]
    return bool(np.allclose(a, b, atol=atol))


def same_frames(played: Dict[str, Sequence[Frame]]) -> None:
    """Stop unless every detector was scored on the first one's frames, frame by frame the same people."""
    (first, frames), *others = played.items()
    for name, other in others:
        if len(other) != len(frames) or not all(_people_match(a[2], b[2]) for a, b in zip(frames, other)):
            raise SystemExit(f"{name}: not the frames {first} was scored on, so the parts would not compare")


def gaps(table: Dict[str, Dict[str, Dict[str, dict]]], reference: str) -> Dict[str, Dict[str, float]]:
    """Per property and part, TAKHeLiPeD's mean AP over its seeds less `reference`'s."""
    seeds = [parts for name, parts in table.items() if name.startswith(OURS)]
    return {prop: {part: float(np.mean([s[prop][part]["ap"] for s in seeds]) - cells["ap"]) for part, cells in by_part.items()}
            for prop, by_part in table[reference].items()}


def cell_ap(name: str) -> float:
    path, keys = CELLS[name]
    value = json.loads((RESULTS / path).read_text(encoding="utf-8"))
    for key in keys:
        value = value[key]
    return float(value)


def ours(seed: int, device=None) -> List[Frame]:
    """One seed's memory replayed over the test as `train_takheliped.py score` replays it, every annotated frame, on the
    device `score` picks: the replay is not device-stable, and seed 2 reads 75.69% on the CPU against the 75.37% its
    cell was read at on the GPU (seeds 0 and 1 within 0.05 pp)."""
    import torch
    import train_takheliped as tk
    from queue_sixth_sense_window_memory import window_memory
    device = device or tk.detect_device()[0]
    window = window_memory(seed)
    checkpoint = torch.load(window.memory, map_location=device, weights_only=False)
    stored = checkpoint.get("args", {})
    split = tk.load_split("test", 0, window.stage2, device, PARTITION, SIXTH_SENSE_CIRCLE, tk.is_inclusive(stored))
    if not tk.reads_candidate_features(stored):
        split = tk.without_features(split)
    if tk.is_inclusive(stored):
        split = tk.with_class_features(split, int(stored["memory_classes"]))
    model = tk.object_memory(checkpoint, split.data.features.shape[-1]).to(device)
    played = {}
    tk.evaluate(model, split, device, 1, 32, tk.evaluation_segments(split, 0, 0, 0), frames_out=played, spec=SIXTH_SENSE_CIRCLE)
    return played["memory"]


def drspaam() -> Tuple[List[Frame], float]:
    """DR-SPAAM's streaming pass from the queue's own command line, its detections rejoined to their frames, and the
    person AP `evaluate.py` scored them at."""
    from cutout_range_split import frames_from_detections
    from evaluate import _load_dataset, build_parser, eval_nn_model
    from queue_sixth_sense_window import JOBS
    from takheliped.utils.drow_utils import project_cartesian_from_polar
    job = next(j for j in JOBS if j.outputs[0].name == CELLS["DR-SPAAM"][0])
    cli = list(job.cli[1:])
    del cli[cli.index("--out"):cli.index("--out") + 2]
    args = build_parser().parse_args(cli)
    ds, cfg = _load_dataset(args)
    result = eval_nn_model("drspaam", args.drspaam, ds, cfg, eval_r=args.eval_r, batch_size=args.eval_batch_size,
                           dtime=args.eval_dtime, history_mode=args.eval_history_mode, diff_channels=args.eval_diff_channels,
                           global_normalize=args.eval_global_normalize, local_normalize_window=args.eval_local_normalize_window,
                           return_detections=True, stream=args.stream)

    def people(s: int, d: int) -> np.ndarray:
        return np.array([project_cartesian_from_polar(r, phi) for r, phi in np.asarray(ds.det_wp[s][d]).reshape(-1, 2)]).reshape(-1, 2)

    return frames_from_detections(result["detections"], people), float(result["wp"])


def lfe_peaks() -> List[Frame]:
    """LFE-Peaks, trained on the crop, as its test script wrote it and `lfe_on_drow.py score` read it."""
    from lfe_on_drow import LAYOUTS, npz_frames
    from lfe_upstream import UPSTREAM
    from train_takheliped import load_frames
    layout = LAYOUTS["sixth-sense"].of("test")
    return npz_frames(UPSTREAM / "sixth-sense" / "LFE_seg_sixth-sense_test.npz",
                      load_frames("test", layout.partition, layout.spec).people_xy, layout)


def _print(table: Dict[str, Dict[str, Dict[str, dict]]], gap: Dict[str, Dict[str, Dict[str, float]]]) -> None:
    first = next(iter(table.values()))
    for prop, by_part in first.items():
        print(f"\nSixth-Sense test, the full circle, by {prop}: person AP at 0.5 m", flush=True)
        print(f"  {'':<24}" + "".join(f"{part[:16]:>18}" for part in by_part), flush=True)
        for name, parts in table.items():
            print(f"  {name:<24}" + "".join(f"{parts[prop][part]['ap']:>18.2%}" for part in by_part), flush=True)
        for reference in REFERENCES:
            row = gap[reference][prop]
            print(f"  {'seeds mean - ' + reference:<24}" + "".join(f"{100 * row[part]:>16.2f}pp" for part in by_part), flush=True)
        print(f"  {'people':<24}" + "".join(f"{by_part[part]['people']:>18}" for part in by_part), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RESULTS / "sixth_sense_parts.json")
    args = ap.parse_args(argv)
    played, whole = {}, {}
    played["LFE-Peaks"] = lfe_peaks()
    for seed in SEEDS:
        played[f"{OURS} s{seed}"] = ours(seed)
    for name, frames in played.items():
        whole[name] = score_detections(frames)["ap"]
        reproduces(name, whole[name], cell_ap(name))
        print(f"{name}: {whole[name]:.2%} over {len(frames)} frames, its cell {cell_ap(name):.2%}", flush=True)
    frames, wp = drspaam()
    reproduces("DR-SPAAM", wp, cell_ap("DR-SPAAM"))
    played["DR-SPAAM"], whole["DR-SPAAM"] = frames, score_detections(frames)["ap"]
    print(f"DR-SPAAM: {wp:.2%} by evaluate.py, {whole['DR-SPAAM']:.2%} by score_detections over {len(frames)} frames, "
          f"its cell {cell_ap('DR-SPAAM'):.2%}", flush=True)
    same_frames(played)
    edges = quartile_edges([g for _, _, g in played["LFE-Peaks"]])
    print(f"range bands holding a quarter of the people each: {', '.join(f'{e:.2f}' for e in edges)} m", flush=True)
    table = {name: read_parts(frames, edges) for name, frames in played.items()}
    gap = {reference: gaps(table, reference) for reference in REFERENCES}
    _print(table, gap)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(partition=PARTITION, half_window_deg=HALF_WINDOW_DEG, range_edges_m=list(edges)[:-1],
                                        whole=whole, parts=table, gaps=gap), indent=1, default=float), encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
