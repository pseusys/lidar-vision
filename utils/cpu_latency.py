#!/usr/bin/env python3
"""Every detector's latency, on one host under one protocol: on each dataset's own scans, on the CPU and on the GPU.

`AGENTS.md` rule 2b makes speed half of every accuracy answer, and `memory/performance-log.md`'s speed table could not honour
it: its CPU rows were taken around 2026-09-10 by a different script than the one that timed TAKHeLiPeD, at an unstated thread
count and with no percentile. It satisfied its own stated rule -- one machine -- while breaking the one it needed, **one
protocol**. And a speed on FROG's 720 beams is not a speed on DROW's 450 or JRDB's 1,091, so every comparison cell is timed
on its own dataset's scans (`docs/COMPARISON.md`).

**The protocol.** The test split's longest recording, its scans in order, one at a time, batch 1, a stated thread count -- for
torch and for onnxruntime alike -- after an untimed warm-up. What is timed is **scan in, detections out**, split into the
three phases a deployment pays for separately:

    preprocess   building the detector's input on the CPU: the per-beam cutouts, or the aligned raw scan
    network      the forward pass -- on the GPU, moving the input there and the outputs back
    decode       turning per-beam scores and votes into detections: DROW's vote grid, as `evaluate.py` uses, or on
                 JRDB's DROW3 and DR-SPAAM their authors' suppression, which those two cells are read by

A detector whose released form does all three inside one call -- the two LFE ONNX graphs --
is timed as one phase and its row says so. Each row carries the median, the 99th percentile and the share of the laser's
real frame period: FROG's **25 ms** (the stamped median said 26.2 Hz and made every budget 1.53x too generous), DROW's
78.7 ms, JRDB's 66.7 ms, Sixth-Sense's 100 ms.

**The total is a per-frame sum, percentiled afterwards**, not the phases' percentiles added: the frame that is slow to
preprocess is rarely the frame that is slow to decode, so adding each phase's own tail describes a frame that never happened.
On this host that mistake read TAKHeLiPeD's tail as 27.90 ms against a measured 25.32 -- 112% of the budget against 101%.

**Each cell's own network.** DR-SPAAM on FROG and DROW is its released ten-scan network, windowed (`drspaam`, a `T`-scan
window encoded per frame) and as its authors published it (`drspaam_stream`, one scan a frame and the attention template
carried); on JRDB it is the one retrained here on its authors' JRDB recipe. FROG's DROW3 is DROW3 at one scan retrained
here by the FROG authors' protocol, JRDB's on DR-SPAAM's JRDB recipe; LFE's DROW and JRDB cells are their own models trained there, exported by
`lfe_to_onnx.py`. Sixth-Sense's cells are the networks trained here on its camera crop -- DROW3, DR-SPAAM and LFE --
timed as they are scored, round the test recording's full circle at its 100 ms period.
**On the GPU**, torch's detectors run on ROCm in `.venv`, and LFE's graphs on onnxruntime's DirectML provider in
`.venv-ort-dml`, which `.venv` cannot share (`memory/commands.md`).

TAKHeLiPeD is not re-timed here: `tracking_baselines.py latency` already measures its three stages under this protocol,
and its FROG CPU result is merged into the FROG CPU table rather than reimplemented.

Usage (from utils/)
-----
    python cpu_latency.py                                    # FROG on the CPU: every detector with a cell there
    python cpu_latency.py --dataset drow --device gpu        # DROW's cells on the GPU
    python cpu_latency.py --dataset jrdb --frames 20         # a smoke run
    ../.venv-ort-dml/Scripts/python.exe cpu_latency.py --dataset drow --device gpu --detectors lfe_peaks lfe_ppn
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from statistics import mean, median
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

_HERE = Path(__file__).parent
REPO = _HERE.parent
sys.path.insert(0, str(REPO / "library"))
sys.path.insert(0, str(_HERE))

from lfe_to_onnx import GRAPHS as LFE_GRAPHS  # noqa: E402 -- paths alone, no TensorFlow

#: Each laser's measured rate, as `train_takheliped`'s specs hold it: FROG's 40.01 Hz, not the 26.2 Hz of its bunched stamps.
RATE_HZ = {"frog": 40.01, "drow": 12.70, "jrdb": 14.99, "sixth-sense": 10.0}
PERIOD_MS = {name: 1000.0 / hz for name, hz in RATE_HZ.items()}
#: Consecutive test scans timed per detector: JRDB's longest test recording holds 901, Sixth-Sense's one 8,335.
FRAMES = {"frog": 2000, "drow": 2000, "jrdb": 900, "sixth-sense": 2000}
#: Untimed frames first: five on the CPU, as the published table ran; on the GPU enough for ROCm to compile its kernels.
WARMUP = dict(cpu=5, gpu=20)
HEATMAP_HEIGHT, HEATMAP_DISTANCE = 0.3, 5      # `evaluate_auc`'s own peak rule for a heatmap head
V2D = dict(blur_sigma=2.0, blur_win=11, bin_size=0.1, vote_collect_radius=0.5, min_thresh=1e-3)   # its vote-grid settings
ONNX = ("lfe_peaks", "lfe_ppn")         # run by onnxruntime, not torch: released forms that preprocess, run and decode in one call
TENSOR_IN = ("li2former",)      # the one detector whose `forward_one` takes a tensor; the rest take numpy and refuse one
ORDER = ("lfe_peaks", "lfe_ppn", "spacetime_cnn", "drow", "drspaam_stream", "drspaam", "li2former")
#: What each dataset's table times: the detectors with a cell on it in `docs/COMPARISON.md`.
_TRAINED_HERE = ("lfe_peaks", "lfe_ppn", "drow", "drspaam_stream", "drspaam")
TABLES = {"frog": ORDER, "drow": _TRAINED_HERE, "jrdb": _TRAINED_HERE, "sixth-sense": _TRAINED_HERE}
PROVIDERS = dict(cpu="CPUExecutionProvider", gpu="DmlExecutionProvider")
TAKHELIPED_LATENCY = REPO / "checkpoints_three_horizon" / "a61" / "latency_cpu_t4.json"
#: JRDB's DROW3 cell: DROW3 at one scan, retrained here on DR-SPAAM's JRDB recipe.
JRDB_DROW3 = REPO / "checkpoints_jrdb" / "drow_t1_drspaam_jrdb.pth"
#: The torch cells whose networks were trained here, by (dataset, detector): Sixth-Sense's on its full circle with the
#: loss in the camera's window, as `queue_sixth_sense_window.py` writes them and its cells read them (2026-12-20).
#: DR-SPAAM's both forms read the one network. FROG's DROW3 and JRDB's DR-SPAAM replaced the released networks in their
#: cells on 2026-12-22, once the runs retraining them were scored.
TRAINED = {("frog", "drow"): REPO / "checkpoints" / "drow_t1_drspaam_frog.pth",
           ("jrdb", "drow"): JRDB_DROW3,
           ("jrdb", "drspaam"): REPO / "checkpoints_jrdb" / "drspaam_jrdb_recipe.pth",
           ("sixth-sense", "drow"): REPO / "checkpoints_sixth_sense" / "drow3_sixth_sense_window.pth",
           ("sixth-sense", "drspaam"): REPO / "checkpoints_sixth_sense" / "drspaam_sixth_sense_window.pth"}
#: The cells read by their authors' suppression rather than the vote grid, by (dataset, network): JRDB's DROW3 and DR-SPAAM,
#: whose accuracy is the authors' decoder under this project's metric (2026-12-23). A speed is scan in, detections out, so
#: the decoder timed is the one the accuracy beside it was read with.
AUTHORS_DECODER = {("jrdb", "drow"), ("jrdb", "drspaam")}
#: The dataset `evaluate.py` reads a table's scans as, where its name differs: Sixth-Sense's cells are its full circle.
EVALUATED = {"sixth-sense": "sixth-sense-circle"}
DATASET_NAMES = {"frog": "FROG", "drow": "DROW", "jrdb": "JRDB", "sixth-sense": "Sixth-Sense"}

Step = Callable[[int], Dict[str, float]]


def summarise(durations: Sequence[float], period_ms: float) -> Dict[str, Optional[float]]:
    """One row from a list of per-frame milliseconds: the middle, the tail, and what each costs of a frame period."""
    if not len(durations):
        return dict(frames=0, median=None, p99=None, mean=None, budget_median=None, budget_p99=None)
    ordered = sorted(durations)
    p99 = ordered[min(len(ordered) - 1, int(round(0.99 * (len(ordered) - 1))))]
    middle = median(ordered)
    return dict(frames=len(ordered), median=middle, p99=p99, mean=mean(ordered),
                budget_median=middle / period_ms, budget_p99=p99 / period_ms)


def per_frame_total(timings: Dict[str, Sequence[float]], period_ms: float) -> Dict[str, Optional[float]]:
    """What a frame costs end to end: the phases added **per frame**, then summarised.

    Not the phases' percentiles added. A deployment pays all the phases on one frame, and the frame that is slow to
    preprocess is rarely the frame that is slow to decode, so adding each phase's own tail describes a frame that never
    happened and overstates the budget. The medians come out nearly the same either way; the tails do not.
    """
    columns = [list(values) for values in timings.values() if len(values)]
    if not columns:
        return summarise([], period_ms)
    lengths = {len(column) for column in columns}
    if len(lengths) > 1:
        raise ValueError(f"phases recorded different frame counts: {sorted(lengths)}")
    return summarise([sum(frame) for frame in zip(*columns)], period_ms)


def refuse(detectors: Sequence[str], dataset: str) -> None:
    """Stop before anything runs if a detector has no cell on this dataset."""
    for name in detectors:
        if name not in TABLES[dataset]:
            raise ValueError(f"{name} has no cell on {dataset}; its table times {', '.join(TABLES[dataset])}")


def default_out(dataset: str, device: str, threads: int) -> Path:
    """One file per dataset, device and thread count: a run never overwrites another's table."""
    return REPO / "results" / "latency" / f"latency_{dataset}_{device}_t{threads}.json"


def decoder_of(name: str, dataset: str) -> str:
    """Which decoder this cell's accuracy was read with: `authors` (their greedy suppression) or `vote-grid`."""
    network = "drspaam" if name == "drspaam_stream" else name
    return "authors" if (dataset, network) in AUTHORS_DECODER else "vote-grid"


def build(name: str, dataset: str, device: str, threads: Optional[int] = None):
    """The network whose accuracy sits in this dataset's cell, on its device -- never a default-constructed stand-in.

    The FROG sweep of 2026-10-11 built DR-SPAAM as `DrSpaamDetector()`: five scans and untrained weights, where its
    write-up said the released ten.
    """
    if name in ONNX:
        from takheliped.detectors import lfe_detector  # noqa: PLC0415
        kind = lfe_detector.LFEPeaksDetector if name == "lfe_peaks" else lfe_detector.LFEPPNDetector
        options = dict(providers=[PROVIDERS[device]], threads=threads)
        if dataset in LFE_GRAPHS:
            # Their model trained on this dataset, on the grid its test is written on: JRDB's widened 1,092 beams, and
            # Sixth-Sense's full circle, which the network reads after training on the 66-ray crop.
            from lfe_on_drow import LAYOUTS  # noqa: PLC0415
            layout = LAYOUTS[dataset].of("test")
            options.update(onnx_path=LFE_GRAPHS[dataset][name], scan_far=layout.far_m,
                           trained_angles=np.linspace(-layout.fov / 2, layout.fov / 2, layout.width, endpoint=False))
        return kind(**options)
    import torch                                                    # noqa: PLC0415 -- only the timing path needs it
    network = "drspaam" if name == "drspaam_stream" else name
    if (dataset, network) in TRAINED:
        import evaluate  # noqa: PLC0415
        net, _ = evaluate.load_network(network, TRAINED[dataset, network], EVALUATED.get(dataset, dataset))
    elif network == "drspaam":
        from takheliped.detectors.architectures import DrSpaamDetector  # noqa: PLC0415
        net = DrSpaamDetector.load_published()
    else:
        from takheliped.detectors import DETECTOR_REGISTRY  # noqa: PLC0415
        kind = DETECTOR_REGISTRY[name]
        net = kind.init(verbose=False) if hasattr(kind, "init") else kind()
    if hasattr(net, "to"):
        net = net.to(torch.device("cuda" if device == "gpu" else "cpu"))
    if hasattr(net, "eval"):
        net.eval()
    return net


def four_classes(confs) -> np.ndarray:
    """`forward_one`'s scores with a one-column head's in the person's slot, as `train.evaluate_auc` scores them.

    DROW3 retrained here with DR-SPAAM's one person logit returns that one sigmoid column, and the vote grid reads classes
    from column 1 on: handed it as it came, the grid saw no voter, and the cells timed before 2026-12-23 decoded nothing.
    """
    confs = np.asarray(confs)
    if confs.ndim == 2 and confs.shape[1] == 1:
        wide = np.zeros((len(confs), 4), confs.dtype)
        wide[:, 3] = confs[:, 0]
        return wide
    return confs


def person_scores(logits) -> np.ndarray:
    """Four-class scores from the streamed network's logits: a one-column head's sigmoid in the person's slot, else a softmax."""
    import torch                                                    # noqa: PLC0415
    if logits.shape[-1] == 1:
        confs = torch.zeros(logits.shape[0], 4, device=logits.device)
        confs[:, 3] = torch.sigmoid(logits)[:, 0]
        return confs.cpu().numpy()
    return torch.softmax(logits, dim=-1).cpu().numpy()


def streaming_step(net, prepare: Callable[[int], object], finish: Callable[[np.ndarray, np.ndarray, int], None],
                   device) -> Step:
    """One frame of DR-SPAAM as published: one scan's cutouts encoded, the template the last frame left attended to."""
    state = None

    def step(index: int) -> Dict[str, float]:
        nonlocal state
        start = time.perf_counter()
        x = prepare(index)
        built = time.perf_counter()
        logits, votes, state = net.stream(x.to(device), state)
        confs, votes = person_scores(logits), votes.cpu().numpy()
        ran = time.perf_counter()
        finish(confs, votes, index)
        done = time.perf_counter()
        return dict(preprocess=1000 * (built - start), network=1000 * (ran - built), decode=1000 * (done - ran))
    return step


def run(step: Step, count: int, warmup: int, period_ms: float) -> Dict[str, Dict]:
    """`count` frames through `step`, the first `warmup` untimed: each phase, and what the whole frame cost."""
    phases: Dict[str, List[float]] = {}
    for index in range(count):
        timed = step(index)
        if index >= warmup:
            for phase, ms in timed.items():
                phases.setdefault(phase, []).append(ms)
    return dict(phases={phase: summarise(values, period_ms) for phase, values in phases.items()},
                total=per_frame_total(phases, period_ms))


def time_detector(name: str, dataset: str, device: str, frames: int, threads: int) -> Dict[str, Dict]:
    """One detector over `frames` consecutive scans of the test split's longest recording, after the device's warm-up."""
    import torch                                                    # noqa: PLC0415
    from types import SimpleNamespace                               # noqa: PLC0415
    from evaluate import _load_dataset                              # noqa: PLC0415
    from train import _extract_input                                # noqa: PLC0415

    torch.set_num_threads(threads)
    if device == "gpu" and name in ONNX:
        import onnxruntime                                          # noqa: PLC0415
        if PROVIDERS["gpu"] not in onnxruntime.get_available_providers():
            raise RuntimeError("this onnxruntime has no DirectML provider: run LFE on the GPU under .venv-ort-dml")
    if device == "gpu" and name not in ONNX and not torch.cuda.is_available():
        raise RuntimeError("torch sees no GPU here: run torch's detectors on the GPU under .venv")
    target = torch.device("cuda" if device == "gpu" and name not in ONNX else "cpu")
    net = build(name, dataset, device, threads)
    window = 1 if name == "drspaam_stream" else getattr(net, "num_scans", 1)
    ds, cfg = _load_dataset(SimpleNamespace(dataset=EVALUATED.get(dataset, dataset), split="test", eval_time_frame=window))
    sequence = int(np.argmax([len(s) for s in ds.scans]))
    scans = ds.scans[sequence]
    angles = cfg.angles_fn(len(scans[0]))
    count = min(frames + WARMUP[device], len(scans))
    decoder = decoder_of(name, dataset)

    def history(index, size):
        return ds.get_scan(sequence, index, size, dtime=1)

    if name in ONNX:
        def step(index):
            # The ONNX detectors take the scan and the laser's angles, and do the rest inside the one call.
            start = time.perf_counter()
            net.detect(scans[index], angles)
            return dict(network=1000 * (time.perf_counter() - start))
    elif name == "drspaam_stream":
        def prepare(index):
            past, poses = history(index, 1)
            return _extract_input(net, scans[index], past, poses, angles, cfg, "cpu")[:, 0, :]

        step = streaming_step(net, prepare, lambda confs, votes, index: decode(net, scans[index], angles, confs, votes,
                                                                              decoder=decoder), target)
    else:
        def step(index):
            past, poses = history(index, window)
            start = time.perf_counter()
            # `forward_one` is numpy in, numpy out on every trainable detector here *except* Li2Former, whose own takes the
            # tensor -- `from_numpy` refuses a Tensor on one side and `unsqueeze` an array on the other, so ask which.
            x = network_input(name, _extract_input(net, scans[index], past, poses, angles, cfg, "cpu"))
            built = time.perf_counter()
            confs, votes = net.forward_one(x)
            confs = four_classes(confs)
            ran = time.perf_counter()
            decode(net, scans[index], angles, confs, votes, decoder=decoder)
            done = time.perf_counter()
            return dict(preprocess=1000 * (built - start), network=1000 * (ran - built), decode=1000 * (done - ran))

    with torch.no_grad():
        return run(step, count, WARMUP[device], PERIOD_MS[dataset])


def network_input(name: str, tensor):
    """What this detector's `forward_one` accepts: Li2Former the tensor, everyone else an array of it."""
    return tensor if name in TENSOR_IN else tensor.cpu().numpy()


def decode(net, scan, angles, confs, votes, decoder: str = "vote-grid") -> None:
    """Turn per-beam outputs into detections the way this head's cell is read: peaks, a vote grid, or with `decoder`
    `authors` their greedy suppression at 0.5 m on the person's column, as `upstream_scoring.decode_theirs` reads it."""
    from scipy.signal import find_peaks                             # noqa: PLC0415
    from takheliped.utils.drow_utils import _win2global, votes_to_detections    # noqa: PLC0415

    if getattr(net, "head_type", "drow") == "heatmap":
        find_peaks(np.asarray(confs).reshape(-1), height=HEATMAP_HEIGHT, distance=HEATMAP_DISTANCE)
        return
    if decoder == "authors":
        import upstream_scoring                                     # noqa: PLC0415
        confs = np.asarray(confs, np.float32)
        upstream_scoring.nms_detections(np.asarray(scan)[None], angles,
                                        confs[:, upstream_scoring.WP_COLUMN] if confs.ndim == 2 else confs, votes, min_dist=0.5)
        return
    # A vote head decodes in two steps, as `evaluate_auc` does it: each beam's offset becomes a global point, then the points
    # are voted into detections. `votes_to_detections` takes those points and the probabilities -- not the scan and the votes.
    scan, votes = np.asarray(scan, np.float64)[None], np.asarray(votes)[None]
    radius, bearing = _win2global(scan, angles[None], votes[:, :, 0], votes[:, :, 1])
    votes_to_detections(radius * -np.sin(bearing), radius * np.cos(bearing), np.asarray(confs)[None], **V2D)


def takheliped_row(dataset: str, device: str, source: Optional[Path] = None) -> Optional[Dict[str, Dict]]:
    """TAKHeLiPeD's three stages on FROG's CPU, from the measurement that already took them under this protocol.

    That run timed the whole frame as well as its stages, so its own total travels with the row rather than being
    rebuilt from the stages here -- it is the measured end-to-end tail, which no arithmetic on the stages recovers. It
    is a FROG CPU measurement, so it joins no other table. `source` names one taken beside this run, in the same
    session; a named one that is missing is an error, since dropping the row would pass for a table without it.
    """
    if (dataset, device) != ("frog", "cpu"):
        return None
    if source is None:
        if not TAKHELIPED_LATENCY.exists():
            return None
        source = TAKHELIPED_LATENCY
    d = json.loads(source.read_text())
    period = PERIOD_MS["frog"]

    def phase(key):
        return dict(frames=d["frames"], median=d[key]["median"], p99=d[key]["p99"], mean=d[key]["mean"],
                    budget_median=d[key]["median"] / period, budget_p99=d[key]["p99"] / period)

    return dict(phases={name: phase(key) for name, key in
                        (("network", "stage2"), ("decode", "decode"), ("memory", "memory")) if key in d},
                total=phase("total"))


def pending(requested: Sequence[str], done: Dict[str, Dict], redo: bool = False) -> List[str]:
    """Which of the requested detectors still need timing, in the order asked.

    A row that exists but holds no timing is **not** done: the only way to get one is a detector that could not be
    timed, and the likeliest reason it is in the file is a harness fault since fixed.
    """
    return [name for name in requested
            if redo or (done.get(name) or {}).get("total", {}).get("median") is None]


def merge(done: Dict[str, Dict], fresh: Dict[str, Dict]) -> Dict[str, Dict]:
    """The table after this run: every row it timed, over every row already there. The output is the table, not a slice."""
    return {**done, **fresh}


def partial_of(out: Path) -> Path:
    """Where rows go while a run is under way. `run_queue` reads an output that exists as a job that finished and kills it,
    so the output itself appears once, when every requested detector has been tried."""
    return out.with_name(f"{out.stem}.partial.json")


def load_rows(out: Path) -> Dict[str, Dict]:
    """The table so far: the finished output's rows, under the rows an interrupted run left in its partial file."""
    rows: Dict[str, Dict] = {}
    for path in (out, partial_of(out)):
        if path.exists():
            rows = merge(rows, json.loads(path.read_text(encoding="utf-8"))["rows"])
    return rows


def save(out: Path, table: Dict, table_md: str, final: bool) -> None:
    """Mid-run, the partial file; at the end, the output and its markdown, and the partial file goes."""
    out.parent.mkdir(parents=True, exist_ok=True)
    (out if final else partial_of(out)).write_text(json.dumps(table, indent=1), encoding="utf-8")
    if final:
        out.with_suffix(".md").write_text(table_md + "\n", encoding="utf-8")
        partial_of(out).unlink(missing_ok=True)


def total_of(row: Dict) -> Dict[str, Optional[float]]:
    """A row's total: the one it was measured with, or nothing -- never a total reconstructed from its phases."""
    return row.get("total") or dict(median=None, p99=None, budget_p99=None)


DISPLAY = dict(lfe_peaks="LFE-Peaks", lfe_ppn="LFE-PPN",
               spacetime_cnn="SpaceTimeCNN", drow="DrowDetector (DROW3)",
               drspaam="DrSpaamDetector (DR-SPAAM), windowed", drspaam_stream="DrSpaamDetector (DR-SPAAM), streaming",
               li2former="Li2FormerDetector", takheliped="**TAKHeLiPeD**, whole detector")


def heading(threads: int, dataset: str, device: str, frames: int) -> str:
    name = DATASET_NAMES[dataset]
    return (f"{device.upper()}, {threads} threads, batch 1, {frames:,} consecutive {name} test scans, "
            f"against {name}'s {PERIOD_MS[dataset]:.1f} ms frame period")


def markdown(rows: Dict[str, Dict], threads: int, dataset: str, device: str, frames: int) -> str:
    """The same table as `report`, as `memory/performance-log.md` wants it -- cheapest first, and emitted rather than typed."""
    def cost(item):
        return total_of(item[1]).get("median") or float("inf")

    out = [f"**{heading(threads, dataset, device, frames)}.**", "",
           "| detector | pre | network | decode | memory | **total** | p99 | p99 vs budget |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, row in sorted(rows.items(), key=cost):
        total, phases = total_of(row), row.get("phases", {})
        cells = [f"{(phases.get(p) or {}).get('median'):.2f}" if (phases.get(p) or {}).get("median") is not None else "--"
                 for p in ("preprocess", "network", "decode", "memory")]
        if total.get("median") is None:
            out.append(f"| {DISPLAY.get(name, name)} | " + " | ".join(cells) + f" | not timed | -- | {row.get('failed', '--')} |")
            continue
        out.append(f"| {DISPLAY.get(name, name)} | " + " | ".join(cells) +
                   f" | **{total['median']:.2f} ms** | {total['p99']:.2f} | **{total['budget_p99']:.0%}** |")
    return "\n".join(out)


def report(rows: Dict[str, Dict], threads: int, dataset: str, device: str, frames: int) -> None:
    print(f"\n{heading(threads, dataset, device, frames)}\n")
    print(f"  {'detector':<16} {'pre':>7} {'network':>8} {'decode':>7} {'memory':>7} {'total':>8} {'p99':>8} {'budget':>8}")
    for name, row in rows.items():
        total, phases = total_of(row), row.get("phases", {})
        cells = {p: (phases.get(p, {}) or {}).get("median") for p in ("preprocess", "network", "decode", "memory")}
        line = f"  {name:<16}" + "".join(f"{v:>8.2f}" if v is not None else f"{'-':>8}" for v in cells.values())
        print(f"{line}{total['median']:>8.2f}{total['p99']:>8.2f}{total['budget_p99']:>7.0%}"
              if total["median"] is not None else f"{line}{'-':>8}{'-':>8}{'-':>8}", flush=True)
    print("\n  'pre' is building the input; a detector whose released form does everything in one call reports it all as "
          "network.\n  'total' and 'p99' are per-frame costs; 'budget' is the p99's share of the frame period.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=tuple(PERIOD_MS), default="frog", help="whose test scans, and whose frame period")
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--frames", type=int, default=None, help="timed scans per detector, after a warm-up (default: FRAMES)")
    ap.add_argument("--threads", type=int, default=4, help="torch's and onnxruntime's threads, stated because it changes the answer")
    ap.add_argument("--detectors", nargs="+", default=None,
                    help="default: every detector with a cell on the dataset that runs on the device")
    ap.add_argument("--out", type=Path, default=None, help="default: results/latency/latency_<dataset>_<device>_t<threads>.json")
    ap.add_argument("--redo", action="store_true", help="re-time detectors the output already holds, instead of skipping them")
    ap.add_argument("--takheliped", type=Path, default=None,
                    help="FROG CPU only: TAKHeLiPeD's latency_cpu_t<threads>.json taken in this session "
                         "(default: the adopted recipe's published one)")
    args = ap.parse_args()

    frames = args.frames or FRAMES[args.dataset]
    detectors = args.detectors or list(TABLES[args.dataset])
    refuse(detectors, args.dataset)
    out = args.out or default_out(args.dataset, args.device, args.threads)
    rows = load_rows(out)
    queue = pending(detectors, rows, args.redo)
    if skipped := [n for n in detectors if n not in queue]:
        print(f"already timed, skipping: {', '.join(skipped)} (--redo to repeat them)", flush=True)

    def persist(final=False):
        """After every detector, because the slowest take most of an hour each and an interruption must not cost them."""
        save(out, dict(dataset=args.dataset, device=args.device, threads=args.threads, frames=frames,
                       period_ms=PERIOD_MS[args.dataset], rows=rows),
             markdown(rows, args.threads, args.dataset, args.device, frames), final)

    for name in queue:
        print(f"timing {name} on {args.dataset}, {args.device} ...", flush=True)
        try:
            rows = merge(rows, {name: time_detector(name, args.dataset, args.device, frames, args.threads)})
        except BaseException as failure:                            # one detector must not take the table with it
            print(f"  {name}: could not be timed -- {type(failure).__name__}: {failure}", flush=True)
            rows = merge(rows, {name: dict(phases={}, total=summarise([], PERIOD_MS[args.dataset]),
                                           failed=f"{type(failure).__name__}: {failure}")})
        persist()
    takheliped = takheliped_row(args.dataset, args.device, args.takheliped)
    if takheliped:
        rows = merge(rows, dict(takheliped=takheliped))

    report(rows, args.threads, args.dataset, args.device, frames)
    persist(final=True)
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    try:
        main()
        code = 0
    except SystemExit as leaving:        # argparse's --help and its usage errors: pass their status through
        code = leaving.code if isinstance(leaving.code, int) else (0 if leaving.code is None else 1)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    os._exit(code)                          # a finished ROCm process can hang past a normal exit (memory/gotchas.md)
