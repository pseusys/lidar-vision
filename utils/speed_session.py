#!/usr/bin/env python3
"""The comparison table's one matched speed session: every speed in `docs/COMPARISON.md`, timed in one sitting on an
idle host (decided 2026-12-14; the protocol in full is `memory/interpreting-evaluation.md`, "The comparison table's
speeds").

**When.** Once every network the table holds is trained -- this project's seeds on every row and sub-row
(`queue_sub_row_seeds.py`), Li2Former's retrain on DROW, Sixth-Sense's network on the other datasets and the third
parties on Sixth-Sense (`queue_sixth_sense_cells.py`) -- and never before, so no cell needs a second session. A network
trained later is added to `RUNS`, not timed apart. LFE's JRDB and Sixth-Sense models are exported to ONNX first
(`lfe_to_onnx.py --dataset jrdb`, `--dataset sixth-sense`); the smoke fails on a graph that is missing.

**The host.** Idle, and this script started at Normal priority, never from a queue: by hand from a terminal, or through
the Task Scheduler with the task's priority set to 4 and read back, since its tasks run at BelowNormal by default (owner,
2026-12-22). No training, no queue, no other Python process of the project; Steam and
Edge closed; VS Code's C/C++ extension not indexing. Before each step the host's CPU load is read over three seconds
(`cpu_busy`); a step that would start with the host more than 10% busy is not timed then but moved to the end of its
round, and one still busy there is timed and marked `busy` in the journal.

**The builds.** Every CPU row under PyTorch's stock CPU wheel in `.venv-ort-dml`, which follows `--threads`; every GPU
row under `.venv`'s ROCm build, except LFE's graphs, which run on onnxruntime's DirectML provider in `.venv-ort-dml`.

**One run.** Scan in, detections out, batch 1, 4 threads, the test split's longest recording in order: 2,000 frames on
FROG, DROW and Sixth-Sense, JRDB's whole 900, windowed DR-SPAAM and Li2Former 300. TAKHeLiPeD through
`tracking_baselines.py latency`, every seed's memory on every row and sub-row, Sixth-Sense's round the wrapped circle;
the third parties through `cpu_latency.py`, one detector a run, Sixth-Sense's round its circle; Sixth-Sense's released
model through `sixth_sense_baseline.py --latency`, and its network trained on FROG, DROW and JRDB through
`sixth_sense_retrain.py latency` on each dataset's test written in their layout. Each tool's own warm-up runs untimed first.

**The rounds.** The CPU's two rounds, then the GPU's two, each second round in the reverse order of its first. A cell
whose two rounds disagree by more than 5% gets a third round at the end of the session. Every run writes its own file
under `results/speed_session/`, and a run whose file exists is not run again, so an interrupted session resumes.

**A cell** is the median over its runs' medians, every seed and every round; its p99 the same way, set against the
laser's period (FROG 25 ms, DROW 78.7, JRDB 66.7, Sixth-Sense 100), its phases beside it.

    python speed_session.py --list        # every run, in the order the first round takes them
    python speed_session.py --smoke       # every run at 20 frames, its files deleted after: run this first
    python speed_session.py               # the session, about six to seven hours
    python speed_session.py --report      # the cells, into results/speed_session/cells.json
"""
from argparse import ArgumentParser
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from shutil import rmtree
from statistics import median
from subprocess import STDOUT, run as subprocess_run
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import json
import sys
import time

import queue_drow_paste_whole
import queue_paste_drow_jrdb
import queue_phase4 as phase4
import queue_sub_row_seeds as sub_rows
from queue_freeze import STAGE2_DIRS as FROG_STAGE2_DIRS
from queue_sixth_sense_window_memory import window_memory
from run_queue import CHECKPOINTS, REPO, UTILS, Job

SESSION = REPO / "results" / "speed_session"
SMOKE = SESSION / "smoke"
JOURNAL = SESSION / "session.jsonl"
STOCK = REPO / ".venv-ort-dml" / "Scripts" / "python.exe"
ROCM = REPO / ".venv" / "Scripts" / "python.exe"
THREADS = "4"
BUSY = 0.10
DISAGREE = 0.05
SMOKE_FRAMES = 20
#: What `tracking_baselines.py latency` names its file inside `--out`, by device.
TRACKING_FILE = {"cpu": f"latency_cpu_t{THREADS}.json", "gpu": f"latency_gpu_t{THREADS}.json"}
#: Each row's laser period, which its p99 is set against.
_RATE_HZ = {"FROG": 40.01, "DROW": 12.70, "JRDB": 14.99, "Sixth-Sense": 10.0}
ROWS = ("FROG official", "FROG balanced", "DROW official", "DROW balanced", "JRDB", "Sixth-Sense official",
        "Sixth-Sense balanced", "Sixth-Sense geometry-balanced")
PERIOD_MS = {row: 1000.0 / _RATE_HZ[row.split()[0]] for row in ROWS}


@dataclass(frozen=True)
class Run:
    """One timing: which cell it reads into, on which device and interpreter, and the tool's arguments without its frame
    count and output, which `command` adds."""

    name: str
    row: str
    column: str
    device: str
    python: Path
    script: str
    args: Tuple[str, ...]
    frames: int
    detector: Optional[str] = None
    root: Path = SESSION


def _trained(job: Job) -> Tuple[str, Path]:
    """A training job's memory and the stage 2 it read."""
    return job.name, Path(job.cli[job.cli.index("--stage2") + 1])


def _memories(jobs: Sequence[Job], marker: str) -> List[Tuple[str, Path]]:
    return [_trained(j) for j in jobs if j.cli[:2] == ("train_takheliped.py", "step3a") and marker in j.name]


#: Every row's and sub-row's memories, every seed, with the sensor flags the latency tool reads its test scans by. DROW's
#: partitions share its sensor, and Sixth-Sense's tests' longest recording is the OptiTrack one in every partition, so
#: both are timed on their dataset's own scans.
OURS: Dict[str, Tuple[Tuple[str, ...], List[Tuple[str, Path]]]] = {
    "FROG official": ((), [(phase4.frog_stage3_name(s), CHECKPOINTS / FROG_STAGE2_DIRS[s] / phase4.AVERAGED) for s in (0, 1, 2)]),
    "FROG balanced": (("--frog-mode", "balanced"), [(phase4.BALANCED_FROG, CHECKPOINTS / "balanced_stage2_s0" / phase4.AVERAGED),
                                                    *_memories(sub_rows.JOBS, "frog_balanced")]),
    "DROW official": (("--dataset", "drow"), [_trained(queue_paste_drow_jrdb.MEMORY), *_memories(queue_drow_paste_whole.JOBS, "_paste_")]),
    "DROW balanced": (("--dataset", "drow"), _memories(sub_rows.JOBS, sub_rows.DROW_NAME)),
    "JRDB": (phase4.JRDB, [_trained(j) for j in phase4.MEMORIES["jrdb"]]),
    "Sixth-Sense official": (phase4.SIXTH_SENSE_CIRCLE, [_trained(window_memory(s).training) for s in (0, 1, 2)]),
    **{f"Sixth-Sense {partition}": (phase4.SIXTH_SENSE_CIRCLE, _memories(sub_rows.JOBS, name))
       for partition, (name, _, _) in sub_rows.SIXTH_SENSE_PARTITIONS.items()},
}
#: The third parties with a cell on each dataset, as `cpu_latency.py` names them, and their frame counts.
THIRD_PARTIES = {"DROW3": ("drow", None), "DR-SPAAM streaming": ("drspaam_stream", None), "DR-SPAAM windowed": ("drspaam", 300),
                 "LFE-PPN": ("lfe_ppn", None), "LFE-Peaks": ("lfe_peaks", None)}
_EVERY = ("DROW3", "DR-SPAAM streaming", "DR-SPAAM windowed", "LFE-PPN", "LFE-Peaks")
CELLS = {"FROG official": ("frog", _EVERY), "DROW official": ("drow", _EVERY), "JRDB": ("jrdb", _EVERY),
         "Sixth-Sense official": ("sixth-sense", _EVERY)}
DATASET_FRAMES = {"frog": 2000, "drow": 2000, "jrdb": 900, "sixth-sense": 2000}
#: The rows Sixth-Sense's network has a cell on beside its own, trained there by `sixth_sense_retrain.py`.
SIXTH_SENSE_MODEL_ELSEWHERE = {"FROG official": "frog", "DROW official": "drow", "JRDB": "jrdb"}


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower()).strip("_")


def _ours(device: str) -> List[Run]:
    runs = []
    for row, (flags, memories) in OURS.items():
        for memory, stage2 in memories:
            runs.append(Run(name=f"takheliped_{_slug(row)}_{memory}_{device}", row=row, column="TAKHeLiPeD", device=device,
                            python=STOCK if device == "cpu" else ROCM, script="tracking_baselines.py",
                            args=("latency", *flags, "--stage2", str(stage2), "--memory", str(phase4.memory_of(memory)),
                                  "--device", "cpu" if device == "cpu" else "auto", "--threads", THREADS), frames=2000))
    return runs


def _theirs(device: str) -> List[Run]:
    runs = []
    for row, (dataset, columns) in CELLS.items():
        for column in columns:
            detector, frames = THIRD_PARTIES[column]
            python = STOCK if device == "cpu" or column.startswith("LFE") else ROCM
            runs.append(Run(name=f"{detector}_{dataset}_{device}", row=row, column=column, device=device, python=python,
                            script="cpu_latency.py", detector=detector, frames=frames or DATASET_FRAMES[dataset],
                            args=("--dataset", dataset, "--device", device, "--threads", THREADS, "--detectors", detector)))
    runs.append(Run(name=f"sixth_sense_released_{device}", row="Sixth-Sense official", column="Sixth-Sense's model", device=device,
                    python=STOCK if device == "cpu" else ROCM, script="sixth_sense_baseline.py", frames=2000,
                    args=("--device", "cpu" if device == "cpu" else "cuda", "--threads", THREADS)))
    for row, dataset in SIXTH_SENSE_MODEL_ELSEWHERE.items():
        runs.append(Run(name=f"sixth_sense_model_{dataset}_{device}", row=row, column="Sixth-Sense's model", device=device,
                        python=STOCK if device == "cpu" else ROCM, script="sixth_sense_retrain.py", frames=DATASET_FRAMES[dataset],
                        args=("latency", "--dataset", dataset, "--device", "cpu" if device == "cpu" else "cuda", "--threads", THREADS)))
    return runs


RUNS: List[Run] = [*_ours("cpu"), *_theirs("cpu"), *_ours("gpu"), *_theirs("gpu")]


def output(run: Run, round_: int) -> Path:
    """The file one round of `run` writes."""
    directory = run.root / f"{run.name}_r{round_}"
    return directory / TRACKING_FILE[run.device] if run.script == "tracking_baselines.py" else directory / "latency.json"


def command(run: Run, round_: int) -> Tuple[Path, Tuple[str, ...]]:
    """The interpreter and the command line of one round of `run`."""
    out = output(run, round_)
    frames = ("--latency", str(run.frames)) if run.script == "sixth_sense_baseline.py" else ("--frames", str(run.frames))
    target = out.parent if run.script == "tracking_baselines.py" else out
    return run.python, (run.script, *run.args, *frames, "--out", str(target))


def smoke(run: Run) -> Run:
    """`run` at 20 frames, writing under `SMOKE`, whose files are deleted after."""
    return replace(run, frames=SMOKE_FRAMES, root=SMOKE)


def schedule(runs: Sequence[Run]) -> List[Tuple[str, int, List[Run]]]:
    """The four rounds: the CPU's two, then the GPU's two, each second round the first reversed."""
    rounds = []
    for device in ("cpu", "gpu"):
        mine = [r for r in runs if r.device == device]
        rounds += [(device, 1, mine), (device, 2, mine[::-1])]
    return rounds


def cpu_busy(seconds: float = 3.0) -> float:
    """The whole machine's busy share over `seconds`, from the kernel's own idle, kernel and user times: no counter names,
    which this host localises, and no package beyond the standard library."""
    import ctypes
    from ctypes import wintypes

    def times():
        idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return [(t.dwHighDateTime << 32) | t.dwLowDateTime for t in (idle, kernel, user)]

    before = times()
    time.sleep(seconds)
    idle, kernel, user = (b - a for a, b in zip(before, times()))
    total = kernel + user                                  # kernel time includes idle time
    return 1.0 - idle / total if total else 0.0


def play(runs: Sequence[Run], round_: int, execute: Callable[[Run, int], int], load: Callable[[], float],
         done: Callable[[Run, int], bool], journal: Path) -> List[dict]:
    """One round: each run not `done`, its load read first; one that would start busy goes to the end of the round, and
    one still busy there runs and is marked so. Every step is journalled, a line of JSON each."""
    log, deferred = [], []

    def step(run: Run, last: bool) -> None:
        busy = load()
        entry = dict(run=run.name, round=round_, load=round(busy, 3), at=datetime.now().isoformat(timespec="seconds"))
        if busy > BUSY and not last:
            deferred.append(run)
            entry["deferred"] = True
        else:
            started = time.perf_counter()
            entry.update(exit=execute(run, round_), seconds=round(time.perf_counter() - started, 1))
            if busy > BUSY:
                entry["busy"] = True
        log.append(entry)
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    for run in runs:
        if not done(run, round_):
            step(run, last=False)
    for run in deferred:
        step(run, last=True)
    return log


def measured(path: Path, detector: Optional[str]) -> Optional[dict]:
    """One run's median, p99 and phase medians from its tool's file; None for a detector that could not be timed."""
    d = json.loads(path.read_text(encoding="utf-8"))
    if detector is not None:
        row = d["rows"][detector]
        phases = {k: v["median"] for k, v in row.get("phases", {}).items()}
        d = {**row}
    else:
        phases = {k: v["median"] for k, v in d.items() if isinstance(v, dict) and k != "total"}
    total = d.get("total") or {}
    if total.get("median") is None:
        return None
    return dict(median=total["median"], p99=total["p99"], phases=phases)


def cells(readings: Dict[Tuple[str, str, str], List[dict]]) -> Dict[Tuple[str, str, str], dict]:
    """Each cell from its runs: the median of their medians and of their p99s, the p99 against the row's period."""
    out = {}
    for (row, column, device), runs in readings.items():
        p99 = median(r["p99"] for r in runs)
        phases = sorted({k for r in runs for k in r["phases"]})
        out[(row, column, device)] = dict(median=median(r["median"] for r in runs), p99=p99, budget_p99=p99 / PERIOD_MS[row],
                                          runs=len(runs), phases={k: median(r["phases"][k] for r in runs if k in r["phases"])
                                                                  for k in phases})
    return out


def unsteady(by_round: Dict[Tuple[str, str, str], Dict[int, List[float]]]) -> List[Tuple[str, str, str]]:
    """The cells whose first two rounds disagree by more than 5%, each round read as the median of its runs' medians."""
    out = []
    for cell, rounds in by_round.items():
        if 1 in rounds and 2 in rounds and rounds[1] and rounds[2]:
            a, b = median(rounds[1]), median(rounds[2])
            if abs(a - b) / min(a, b) > DISAGREE:
                out.append(cell)
    return out


def _cell(run: Run) -> Tuple[str, str, str]:
    return run.row, run.column, run.device


def _read(runs: Sequence[Run], rounds: Sequence[int]) -> Tuple[Dict, Dict]:
    """Every finished run's reading, by cell, and its medians by cell and round."""
    readings, by_round = {}, {}
    for run in runs:
        for k in rounds:
            path = output(run, k)
            reading = measured(path, run.detector) if path.exists() else None
            if reading is not None:
                readings.setdefault(_cell(run), []).append(reading)
                by_round.setdefault(_cell(run), {}).setdefault(k, []).append(reading["median"])
    return readings, by_round


def _execute(run: Run, round_: int) -> int:
    python, cli = command(run, round_)
    log = output(run, round_).parent / "log.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"{datetime.now():%H:%M:%S} round {round_}: {run.name}", flush=True)
    with log.open("w", encoding="utf-8") as f:
        code = subprocess_run([str(python), *cli], cwd=UTILS, stdout=f, stderr=STDOUT).returncode
    if code:
        print(f"  exit {code}; its log is {log}", flush=True)
    return code


def session(runs: Sequence[Run]) -> None:
    for device, k, ordered in schedule(runs):
        print(f"{device.upper()} round {k}: {len(ordered)} runs", flush=True)
        play(ordered, k, _execute, cpu_busy, lambda run, r: output(run, r).exists(), JOURNAL)
    _, by_round = _read(runs, (1, 2))
    again = unsteady(by_round)
    if again:
        print(f"a third round for {len(again)} cells whose rounds disagree by more than {DISAGREE:.0%}", flush=True)
        play([r for r in runs if _cell(r) in again], 3, _execute, cpu_busy, lambda run, r: output(run, r).exists(), JOURNAL)


def report(runs: Sequence[Run]) -> None:
    readings, _ = _read(runs, (1, 2, 3))
    table = cells(readings)
    missing = sorted({_cell(r) for r in runs} - set(table))
    print(f"{'row':<32}{'column':<22}{'dev':<5}{'median':>9}{'p99':>9}{'p99/period':>11}{'runs':>6}")
    for (row, column, device), c in sorted(table.items(), key=lambda item: (ROWS.index(item[0][0]), item[0][1], item[0][2])):
        print(f"{row:<32}{column:<22}{device:<5}{c['median']:>9.2f}{c['p99']:>9.2f}{c['budget_p99']:>10.0%}{c['runs']:>6}")
    for cell in missing:
        print(f"not measured: {' / '.join(cell)}")
    out = SESSION / "cells.json"
    out.write_text(json.dumps([dict(row=r, column=c, device=d, **v) for (r, c, d), v in table.items()], indent=1), encoding="utf-8")
    print(f"wrote {out}")


def main() -> int:
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    what = parser.add_mutually_exclusive_group()
    what.add_argument("--list", action="store_true", help="every run, in the first round's order")
    what.add_argument("--smoke", action="store_true", help="every run at 20 frames; nothing is kept")
    what.add_argument("--report", action="store_true", help="the cells from the runs on file")
    args = parser.parse_args()
    if args.list:
        for device, k, ordered in schedule(RUNS)[::2]:
            for run in ordered:
                print(f"{device:<4}{run.python.parent.parent.name:<15}{run.name}")
        return 0
    if args.report:
        report(RUNS)
        return 0
    if args.smoke:
        failed = [run.name for run in map(smoke, RUNS) if _execute(run, 1)]
        rmtree(SMOKE, ignore_errors=True)
        print("smoke: every run worked" if not failed else f"smoke: {len(failed)} failed: {', '.join(failed)}")
        return 1 if failed else 0
    session(RUNS)
    report(RUNS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
