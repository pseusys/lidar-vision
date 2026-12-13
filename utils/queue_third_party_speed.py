#!/usr/bin/env python3
"""Every third-party cell of `docs/COMPARISON.md` timed on its own dataset's scans, on the CPU and on the GPU (owner, 2026-12-13).

The speed table so far was FROG's alone, on the CPU. Its DR-SPAAM row was a default-constructed network, five scans and
untrained weights, where the write-up said ten. Its LFE rows ran on onnxruntime's own thread pool, every core, while the table
said four threads. This queue times each cell's own network under `cpu_latency.py`'s protocol, with these jobs in this order:

- on the CPU, each dataset's published forms, with DR-SPAAM streamed as its authors released it. FROG's DROW3 is
  timed again beside them, to tell whether this host still reads the 320.93 ms of 2026-10-11;
- on the GPU, torch's detectors through ROCm, then LFE's graphs through DirectML in `.venv-ort-dml`, then Sixth-Sense's
  model;
- last, windowed DR-SPAAM on the CPU, a ten-scan window encoded every frame, about an hour on each dataset.

No job waits on another, so the queue runs in the order written, and the published forms are timed before the windowed
rows, however long those take. LFE's DROW graphs are exported by hand before launch (`lfe_to_onnx.py`).

    python queue_third_party_speed.py --list
    python queue_third_party_speed.py

About four to five hours in all. Nothing else may run beside it: it is a timing run. Launch detached through the Task
Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from pathlib import Path

from queue_phase4 import GATE
from run_queue import REPO, Job, main

LATENCY = REPO / "results" / "latency"
#: onnxruntime with DirectML, which `.venv`'s onnxruntime lacks and cannot share a venv with (`memory/commands.md`).
DIRECTML_PYTHON = REPO / ".venv-ort-dml" / "Scripts" / "python.exe"
THREADS = "4"


def _timed(dataset: str, device: str, *detectors: str, form: str = "", python: Path | None = None) -> Job:
    name = f"latency_{dataset}_{device}" + (f"_{form}" if form else "")
    out = LATENCY / f"{name}_t{THREADS}.json"
    return Job(name=name, outputs=(out,), python=python,
               cli=("cpu_latency.py", "--dataset", dataset, "--device", device, "--threads", THREADS,
                    "--detectors", *detectors, "--out", str(out)))


_SIXTH_SENSE = LATENCY / f"sixth_sense_gpu_t{THREADS}.json"

JOBS = [
    _timed("frog", "cpu", "drow", "lfe_peaks", "lfe_ppn", "drspaam_stream"),
    _timed("drow", "cpu", "algorithmic", "lfe_peaks", "lfe_ppn", "drow", "drspaam_stream"),
    _timed("jrdb", "cpu", "drow", "drspaam_stream"),
    *(_timed(dataset, "gpu", "drow", "drspaam_stream", "drspaam") for dataset in ("frog", "drow", "jrdb")),
    *(_timed(dataset, "gpu", "lfe_peaks", "lfe_ppn", form="onnx", python=DIRECTML_PYTHON) for dataset in ("frog", "drow")),
    Job(name="latency_sixth_sense_gpu", outputs=(_SIXTH_SENSE,),
        cli=("sixth_sense_baseline.py", "--device", "cuda", "--latency", "2000", "--threads", THREADS,
             "--out", str(_SIXTH_SENSE))),
    *(_timed(dataset, "cpu", "drspaam", form="windowed") for dataset in ("frog", "drow", "jrdb")),
]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
