#!/usr/bin/env python3
"""Sixth-Sense's network trained on DROW, JRDB and FROG by its authors' own `train.py`, one seed each (decided
2026-12-14): the row's three cells no figure fills.

Per dataset, as `sixth_sense_retrain.py` describes: its official splits written in their HDF5 layout, their script
trained on them as released (10 epochs, batch 64, Adam at 1e-3, no orientation term), and the lowest-validation-loss
weights scored on the dataset's test split at 0.5 m. The runner takes each step for all three before the next, FROG
last in each: its train split alone is 4.7 GB written.

    python queue_sixth_sense_model.py --list
    python queue_sixth_sense_model.py

Every job carries an estimate, unmeasured until the first run: the resource guard stops one past 1.5x it and starts
none that would end past the hard stop. Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as
`memory/long-running-tasks.md` shows.
"""
from queue_drow_validation import RESULTS
from queue_phase4 import GATE
from run_queue import HARD_STOP, REPO, Guard, Job, main

GUARD = Guard(hard_stop=HARD_STOP)
#: `sixth_sense_retrain`'s paths, named here since importing it pulls in torch, which a queue must not hold for the
#: whole chain (`tests/test_queue_imports.py`); the queue's test checks the two agree.
DATA = REPO / "library" / "takheliped" / "include" / "sixth_sense_upstream" / "hdf5"
RUNS = REPO / "checkpoints_sixth_sense"
DONE = "trained.json"


def files(dataset: str) -> dict:
    return {split: DATA / dataset / f"{dataset}_{split}.h5" for split in ("train", "val", "test")}


#: Hours each step is given, by dataset: writing (FROG's 108k training scans), training their small network, scoring.
ESTIMATES = {"drow": (0.5, 1.0, 0.5), "jrdb": (0.5, 1.0, 0.5), "frog": (1.5, 3.0, 1.0)}


def _chain(dataset: str) -> list:
    export_h, train_h, score_h = ESTIMATES[dataset]
    name = f"sixth_sense_model_{dataset}"
    out = RESULTS / f"{name}_test.json"
    return [Job(name=f"{name}_export", outputs=tuple(files(dataset).values()), estimate_h=export_h,
                cli=("sixth_sense_retrain.py", "export", "--dataset", dataset)),
            Job(name=name, outputs=(RUNS / name / DONE,), needs=(f"{name}_export",), estimate_h=train_h,
                cli=("sixth_sense_retrain.py", "train", "--dataset", dataset)),
            Job(name=f"{name}_test", outputs=(out,), needs=(name,), estimate_h=score_h,
                cli=("sixth_sense_retrain.py", "score", "--dataset", dataset, "--out", str(out)))]


JOBS = [job for dataset in ESTIMATES for job in _chain(dataset)]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE, guard=GUARD))
