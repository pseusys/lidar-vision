#!/usr/bin/env python3
"""Why two third-party cells read below what they should, one control each, on the CPU (decided 2026-12-23).

**LFE on Sixth-Sense.** Trained on the full circle with its loss in the camera's window, LFE-Peaks reads 35.88% against
the crop-trained 78.33%, 33.83% against 78.65% outside the window, with 2-5 times the confident detections. The control
is the window run's chain on `sixth-sense-window-blanked`: the same training with every ray outside the window written
as no return (`lfe_on_drow.py`). Back near 78% says the circle's context collapses it; still collapsed says this
project's masked loss (`lfe_window.py`) does. The crop-trained and window-trained Peaks files are re-scored by window
into files of their own, so the control is read against the same split and no cell's file changes.

**DROW3 and DR-SPAAM on JRDB.** Retrained here by DR-SPAAM's recipes they read 71.71% and 70.91%, 11.2 and 14.0 pp under
Jia et al.'s 82.9% and 84.9%. The control is the authors' own networks behind those figures (`released_jrdb_weights.py`),
scored by the exact commands the retrains were: near their figures says the gap is the training, near the retrains'
says it is how this project reads or scores JRDB.

    python queue_third_party_gaps.py --list
    python queue_third_party_gaps.py

No time cap: only the memory and disk guard can stop a job. About 3 hours after the suite: the LFE chain ~1 h, DROW3's
pass ~26 min, DR-SPAAM's streaming pass ~70 min. Launch detached through the Task Scheduler, behind
`conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from lfe_upstream import SIXTH_SENSE_CIRCLE_SCAN, SIXTH_SENSE_DATA, SIXTH_SENSE_WINDOW, UPSTREAM
from queue_drspaam_jrdb import JOBS as DRSPAAM_JOBS
from queue_drspaam_jrdb import SCORED as DRSPAAM_SCORED
from queue_jrdb_cutout import RESULTS
from queue_jrdb_cutout import score as drow3_score
from queue_lfe_drow import lfe_jobs
from queue_phase4 import GATE
from run_queue import REPO, Guard, Job, main

GUARD = Guard()
BLANKED = "sixth-sense-window-blanked"
#: The two Peaks models the control is read against: each layout's name and its test file's stem.
RESCORED = {"sixth-sense": "LFE_seg_sixth-sense_test", "sixth-sense-window": "LFE_seg_sixth-sense-window_test"}
CONVERTED, DROW3, DRSPAAM = "released_jrdb_weights", "drow3_jrdb_released", "drspaam_jrdb_released_streaming"
#: Where `released_jrdb_weights.py` writes the authors' two JRDB networks as this project's checkpoints. Kept here, not
#: there: the launcher holds its imports for the whole chain, and that script imports torch (`test_queue_imports.py`).
RELEASED = {"drow3": REPO / "checkpoints_jrdb" / "released_drow3_jrdb.pth",
            "dr-spaam": REPO / "checkpoints_jrdb" / "released_drspaam_jrdb.pth"}


def _swapped(cli: tuple, **values) -> tuple:
    """`cli` with each `--flag`'s value replaced, the flag named with underscores."""
    cli = list(cli)
    for flag, value in values.items():
        cli[cli.index("--" + flag.replace("_", "-")) + 1] = str(value)
    return tuple(cli)


def _rescored(model: str, stem: str) -> Job:
    out = RESULTS / f"lfe_{model}_seg_test_by_window.json"
    return Job(name=f"{model}_by_window", outputs=(out,),
               cli=("lfe_on_drow.py", "score", str(UPSTREAM / model / f"{stem}.npz"), "--dataset", model, "--split", "test",
                    "--json", str(out)))


LFE = lfe_jobs(BLANKED, SIXTH_SENSE_DATA, ("test",), scan=SIXTH_SENSE_CIRCLE_SCAN, window=SIXTH_SENSE_WINDOW)
_drow3_out = RESULTS / "drow3_jrdb_released_test.json"
_drspaam_out = RESULTS / "drspaam_jrdb_released_test_streaming.json"
_drspaam_retrain = next(job for job in DRSPAAM_JOBS if job.name == DRSPAAM_SCORED)

JOBS = [*LFE, *(_rescored(model, stem) for model, stem in RESCORED.items()),
        Job(name=CONVERTED, outputs=tuple(RELEASED.values()), cli=("released_jrdb_weights.py",)),
        Job(name=DROW3, outputs=(_drow3_out,), needs=(CONVERTED,),
            cli=_swapped(drow3_score("test").cli, drow=RELEASED["drow3"], out=_drow3_out)),
        Job(name=DRSPAAM, outputs=(_drspaam_out,), needs=(CONVERTED,),
            cli=_swapped(_drspaam_retrain.cli, drspaam=RELEASED["dr-spaam"], out=_drspaam_out))]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE, guard=GUARD))
