#!/usr/bin/env python3
"""DROW3, DR-SPAAM and LFE retrained on Sixth-Sense the way TAKHeLiPeD's memory is trained (decided 2026-12-19): "an
important thing for the fairness of our research"): the whole 360-ray circle as input and the loss inside the camera's
window alone, where the labels are, instead of the crop `queue_sixth_sense_third_party.py` trained them on. Each is read on
the test recording's full circle exactly as the crop-trained ones were, and the window-trained figures become the cells.

DROW3 and DR-SPAAM train on `train.py --dataset sixth-sense-window`, every other flag their DROW recipe's as before: fed the
window's 64 beams, DR-SPAAM 45 more either side for its attention over ten scans, each cutout and every scan of a history
read from the circle, the margin outside the loss. LFE trains on the circle turned onto its sector grid with its loss in
the 66-ray window (`lfe_on_drow.py export --dataset sixth-sense-window`, `lfe_upstream.py --window`).

    python queue_sixth_sense_window.py --list
    python queue_sixth_sense_window.py

27 h if every job ran to its estimate, ~20 h at the crop queue's measured pace; the guard stops a job past 1.5x its
estimate and starts none that would end past the hard stop. Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as
`memory/long-running-tasks.md` shows.
"""
from dataclasses import replace

import queue_drspaam_drow
from lfe_upstream import SIXTH_SENSE_CIRCLE_SCAN, SIXTH_SENSE_DATA, SIXTH_SENSE_WINDOW
from queue_drow_validation import DRSPAAM_RECIPE
from queue_lfe_drow import lfe_jobs
from queue_phase4 import GATE
from queue_sixth_sense_third_party import GUARD, _read, _trained
from run_queue import main

WINDOW = "sixth-sense-window"

#: The crop's DROW3 took 2 h 0 min on the same 64 beams a frame.
DROW3 = _trained("drow3_sixth_sense_window", DRSPAAM_RECIPE, 3, dataset=WINDOW)
#: The crop's DR-SPAAM took 5 h 4 min on 64 beams a frame; the window feeds it 154, so ~12 h.
DR_SPAAM = _trained("drspaam_sixth_sense_window", queue_drspaam_drow.RECIPE, 13, "--no-frame-cache", dataset=WINDOW)

#: Hours each step of LFE's chain is given, on the CPU: on the crop's 66 rays the segmentation head stopped at 24 epochs
#: in 7 minutes and PPN at 52 in 5; the circle is 360 rays, and either may run its 100 epochs.
LFE_HOURS = {"export": 0.25, "seg": 3.0, "ppn": 1.5, "seg_on_test": 0.25, "ppn_on_test": 0.5,
             "seg_test_scored": 0.25, "ppn_test_scored": 0.25}
LFE = [replace(job, estimate_h=LFE_HOURS[job.name.removeprefix(f"lfe_{WINDOW}_")])
       for job in lfe_jobs(WINDOW, SIXTH_SENSE_DATA, ("test",), scan=SIXTH_SENSE_CIRCLE_SCAN,
                           window=SIXTH_SENSE_WINDOW)]

JOBS = [*LFE, DROW3, _read(DROW3, "drow", "", 0.5),
        DR_SPAAM, _read(DR_SPAAM, "drspaam", "_windowed", 1.5, "--eval-time-frame", "10"),
        _read(DR_SPAAM, "drspaam", "_streaming", 3, "--eval-time-frame", "10", "--stream")]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE, guard=GUARD))
