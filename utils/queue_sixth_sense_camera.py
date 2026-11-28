#!/usr/bin/env python3
"""Sixth-Sense's head camera as a source of labels, and its fused scan through the scan checker (owner, 2026-11-28:
"let's run the experiments first and then make a decision based on data").

Online adaptation was rejected because the robot's own labels were all negatives; its reopen condition, a second sensor
that sees people, holds on Sixth-Sense, whose test recording carries the head camera's body tracker beside OptiTrack.
One seed, the adopted memory read on the full circle as its 67.94% is:

1. how far the tracker agrees with OptiTrack inside the camera's window (`sixth_sense_camera.py`) -- its misses would be
   taught as background, its false people as people;
2. the scan checker on the fused scan (`scan_anomalies.py --dataset sixth-sense`), the fine temporal convolution's
   reopen condition, read on the one dataset it had not been;
3. online adaptation (`place_adaptation.py`) on the two configurations JRDB's check found to help on correct labels --
   the memory's rescoring head under Adam at 1e-4 and stage 2's head under SGD at 1e-2 -- each on the camera's labels
   inside its window (`camera`) and on OptiTrack's cut to the same window (`oracle-window`, the bound), beside the
   frozen detector through the same path and the memory on the full-circle annotation.

    python queue_sixth_sense_camera.py --list
    python queue_sixth_sense_camera.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows;
the adaptation loads the split's scans, so with no training job alive.
"""
from queue_phase4 import RESULTS, WRAPPED, memory_of
from queue_stage2_screens import SCREENS_GATE
from run_queue import CHECKPOINTS, Job, main

MEMORY = memory_of("sixth_sense_field_k5_enclose_oof_nofeat_long_slots64_stage3_s0")
STAGE2 = CHECKPOINTS / "sixth_sense_field_k5_enclose_s0" / WRAPPED
ARMS = (("none", "static", ()),
        ("memory", "camera", ()), ("memory", "oracle-window", ()), ("memory", "oracle", ()),
        ("stage2", "camera", ("--optimizer", "sgd", "--lr", "0.01")), ("stage2", "oracle-window", ("--optimizer", "sgd", "--lr", "0.01")))


def arm(adapt: str, labels: str, step: tuple) -> Job:
    name = f"adapt_sixth_sense_{adapt}_{labels}_{'sgd0.01' if step else 'adam0.0001'}_s0"
    out = RESULTS / "adaptation" / f"{name}.json"
    return Job(name=name, outputs=(out,),
               cli=("place_adaptation.py", "--memory", str(MEMORY), "--dataset", "sixth-sense-circle", "--stage2", str(STAGE2),
                    "--adapt", adapt, *(("--labels", labels) if labels != "static" else ()), *step, "--out", str(out)))


AGREEMENT = RESULTS / "sixth_sense_camera_agreement.json"
SCANS = RESULTS / "scan_anomalies_sixth-sense.json"
JOBS = [Job(name="sixth_sense_camera_agreement", outputs=(AGREEMENT,), cli=("sixth_sense_camera.py", "--out", str(AGREEMENT))),
        Job(name="scan_anomalies_sixth_sense", outputs=(SCANS,), cli=("scan_anomalies.py", "--dataset", "sixth-sense", "--out", str(SCANS))),
        *(arm(*a) for a in ARMS)]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
