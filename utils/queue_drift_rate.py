#!/usr/bin/env python3
"""Every odometry-drift reading re-made under the rate-true perturbation, one seed (decided 2026-11-28).

`perturb_poses` used to scale a fast wander by the elapsed time, so its frame-to-frame rate grew with the clock and a
sweep's severity followed the recordings' length; it now drifts at exactly the labelled rate at every elapsed time
(`tests/test_drift_rate.py`). So the readings made under the old model are made again, under new names, the old files
kept as the record of the defect:

1. the jittered-odometry screen's sweep -- DROW's and JRDB's adopted memories and their drift-trained twins at 0, 0.005,
   0.02, 0.05 and 0.1 m/s with 0.5 deg/s of heading (`queue_drift.py`'s); the twins were trained under the old model,
   which their results name, and are read rather than retrained, drift training being off (decided 2026-11-28);
2. FROG's adopted memory on the same sweep, the room frame's price on the dataset its claim was first made on;
3. October's room-frame memory and its jittered-odometry twin (`slot_experiments.py odometry`), whose curves put the
   room frame's crossover against the sensor frame's flat 82.57%, quoted in `docs/RESEARCH.md` -- if their checkpoints
   still load.

    python queue_drift_rate.py --list
    python queue_drift_rate.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_combined_drow import DENSIFIED
from queue_drift import DRIFTS_M_PER_S, DROW, DROW_CONTROL, HEADING_DEG_PER_S, JRDB, JRDB_CONTROL, JRDB_FLAGS, sweep
from queue_phase4 import AVERAGED, FROG_STAGE2_DIRS, RESULTS, frog_stage3_name, memory_of
from queue_stage2_screens import SCREENS_GATE
from run_queue import CHECKPOINTS, Job, main

TAG = "drift_rate"
OCTOBER_STAGE2 = CHECKPOINTS / "step2_static" / "step2_calibration.best.pth"
OCTOBER = {"a51_b0_short_s2": "the room frame E2 measured", "a51_s3_drift_s0": "its jittered-odometry twin"}


def frog_sweep() -> list:
    """FROG's adopted memory at every test drift, every fifth annotated frame as FROG is scored."""
    jobs = []
    for drift in DRIFTS_M_PER_S:
        name = f"frog_control_{TAG}_{drift:g}"
        out = RESULTS / f"{name}.json"
        jobs.append(Job(name=name, outputs=(out,),
                        cli=("train_takheliped.py", "score", "--stage2", str(CHECKPOINTS / FROG_STAGE2_DIRS[0] / AVERAGED),
                             "--memory", str(memory_of(frog_stage3_name(0))), "--test-strides", "5",
                             "--eval-drift-m-per-s", f"{drift:g}", "--eval-heading-deg-per-s", f"{HEADING_DEG_PER_S if drift else 0.0:g}",
                             "--out", str(out))))
    return jobs


def october() -> list:
    """October's two room-frame memories through `slot_experiments.py odometry`'s own sweep, the one E2 and S3 were read on."""
    jobs = []
    for run in OCTOBER:
        out = RESULTS / f"{run}_odometry_rate.json"
        jobs.append(Job(name=f"{run}_odometry_rate", outputs=(out,),
                        cli=("slot_experiments.py", "odometry", "--memory", str(CHECKPOINTS / run / "step3a_object_memory.best.pth"),
                             "--stage2", str(OCTOBER_STAGE2), "--out", str(out))))
    return jobs


JOBS = [DROW, JRDB,
        *sweep("drow", ("--dataset", "drow", *DENSIFIED), DROW_CONTROL[0], DROW, tag=TAG),
        *sweep("jrdb", JRDB_FLAGS, JRDB_CONTROL, JRDB, tag=TAG),
        *frog_sweep(), *october()]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
