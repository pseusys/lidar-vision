#!/usr/bin/env python3
"""Does Sixth-Sense's one-sided gain follow the scan's flicker? One job, no training (decided 2026-11-29: experiment b).

`sixth_sense_flicker.py` on the adopted detector as its 67.94% headline reads it: the wrapped stage 2 and the memory,
round the full circle -- raw, one-sided and flicker-gated, whole and sector by sector of bearing.

    python queue_flicker.py --list
    python queue_flicker.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from queue_near_range import DIAGNOSIS
from queue_phase4 import RESULTS
from queue_stage2_screens import SCREENS_GATE
from run_queue import Job, main

SIXTH = next(j for j in DIAGNOSIS if j.name == "near_range_sixth_sense_whole")
OUT = RESULTS / "sixth_sense_flicker.json"
JOBS = [Job(name="sixth_sense_flicker", outputs=(OUT,),
            cli=("sixth_sense_flicker.py", "--stage2", SIXTH.cli[SIXTH.cli.index("--stage2") + 1],
                 "--memory", SIXTH.cli[SIXTH.cli.index("--memory") + 1], "--out", str(OUT)))]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
