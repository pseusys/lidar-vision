#!/usr/bin/env python3
"""The two checks before freezing (decided 2026-11-25), seed 0, each its reference plus one change.

1. **JRDB's merge radius end to end.** JRDB's val chose 0.7 m over the default 0.5 m (`merge_radius_sweep.py`), and its
   test tied at stage 2. The agreed method retrains stage 3 once wherever val moves: JRDB's 64-slot memory (77.32%),
   on copies of its stage 2 and fold networks stamped with that radius. On a tie, 0.5 m stays.
2. **DROW's inclusive memory.** DROW's full configuration (75.48%) with `--inclusive`, on copies stamped with DROW's
   per-class radii, whose person rows are the unstamped ones bit for bit. On a tie, the person-only memory stays. The
   45-epoch floor is kept from the reference so that the flag is the only difference.

    python queue_freeze_checks.py --list
    python queue_freeze_checks.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from pathlib import Path

from queue_combined_drow import COMBINED, DENSIFIED, FOLDS, NAME
from queue_jrdb import BEST
from queue_out_of_fold import FULL, NO_FEATURES, jrdb_stage3
from queue_phase2 import FOLD_RUNS
from queue_position_norm_k5 import VAL_CHOSEN
from queue_pre_phase3 import GATE, LONG, SEED, drow_stage3
from run_queue import main

JRDB_MERGE = "merge-0.7-x0"
DROW_MERGE = "merge-0.5-1-1.2-x0"
SLOTS = ("--slots", "64")
JRDB_CHECK = f"jrdb_field_k5_enclose_{JRDB_MERGE}_oof_nofeat_long_slots64_stage3_s{SEED}"
DROW_CHECK = f"{NAME}_{DROW_MERGE}_day_oof_inclusive_slots64_long_stage3_s{SEED}"


def stamped(path: Path, tag: str) -> Path:
    """The copy `merge_radius_sweep.py --stamp` wrote beside `path` (`stamp_decode`)."""
    return path.with_name(f"{path.stem}.{tag}.pth")


JOBS = [
    jrdb_stage3(JRDB_CHECK, stamped(FULL, JRDB_MERGE), "--fold-stage2", *(str(stamped(run / BEST, JRDB_MERGE)) for run in FOLD_RUNS),
                *NO_FEATURES, *LONG, *SLOTS),
    drow_stage3(DROW_CHECK, stamped(COMBINED / VAL_CHOSEN, DROW_MERGE),
                "--fold-stage2", *(str(stamped(run / VAL_CHOSEN, DROW_MERGE)) for run in FOLDS), *NO_FEATURES, "--inclusive",
                *DENSIFIED, *SLOTS, *LONG),
]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
