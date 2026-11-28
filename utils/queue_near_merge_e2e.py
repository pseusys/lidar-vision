#!/usr/bin/env python3
"""The near-range merge end to end, wherever val chose it (`queue_near_merge.py`'s second half).

Read at launch from the sweeps' results, so it runs after them:

- **JRDB, where val moved**: the 77.32% memory read on its stage 2's stamped candidates, without a retrain, as a first
  look; then that memory retrained once on the stamped stage 2 and fold networks, everything else its own command (the
  agreed rule for a decode chosen on val); then the retrain read. Each band by band.
- **DROW, where val moved**: its memory read on stamped candidates alone. DROW's near band has no over-report to
  remove, so this is the check that the merge costs nothing there, not a candidate for a retrain.
- Where val kept the default, or a sweep has not run, nothing.

    python queue_near_merge_e2e.py --list
    python queue_near_merge_e2e.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
import json
from pathlib import Path
from typing import List

from queue_combined_drow import COMBINED, DENSIFIED
from queue_jrdb import BEST, JRDB
from queue_near_range import score
from queue_out_of_fold import FULL
from queue_phase2 import FOLD_RUNS
from queue_phase4 import RESULTS, memory_of
from queue_position_norm_k5 import VAL_CHOSEN
from queue_slots64 import JRDB as JRDB_REFERENCE
from queue_stage2_screens import SCREENS_GATE
from run_queue import CHECKPOINTS, Job, main

DROW_MEMORY = memory_of("drow_softmax_k5_transplant_roll30_densified_day_oof_nofeat_slots64_long_stage3_s0")


def stamped(path: Path, tag: str) -> Path:
    """The copy `merge_radius_sweep.py --stamp` wrote beside `path` (`stamp_decode`)."""
    return path.with_name(f"{path.stem}.{tag}.pth")


def chosen_tag(results: Path, name: str):
    """The decode `name`'s sweep chose on val, or None where it kept the default or has not run."""
    path = results / f"{name}.json"
    if not path.exists():
        return None
    chosen = json.loads(path.read_text(encoding="utf-8")).get("chosen", {})
    return None if chosen.get("default", True) else chosen["tag"]


def retrained(tag: str) -> Job:
    """JRDB's reference memory's own command on the stamped stage 2 and folds, in its own directory."""
    name = f"jrdb_field_k5_enclose_{tag}_oof_nofeat_long_slots64_stage3_s0"
    out = CHECKPOINTS / name
    cli = list(JRDB_REFERENCE.cli)
    cli[cli.index("--stage2") + 1] = str(stamped(FULL, tag))
    i = cli.index("--fold-stage2")
    cli[i + 1:i + 1 + len(FOLD_RUNS)] = [str(stamped(run / BEST, tag)) for run in FOLD_RUNS]
    cli[cli.index("--out-dir") + 1] = str(out)
    return Job(name=name, outputs=(out / "step3a_results.json",), cli=tuple(cli))


def jobs(results: Path = RESULTS) -> List[Job]:
    out = []
    tag = chosen_tag(results, "near_merge_jrdb")
    if tag:
        retrain = retrained(tag)
        out += [score("jrdb_near_merge_whole", JRDB, stamped(FULL, tag), memory_of(JRDB_REFERENCE.name)),
                retrain,
                score("jrdb_near_merge_retrained", JRDB, stamped(FULL, tag), memory_of(retrain.name), needs=(retrain.name,))]
    tag = chosen_tag(results, "near_merge_drow")
    if tag:
        out.append(score("drow_near_merge_whole", ("--dataset", "drow", *DENSIFIED), stamped(COMBINED / VAL_CHOSEN, tag), DROW_MEMORY))
    return out


JOBS = jobs()


if __name__ == "__main__":
    if not JOBS:
        print("val kept the default decode everywhere, or the sweeps have not run: nothing to read end to end", flush=True)
        raise SystemExit(0)
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
