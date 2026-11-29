#!/usr/bin/env python3
"""The end-to-end half of the two val choices, read at launch from `queue_val_choices.py`'s results.

- **The vote grid, where a dataset's val prefers it to `nms-mean`**: the decoder stamped on that dataset's stage 2 and
  fold networks (`merge_radius_sweep.py --apply --apply-decoder vote-grid`), its adopted memory read unretrained on the
  stamped candidates, then retrained once on them -- the agreed rule for a decode chosen on val -- and read again, band
  by band. Sixth-Sense is read on its wrapped full circle, as its headline is. These are evidence for the circumstance
  that decides the decoder, not per-dataset adoptions.
- **Sixth-Sense's one-sided scan, if its val agrees**: seed 0 retrained on the one-sided crop, stage 2, folds and
  memory, then read as the adopted recipe's seed 0 was, on the crop and round the wrapped circle, both one-sided.
- Where val did not move, nothing.

    python queue_val_choices_e2e.py --list
    python queue_val_choices_e2e.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
import json
from pathlib import Path
from typing import List, Optional

from queue_combined_drow import COMBINED, DENSIFIED, FOLDS
from queue_drow_full_recipe import JOBS as DROW_REFERENCE
from queue_jrdb import BEST, JRDB
from queue_out_of_fold import FULL as JRDB_FULL
from queue_phase2 import FOLD_RUNS
from queue_phase4 import RESULTS, SIXTH_SENSE_CIRCLE, memory_of, sixth_sense, sixth_sense_readings
from queue_position_norm_k5 import VAL_CHOSEN
from queue_sixth_sense import MEMORY as SIXTH_REFERENCE
from queue_slots64 import JRDB as JRDB_REFERENCE
from queue_stage2_screens import SCREENS_GATE
from run_queue import CHECKPOINTS, Job, main

GRID = "merge-0.5-x0-grid"
EDGES = ("--eval-range-edges", "1", "3", "10")
SIXTH_FULL = CHECKPOINTS / "sixth_sense_field_k5_enclose_s0"
SIXTH_FOLDS = [CHECKPOINTS / f"sixth_sense_field_k5_enclose_fold{k}_s0" for k in range(2)]
#: Per dataset: its full stage 2, its fold networks, the flags its scores read, and its adopted memory's job.
DATASETS = {"drow": (COMBINED / VAL_CHOSEN, [run / VAL_CHOSEN for run in FOLDS], ("--dataset", "drow", *DENSIFIED), DROW_REFERENCE[0]),
            "jrdb": (JRDB_FULL, [run / BEST for run in FOLD_RUNS], JRDB, JRDB_REFERENCE),
            "sixth_sense": (SIXTH_FULL / BEST, [run / BEST for run in SIXTH_FOLDS], SIXTH_SENSE_CIRCLE, SIXTH_REFERENCE)}
ONE_SIDED = "sixth_sense_one_sided_field_k5_enclose"


def stamped(path: Path, tag: str = GRID) -> Path:
    return path.with_name(f"{path.stem}.{tag}.pth")


def _val_ap(results: Path, name: str, decoder: str) -> Optional[float]:
    path = results / f"decoder_val_{name}.json"
    if not path.exists():
        return None
    runs = json.loads(path.read_text(encoding="utf-8"))["stage2"]
    return next(iter(runs.values()))["decoders"][decoder]["ap"]


def _memory_ap(path: Path) -> Optional[float]:
    if not path.exists():
        return None
    test = json.loads(path.read_text(encoding="utf-8"))["test"]
    return next(iter(test.values()))["memory"]["ap"]


def retrained(name: str, reference: Job, full: Path, folds: List[Path]) -> Job:
    """`reference`'s own command on the vote-grid copies of its stage 2 and folds, in a directory of its own."""
    out = CHECKPOINTS / f"{reference.name.replace('_stage3_s0', '')}_grid_stage3_s0"
    cli = list(reference.cli)
    cli[cli.index("--stage2") + 1] = str(stamped(full))
    i = cli.index("--fold-stage2")
    cli[i + 1:i + 1 + len(folds)] = [str(stamped(run)) for run in folds]
    cli[cli.index("--out-dir") + 1] = str(out)
    return Job(name=out.name, outputs=(out / "step3a_results.json",), needs=(f"decoder_grid_{name}_stamp",), cli=tuple(cli))


def score(name: str, flags: tuple, stage2: Path, memory: Path, needs: tuple) -> Job:
    out = RESULTS / f"{name}.json"
    return Job(name=name, outputs=(out,), needs=needs,
               cli=("train_takheliped.py", "score", *flags, "--stage2", str(stage2), "--memory", str(memory),
                    "--test-strides", "1", *EDGES, "--out", str(out)))


def grid_jobs(name: str) -> List[Job]:
    full, folds, flags, reference = DATASETS[name]
    stamp = Job(name=f"decoder_grid_{name}_stamp", outputs=(stamped(full),),
                cli=("merge_radius_sweep.py", "--stage2", str(full), "--stamp", *map(str, folds), "--apply", "0.5",
                     "--apply-decoder", "vote-grid", "--out", str(RESULTS / f"decoder_grid_{name}_stamp.json")))
    jobs, read_on, needs = [stamp], stamped(full), (stamp.name,)
    if name == "sixth_sense":           # its headline is the wrapped full circle: the grid copy, wrapped
        wrap = Job(name=f"decoder_grid_{name}_circular", outputs=(stamped(full).with_name(f"{stamped(full).stem}.circular.pth"),),
                   needs=(stamp.name,), cli=("stamp_circular.py", str(stamped(full))))
        jobs.append(wrap)
        read_on, needs = wrap.outputs[0], (wrap.name,)
    memory = retrained(name, reference, full, folds)
    jobs += [score(f"decoder_grid_{name}_whole", flags, read_on, memory_of(reference.name), needs), memory,
             score(f"decoder_grid_{name}_retrained", flags, read_on, memory_of(memory.name), (*needs, memory.name))]
    return jobs


def one_sided_jobs() -> List[Job]:
    flags, circle = ("--dataset", "sixth-sense-one-sided"), ("--dataset", "sixth-sense-circle-one-sided")
    stage2, memory = sixth_sense(0, ONE_SIDED, flags=flags)
    calibration, stamp, scores, _window = sixth_sense_readings(0, True, ONE_SIDED, "one_sided_", flags=flags, circle=circle)
    return [*stage2, memory, calibration, stamp, *scores]


def jobs(results: Path = RESULTS) -> List[Job]:
    out = []
    for name in DATASETS:
        grid, mean = _val_ap(results, name, "vote-grid"), _val_ap(results, name, "nms-mean")
        if grid is not None and mean is not None and grid > mean:
            out += grid_jobs(name)
    raw, one = _memory_ap(results / "sixth_sense_val_raw_whole.json"), _memory_ap(results / "sixth_sense_val_one_sided_whole.json")
    if raw is not None and one is not None and one > raw:
        out += one_sided_jobs()
    return out


JOBS = jobs()


if __name__ == "__main__":
    if not JOBS:
        print("val moved neither choice: nothing to read end to end", flush=True)
        raise SystemExit(0)
    raise SystemExit(main(JOBS, gate=SCREENS_GATE))
