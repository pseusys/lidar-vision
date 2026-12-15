#!/usr/bin/env python3
"""TAKHeLiPeD's seeds on every sub-row of the comparison table (owner, 2026-12-10: "our model column should be filled
completely on every row and sub-row"; this queue's plan approved 2026-12-14).

Each sub-row so far is one seed, so it has no deviation to set beside its row's. Here each one gets three, every new
seed the run its sub-row's seed 0 was -- or the recipe its row settled on since -- in everything but the seed:

- **FROG `balanced`, seeds 1-2.** Only seed 0's full stage 2 exists (`queue_balanced.py`), so each seed trains its own
  first, FROG's adopted stage-2 recipe averaged on the partition's val. Then phase 4's two fold networks by recording and
  the featureless out-of-fold memory at 64 slots, with the partition (`queue_phase4.frog`), read as phase 4 read seed 0:
  calibrated on val, its phantoms counted on its own test's person-free frames, scored.
- **DROW `balanced` with the range paste, seeds 0-2.** All three are new, since seed 0's 75.91% is without the paste,
  DROW's drop-in since 2026-12-10. Each is seed 0's `balanced` run (`queue_drow_balanced.py`) with `--paste 0.5` on its
  three stage 2s: the full stage 2 and val's choice of its weights are the paste screen's (`queue_drow_paste.py`), on
  file for seed 0; the two day folds, val's choices, the memory, its calibration and score, and the per-class reading of
  the full stage 2.
- **Sixth-Sense `balanced` and `geometry-balanced`, seeds 0-2.** Phase 4's crop networks on the partition -- seed 0's on
  file -- each wrapped round the circle (`stamp_circular.py`), and the memory trained on the full circle as official's
  seeds were (`queue_sixth_sense_window_memory.py`), calibrated. Every reading is on the partition's `-stall-unscored`
  test, the one the owner chose for Sixth-Sense (2026-12-06), whole and by stage 2 alone: `balanced`, the main row's
  view, on the wrapped circle against OptiTrack; `geometry-balanced`, whose test is not all OptiTrack recordings,
  inside the camera's window against the head camera's tracker.

**No job times anything**: every speed in the table comes from one matched session on an idle host at the end of phase
5, which `speed_session.py` runs by hand (`memory/interpreting-evaluation.md`).

Every reading writes `results/sub_row_*.json`. Jobs whose outputs are on file -- seed 0's networks -- are skipped as done.

    python queue_sub_row_seeds.py --list
    python queue_sub_row_seeds.py

About 50 hours: FROG ~15, DROW ~23, Sixth-Sense ~12; about 25 GB of candidate caches. Launch detached through the Task
Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from pathlib import Path
from typing import Dict, List, Tuple

import queue_balanced
import queue_drow_balanced as drow_seed0
from queue_drow_paste import PASTE, screened
from queue_phase4 import (BEST, FLOOR, GATE, JRDB_FROZEN, RESULTS, SIXTH_SENSE, WRAPPED, _sixth_sense_runs, frog, memory_of,
                          sixth_sense, stage3)
from run_queue import CHECKPOINTS, Job, main

FROG_SEEDS = (1, 2)
DROW_SEEDS = (0, 1, 2)
SIXTH_SENSE_SEEDS = (0, 1, 2)
#: Each Sixth-Sense partition's run name and its reading: the view's file name, its dataset, and its test's stall variant.
SIXTH_SENSE_PARTITIONS: Dict[str, Tuple[str, str, str]] = {
    "balanced": ("sixth_sense_balanced_field_k5_enclose", "circle", "sixth-sense-circle"),
    "geometry-balanced": ("sixth_sense_geometry_field_k5_enclose", "window_tracker", "sixth-sense-window-tracker"),
}
STALL = "stall-unscored"
PREFIX = "sub_row_"


def _out(name: str) -> Path:
    return RESULTS / f"{PREFIX}{name}.json"


def calibrated(memory: str, stage2: Path) -> Job:
    out = _out(f"calibration_{memory}")
    return Job(name=f"{memory}_calibrated", outputs=(out,), needs=(memory,),
               cli=("calibrate_rescore.py", "--memory", str(memory_of(memory)), "--stage2", str(stage2), "--out", str(out), "--write"))


def scored(memory: str, stage2: Path, flags: Tuple[str, ...]) -> Job:
    out = _out(f"score_{memory}")
    return Job(name=f"{memory}_scored", outputs=(out,), needs=(f"{memory}_calibrated",),
               cli=("train_takheliped.py", "score", *flags, "--stage2", str(stage2), "--memory", str(memory_of(memory)),
                    "--test-strides", "1", "5", "--out", str(out)))


# ---- FROG `balanced`: each seed's own full stage 2 first, then phase 4's fold networks and memory
FROG_PARTITION = ("--frog-mode", "balanced")


def frog_seed(seed: int) -> List[Job]:
    full = CHECKPOINTS / f"balanced_stage2_s{seed}"
    train = Job(name=full.name, outputs=(full / "step2_results.json",),
                cli=("train_takheliped.py", "step2", *FROG_PARTITION, *queue_balanced.RECIPE, "--seed", str(seed),
                     "--out-dir", str(full), "--resume"))
    averaged = Job(name=f"{full.name}_avg", outputs=(full / queue_balanced.AVERAGED,), needs=(train.name,),
                   cli=("average_checkpoints.py", str(full), *FROG_PARTITION))
    folds, memory = frog(seed, "balanced", full.name, "frog_balanced_rec")
    memory = Job(name=memory.name, cli=memory.cli, outputs=memory.outputs, needs=(*memory.needs, averaged.name))
    stage2 = full / queue_balanced.AVERAGED
    phantoms_out = _out(f"phantoms_{memory.name}")
    phantoms = Job(name=f"{memory.name}_phantoms", outputs=(phantoms_out,), needs=(f"{memory.name}_calibrated",),
                   cli=("empty_scene.py", *FROG_PARTITION, "--split", "test", "--stage2", str(stage2),
                        "--memory", str(memory_of(memory.name)), "--out", str(phantoms_out)))
    return [train, averaged, *folds, memory, calibrated(memory.name, stage2), phantoms, scored(memory.name, stage2, FROG_PARTITION)]


# ---- DROW `balanced` with the range paste: seed 0's `balanced` run with `--paste 0.5` on its three stage 2s
DROW_NAME = f"{drow_seed0.NAME}_paste"


def drow_seed(seed: int) -> List[Job]:
    train, chosen, _ = screened("balanced", seed)
    full = CHECKPOINTS / f"{DROW_NAME}_s{seed}"
    folds = [drow_seed0.drow_stage2(f"{DROW_NAME}_day{k}", *drow_seed0.LEVERS, *PASTE, "--fold", str(k), "--folds", "2",
                                    "--fold-by", "day", seed=seed) for k in range(2)]
    fold_runs = [CHECKPOINTS / job.name for job in folds]
    fold_chosen = [drow_seed0.val_chosen(run, "--dataset", "drow", *drow_seed0.BAL, needs=(run.name,)) for run in fold_runs]
    memory = stage3(f"{DROW_NAME}_day_oof_nofeat_slots64_stage3_s{seed}", full / drow_seed0.VAL_CHOSEN,
                    [run / drow_seed0.VAL_CHOSEN for run in fold_runs], "--dataset", "drow", *drow_seed0.DROW_FROZEN, *drow_seed0.BAL,
                    seed=seed, needs=(chosen.name, *(j.name for j in fold_chosen)))
    classes_out = _out(f"classes_{full.name}")
    classes = Job(name=f"{full.name}_classes", outputs=(classes_out,), needs=(chosen.name,),
                  cli=("merge_radius_sweep.py", "--stage2", str(full / drow_seed0.VAL_CHOSEN), "--dataset", "drow",
                       "--frog-mode", "balanced", "--score-at", *drow_seed0.DROW_DECODE, "--out", str(classes_out)))
    return [train, chosen, *folds, *fold_chosen, memory, calibrated(memory.name, full / drow_seed0.VAL_CHOSEN),
            scored(memory.name, full / drow_seed0.VAL_CHOSEN, ("--dataset", "drow", *drow_seed0.BAL)), classes]


# ---- Sixth-Sense `balanced` and `geometry-balanced`: the crop networks wrapped, the memory trained on the full circle
def sixth_sense_seed(partition: str, seed: int) -> List[Job]:
    name, view, dataset = SIXTH_SENSE_PARTITIONS[partition]
    mode = ("--frog-mode", partition)
    networks, _ = sixth_sense(seed, name=name, flags=(*SIXTH_SENSE, *mode))
    full, folds = _sixth_sense_runs(seed, name)
    stamps = [Job(name=f"{run.name}_circular", outputs=(run / WRAPPED,), needs=(run.name,), cli=("stamp_circular.py", str(run / BEST)))
              for run in (full, *folds)]
    memory = stage3(f"{name}_window_oof_nofeat_long_slots64_stage3_s{seed}", full / WRAPPED, [run / WRAPPED for run in folds],
                    "--dataset", "sixth-sense-window", *mode, *FLOOR, *JRDB_FROZEN, "--chunk-s", "10", seed=seed,
                    needs=tuple(j.name for j in stamps))
    calibration = calibrated(memory.name, full / WRAPPED)

    def score(whole: bool) -> Job:
        job = f"{PREFIX}{name}_score_{view}_{'whole' if whole else 'stage2'}_s{seed}"
        return Job(name=job, outputs=(RESULTS / f"{job}.json",), needs=(calibration.name,) if whole else (stamps[0].name,),
                   cli=("train_takheliped.py", "score", "--dataset", dataset, "--frog-mode", f"{partition}-{STALL}",
                        "--stage2", str(full / WRAPPED), *(("--memory", str(memory_of(memory.name))) if whole else ()),
                        "--test-strides", "1", "5", "--out", str(RESULTS / f"{job}.json")))

    return [*networks, *stamps, memory, calibration, score(True), score(False)]


JOBS: List[Job] = [*(job for seed in FROG_SEEDS for job in frog_seed(seed)),
                   *(job for seed in DROW_SEEDS for job in drow_seed(seed)),
                   *(job for partition in SIXTH_SENSE_PARTITIONS for seed in SIXTH_SENSE_SEEDS for job in sixth_sense_seed(partition, seed))]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
