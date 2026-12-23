#!/usr/bin/env python3
"""Phase 4: the frozen architecture at its final seeds, then every reading asked for (designed 2026-11-25).

**Seeds**: FROG 3, DROW 5, JRDB 3 (decided 2026-11-26), Sixth-Sense 3 (decided 2026-11-27). Seed 0 of FROG, DROW and
Sixth-Sense is the run already on file, so this trains FROG seeds 1-2, DROW 1-4 and Sixth-Sense 1-2, each its dataset's
seed-0 run in everything but the seed. JRDB's recipe gained circular padding (decided 2026-11-26), so all three of its
seeds are trained, seed 0's stage 2 being the circular screen's own run:

- **FROG**: the frozen stage 2 (its three seeds exist), two fold networks by recording, the featureless out-of-fold
  memory at 64 slots.
- **DROW**: the combined stage 2 (transplant, beam roll, densified bursts), two fold networks by day, val choosing each
  one's weights, the featureless out-of-fold memory at 64 slots, **without** the 45-epoch floor, which changed nothing on
  DROW (decided 2026-11-25). With `DROW_INCLUSIVE` every seed is stamped with seed 0's per-class radii and trained inclusive.
- **JRDB**: the per-beam stage 2 with the synthetic room and circular padding, two fold networks by index, the featureless
  out-of-fold memory at 64 slots with the 45-epoch floor. With `JRDB_DECODE` every seed is stamped with seed 0's merge radius.
- **Sixth-Sense**: JRDB's recipe on the camera's 64-ray crop, at the fused scan's 10 m, without the wrap, which an open
  arc cannot take. Each seed is read as seed 0 was (`queue_sixth_sense.py`): calibrated on val, its stage 2 stamped to
  wrap round the circle, scored on the crop and on the wrapped circle, whole and by stage 2, and the wrapped circle
  scored inside the camera's window as well (`sixth_sense_window.py`), the view their released model is read in.

**Second partitions, one seed each**: FROG `balanced` and DROW `geometry-balanced` under the same recipes, densified
bursts included (`geometry-balanced-densified`), and with the same readings as `official` (decided 2026-11-25).

**Readings, on every final memory, both partitions alike**: the score calibration fitted on val (`calibrate_rescore.py
--write`), FROG's phantoms per person-free frame (`empty_scene.py`; `official` on `transferred`'s person-free frames,
`balanced` on its own test's), one scoring pass by the current code (person AP at 0.5 and 0.3 m, peak F1, EER,
DROW's other classes), and last, alone on the host, the matched latency sweep on the CPU and then the GPU: every
memory, `ROUNDS` interleaved rounds, 2,000 consecutive test scans at batch 1, Sixth-Sense's on the wrapped circle and
each CPU round also timing Sixth-Sense's released model beside it. Before it, the identity gallery replayed on every
JRDB memory (`identity_replay.py`), added 2026-11-27. The latency sweep reads test scans, which no DROW
partition changes the sensor of, so it times DROW on `--dataset drow` alone.

    python queue_phase4.py --list
    python queue_phase4.py

Launch detached through the Task Scheduler, behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Tuple

from queue_combined_drow import DENSIFIED, LEVERS, NAME as DROW_NAME
from queue_freeze import ADOPTED, STAGE2_DIRS as FROG_STAGE2_DIRS
from queue_jrdb import BEST, FROZEN as JRDB_FROZEN, JRDB, LIMIT, RECIPE as JRDB_RECIPE
from queue_phase2 import ENCLOSED
from queue_position_norm_k5 import FROZEN as DROW_FROZEN, VAL_CHOSEN, val_chosen
from queue_pre_phase3 import drow_stage2
from queue_stage2_screens import FLAKY_GPU_TEST
from run_queue import CHECKPOINTS, REPO, Job, main

#: The two settings the last checks decide (2026-11-25): JRDB's merge radius if its end-to-end check adopts one, and
#: whether DROW's memory is inclusive. Empty and False are the defaults the checks fall back to on a tie.
JRDB_DECODE: Tuple[str, ...] = ()
DROW_INCLUSIVE = False
DROW_DECODE = ("0.5", "1.0", "1.2")         # DROW's per-class radii, chosen on seed 0's val; the inclusive memory reads them

SEEDS: Dict[str, Tuple[int, ...]] = {"frog": (1, 2), "drow": (1, 2, 3, 4), "jrdb": (0, 1, 2), "sixth-sense": (1, 2)}
#: Full-circle scans read as a circle: adopted for JRDB, the one full circle trained on (decided 2026-11-26).
JRDB_CIRCULAR = ("--circular",)
JRDB_NAME = "jrdb_field_k5_enclose_circular"
ROUNDS = 3
AVERAGED = "step2_calibration.averaged.pth"
SLOTS = ("--slots", "64")
FEATURELESS = ("--no-candidate-features",)
FLOOR = ("--min-epochs", "45")
FROG_STAGE2 = ("--checkpoint-every", "0.25", "--no-aggregator", "--label-sigma-m", "0.3")
RESULTS = REPO / "results"
#: The full suite but the one GPU test that segfaults on a busy device, as every queue since the screens deselects it
#: (`queue_stage2_screens.FLAKY_GPU_TEST`): a gate that failed on it would stop the whole phase before its first job.
GATE = Job(name="gate", cli=("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "--deselect", FLAKY_GPU_TEST), cwd=REPO)


def _tag(values: Tuple[str, ...], cross: str = "0") -> str:
    """The suffix `stamp_decode` gives a copy stamped with `values` (`DecodeSettings.tag`)."""
    return "merge-" + "-".join(f"{float(v):g}" for v in values) + f"-x{float(cross):g}"


def stamped(path: Path, values: Tuple[str, ...]) -> Path:
    return path.with_name(f"{path.stem}.{_tag(values)}.pth") if values else path


def stamp(name: str, full: Path, folds: List[Path], values: Tuple[str, ...], needs: tuple) -> Job:
    """Seed 0's chosen decode stamped onto another seed's full and fold networks (`merge_radius_sweep.py --apply`)."""
    return Job(name=name, outputs=tuple(stamped(p, values) for p in [full, *folds]), needs=needs,
               cli=("merge_radius_sweep.py", "--stage2", str(full), "--stamp", *map(str, folds), "--apply", *values,
                    "--out", str(RESULTS / f"{name}.json")))


def stage3(name: str, stage2: Path, folds: List[Path], *flags: str, seed: int, needs: tuple) -> Job:
    out = CHECKPOINTS / name
    return Job(name=name, outputs=(out / "step3a_results.json",), needs=needs,
               cli=("train_takheliped.py", "step3a", *flags, "--stage2", str(stage2), "--fold-stage2", *map(str, folds),
                    *FEATURELESS, *SLOTS, "--seed", str(seed), "--out-dir", str(out), "--resume"))


# ---- FROG: the frozen stage 2's seeds exist; each seed trains its two fold networks and its memory
def frog_stage3_name(seed: int) -> str:
    return f"frog_freeze_rec_oof_nofeat_slots64_stage3_s{seed}"


def frog(seed: int, mode: str = "official", stage2_dir: str = "", prefix: str = "frog_freeze_rec") -> Tuple[List[Job], Job]:
    folds = [CHECKPOINTS / f"{prefix}{k}_s{seed}" for k in range(2)]
    partition = ("--frog-mode", mode) if mode != "official" else ()
    jobs = [Job(name=run.name, outputs=(run / "step2_results.json",),
                cli=("train_takheliped.py", "step2", *partition, *FROG_STAGE2, "--fold", str(k), "--folds", "2", "--fold-by", "recording",
                     "--seed", str(seed), "--out-dir", str(run), "--resume")) for k, run in enumerate(folds)]
    jobs += [Job(name=f"{run.name}_avg", outputs=(run / AVERAGED,), needs=(run.name,),
                 cli=("average_checkpoints.py", str(run), *partition)) for run in folds]
    name = frog_stage3_name(seed) if mode == "official" else f"frog_{mode}_rec_oof_nofeat_slots64_stage3_s{seed}"
    memory = stage3(name, CHECKPOINTS / (stage2_dir or FROG_STAGE2_DIRS[seed]) / AVERAGED, [run / AVERAGED for run in folds],
                    *partition, *ADOPTED, seed=seed, needs=tuple(f"{run.name}_avg" for run in folds))
    return jobs, memory


# ---- DROW: each seed trains the combined stage 2 and its two day folds, val choosing each one's weights
def drow_stage3_name(seed: int) -> str:
    return f"{DROW_NAME}_{_tag(DROW_DECODE)}_day_oof_inclusive_slots64_stage3_s{seed}" if DROW_INCLUSIVE \
        else f"{DROW_NAME}_day_oof_nofeat_slots64_stage3_s{seed}"


def drow(seed: int) -> Tuple[List[Job], Job]:
    full, folds = CHECKPOINTS / f"{DROW_NAME}_s{seed}", [CHECKPOINTS / f"{DROW_NAME}_day{k}_s{seed}" for k in range(2)]
    jobs = [drow_stage2(DROW_NAME, *LEVERS, seed=seed),
            *(drow_stage2(f"{DROW_NAME}_day{k}", *LEVERS, "--fold", str(k), "--folds", "2", "--fold-by", "day", seed=seed) for k in range(2))]
    jobs += [val_chosen(run, "--dataset", "drow", *DENSIFIED, needs=(run.name,)) for run in (full, *folds)]
    chosen = tuple(f"{run.name}_val_chosen" for run in (full, *folds))
    values = DROW_DECODE if DROW_INCLUSIVE else ()
    if values:
        jobs.append(stamp(f"{DROW_NAME}_s{seed}_stamp", full / VAL_CHOSEN, [run / VAL_CHOSEN for run in folds], values, chosen))
        chosen = (f"{DROW_NAME}_s{seed}_stamp",)
    memory = stage3(drow_stage3_name(seed), stamped(full / VAL_CHOSEN, values), [stamped(run / VAL_CHOSEN, values) for run in folds],
                    "--dataset", "drow", *DROW_FROZEN, *(("--inclusive",) if DROW_INCLUSIVE else ()), *DENSIFIED, seed=seed, needs=chosen)
    return jobs, memory


# ---- JRDB: each seed trains its stage 2 and two fold networks, val-best weights
def jrdb_stage3_name(seed: int, name: str = JRDB_NAME) -> str:
    merge = f"_{_tag(JRDB_DECODE)}" if JRDB_DECODE else ""
    return f"{name}{merge}_oof_nofeat_long_slots64_stage3_s{seed}"


def jrdb(seed: int, name: str = JRDB_NAME, flags: Tuple[str, ...] = JRDB) -> Tuple[List[Job], Job]:
    """One seed's stage 2, its two fold networks and its memory; `name` and `flags` give another partition its own runs."""
    full, folds = CHECKPOINTS / f"{name}_s{seed}", [CHECKPOINTS / f"{name}_fold{k}_s{seed}" for k in range(2)]
    jobs = [Job(name=run.name, outputs=(run / "step2_results.json",),
                cli=("train_takheliped.py", "step2", *flags, *LIMIT, *JRDB_RECIPE, *ENCLOSED, *JRDB_CIRCULAR, *fold, "--seed", str(seed),
                     "--out-dir", str(run), "--resume"))
            for run, fold in [(full, ()), *((run, ("--fold", str(k), "--folds", "2")) for k, run in enumerate(folds))]]
    trained = tuple(run.name for run in (full, *folds))
    if JRDB_DECODE:
        jobs.append(stamp(f"{name}_s{seed}_stamp", full / BEST, [run / BEST for run in folds], JRDB_DECODE, trained))
        trained = (f"{name}_s{seed}_stamp",)
    memory = stage3(jrdb_stage3_name(seed, name), stamped(full / BEST, JRDB_DECODE), [stamped(run / BEST, JRDB_DECODE) for run in folds],
                    *flags, *FLOOR, *JRDB_FROZEN, "--chunk-s", "10", seed=seed, needs=trained)
    return jobs, memory


# ---- Sixth-Sense: JRDB's recipe on the camera's crop, read on the crop and round the wrapped circle (decided 2026-11-27)
SIXTH_SENSE_NAME = "sixth_sense_field_k5_enclose"
SIXTH_SENSE = ("--dataset", "sixth-sense")
SIXTH_SENSE_CIRCLE = ("--dataset", "sixth-sense-circle")
#: JRDB's stage-2 recipe (`queue_jrdb.RECIPE`) with the fused scan's own 10 m in place of JRDB's 25 m.
SIXTH_SENSE_RECIPE = ("--max-range-m", "10", "--checkpoint-every", "0.25", "--no-aggregator", "--label-sigma-m", "0.3",
                      "--label-radius", "0.4")
#: The crop-trained stage 2 stamped to wrap round the full circle (`stamp_circular.py`).
WRAPPED = "step2_calibration.best.circular.pth"


def sixth_sense_stage3_name(seed: int, name: str = SIXTH_SENSE_NAME) -> str:
    return f"{name}_oof_nofeat_long_slots64_stage3_s{seed}"


def _sixth_sense_runs(seed: int, name: str = SIXTH_SENSE_NAME) -> Tuple[Path, List[Path]]:
    return CHECKPOINTS / f"{name}_s{seed}", [CHECKPOINTS / f"{name}_fold{k}_s{seed}" for k in range(2)]


def sixth_sense(seed: int, name: str = SIXTH_SENSE_NAME, plug_ins: Tuple[str, ...] = ENCLOSED,
                flags: Tuple[str, ...] = SIXTH_SENSE) -> Tuple[List[Job], Job]:
    """One seed's stage 2, its two fold networks and its memory. `name` and `plug_ins` give another stage-2 recipe its
    own runs: the frozen FROG stage 2 is `plug_ins=()`; `flags` reads another view of the crop, the one-sided one."""
    full, folds = _sixth_sense_runs(seed, name)
    jobs = [Job(name=run.name, outputs=(run / "step2_results.json",),
                cli=("train_takheliped.py", "step2", *flags, *SIXTH_SENSE_RECIPE, *plug_ins, *fold, "--seed", str(seed),
                     "--out-dir", str(run), "--resume"))
            for run, fold in [(full, ()), *((run, ("--fold", str(k), "--folds", "2")) for k, run in enumerate(folds))]]
    memory = stage3(sixth_sense_stage3_name(seed, name), full / BEST, [run / BEST for run in folds], *flags, *FLOOR, *JRDB_FROZEN,
                    "--chunk-s", "10", seed=seed, needs=tuple(run.name for run in (full, *folds)))
    return jobs, memory


def sixth_sense_score(seed: int, view: str, flags: Tuple[str, ...], memory: bool, stage2: Path, needs: tuple,
                      name: str = SIXTH_SENSE_NAME, tag: str = "") -> Job:
    """One seed's test scored on one view, by the whole detector or by stage 2 alone. Seed 0's files keep the names
    `queue_sixth_sense.py` gave them before phase 4; `tag` names another recipe's files."""
    what, suffix = "whole" if memory else "stage2", "" if seed == 0 else f"_s{seed}"
    out = RESULTS / f"sixth_sense_{tag}score_{view}_{what}{suffix}.json"
    return Job(name=f"sixth_sense_{tag}score_{view}_{what}{suffix}", outputs=(out,), needs=needs,
               cli=("train_takheliped.py", "score", *flags, "--stage2", str(stage2),
                    *(("--memory", str(memory_of(sixth_sense_stage3_name(seed, name)))) if memory else ()),
                    "--test-strides", "1", "5", "--out", str(out)))


def sixth_sense_readings(seed: int, trained: bool = True, name: str = SIXTH_SENSE_NAME, tag: str = "",
                         flags: Tuple[str, ...] = SIXTH_SENSE, circle: Tuple[str, ...] = SIXTH_SENSE_CIRCLE) -> Tuple[Job, Job, List[Job], Job]:
    """One seed's calibration, its wrap stamp, its four scores (crop and wrapped circle, whole and stage 2) and its window
    reading. `trained` says whether this queue trains the seed, which is what the first two wait on; `name` and `tag`
    read another recipe's runs into files of its own."""
    run = name
    full, _ = _sixth_sense_runs(seed, run)
    name = sixth_sense_stage3_name(seed, run)
    calibration = Job(name=f"{name}_calibrated", outputs=(RESULTS / f"sixth_sense_calibration_{name}.json",),
                      needs=(name,) if trained else (),
                      cli=("calibrate_rescore.py", "--memory", str(memory_of(name)), "--stage2", str(full / BEST),
                           "--out", str(RESULTS / f"sixth_sense_calibration_{name}.json"), "--write"))
    stamp_job = Job(name=f"{full.name}_circular", outputs=(full / WRAPPED,), needs=(full.name,) if trained else (),
                    cli=("stamp_circular.py", str(full / BEST)))
    both = (calibration.name, stamp_job.name)
    scores = [sixth_sense_score(seed, "crop", flags, memory, full / BEST, (calibration.name,), run, tag) for memory in (True, False)] + \
             [sixth_sense_score(seed, "circle_wrapped", circle, memory, full / WRAPPED, both, run, tag) for memory in (True, False)]
    out = RESULTS / f"sixth_sense_{tag}window_s{seed}.json"
    window = Job(name=f"sixth_sense_{tag}window_s{seed}", outputs=(out,), needs=both,
                 cli=("sixth_sense_window.py", "--stage2", str(full / WRAPPED), "--memory", str(memory_of(name)), "--out", str(out)))
    return calibration, stamp_job, scores, window


# ---- the second partitions, one seed each
BALANCED_FROG = "frog_balanced_rec_oof_nofeat_slots64_stage3_s0"
BALANCED_DROW = f"{DROW_NAME}_gb_day_oof_nofeat_slots64_stage3_s0"
GB = ("--frog-mode", "geometry-balanced-densified")
GB_LEVERS = ("--enclose", "0", "--transplant", "0.5", "--roll-deg", "30", *GB)


def drow_geometry_balanced() -> Tuple[List[Job], Job]:
    name = f"{DROW_NAME}_gb"
    full, folds = CHECKPOINTS / f"{name}_s0", [CHECKPOINTS / f"{name}_day{k}_s0" for k in range(2)]
    jobs = [drow_stage2(name, *GB_LEVERS, seed=0),
            *(drow_stage2(f"{name}_day{k}", *GB_LEVERS, "--fold", str(k), "--folds", "2", "--fold-by", "day", seed=0) for k in range(2))]
    jobs += [val_chosen(run, "--dataset", "drow", *GB, needs=(run.name,)) for run in (full, *folds)]
    memory = stage3(BALANCED_DROW, full / VAL_CHOSEN, [run / VAL_CHOSEN for run in folds], "--dataset", "drow", *DROW_FROZEN,
                    *GB, seed=0, needs=tuple(f"{run.name}_val_chosen" for run in (full, *folds)))
    return jobs, memory


# ---- every final memory: (name, its stage 2, dataset flags) -- seed 0 from the runs on file
def finals(trained: Dict[str, List[Job]]) -> List[Tuple[str, Path, Tuple[str, ...]]]:
    frog0, drow0 = frog_stage3_name(0), "drow_softmax_k5_transplant_roll30_densified_day_oof_nofeat_slots64_long_stage3_s0"
    if DROW_INCLUSIVE:
        drow0 = f"{DROW_NAME}_{_tag(DROW_DECODE)}_day_oof_inclusive_slots64_long_stage3_s0"
    # JRDB's seed 0 is among the runs trained here (circular padding), so it comes in with them below.
    rows = [(frog0, CHECKPOINTS / FROG_STAGE2_DIRS[0] / AVERAGED, ()),
            (drow0, stamped(CHECKPOINTS / f"{DROW_NAME}_s0" / VAL_CHOSEN, DROW_DECODE if DROW_INCLUSIVE else ()), ("--dataset", "drow", *DENSIFIED))]
    for dataset, flags in (("frog", ()), ("drow", ("--dataset", "drow", *DENSIFIED)), ("jrdb", JRDB)):
        rows += [(j.name, Path(j.cli[j.cli.index("--stage2") + 1]), flags) for j in trained[dataset]]
    return rows


TRAINING: List[Job] = []
MEMORIES: Dict[str, List[Job]] = {"frog": [], "drow": [], "jrdb": [], "sixth-sense": []}
for dataset, build in (("frog", frog), ("drow", drow), ("jrdb", jrdb), ("sixth-sense", sixth_sense)):
    for s in SEEDS[dataset]:
        jobs, memory = build(s)
        TRAINING += [*jobs, memory]
        MEMORIES[dataset].append(memory)
_balanced_frog_jobs, _balanced_frog = frog(0, "balanced", "balanced_stage2_s0", "frog_balanced_rec")
_gb_jobs, _gb = drow_geometry_balanced()
TRAINING += [*_balanced_frog_jobs, _balanced_frog, *_gb_jobs, _gb]

FINALS = finals(MEMORIES)
SECOND = [(_balanced_frog.name, CHECKPOINTS / "balanced_stage2_s0" / AVERAGED, ("--frog-mode", "balanced")),
          (_gb.name, CHECKPOINTS / f"{DROW_NAME}_gb_s0" / VAL_CHOSEN, ("--dataset", "drow", *GB))]
#: Every memory the readings cover, both partitions alike (decided 2026-11-25).
READ = [*FINALS, *SECOND]
#: Where each FROG memory's phantoms are counted: `official`'s on `transferred`'s person-free frames, as the frozen
#: release was; `balanced`'s on its own test's.
PERSON_FREE = {(): (), ("--frog-mode", "balanced"): ("--frog-mode", "balanced", "--split", "test")}


def memory_of(name: str) -> Path:
    return CHECKPOINTS / name / "step3a_object_memory.best.pth"


def needs_of(name: str) -> tuple:
    return (name,) if any(j.name == name for j in TRAINING) else ()


#: The identity gallery, adopted 2026-11-27, on every JRDB memory: IDF1, ID switches and time on target for the memory
#: and for SORT, each with the gallery its own val chose (`identity_replay.py`), so IDF1 has a seed spread (decided 2026-11-27).
IDENTITY = [Job(name=f"{name}_identity", outputs=(RESULTS / f"phase4_identity_{name}.json",), needs=(f"{name}_calibrated",),
                cli=("identity_replay.py", *JRDB, "--stage2", str(stage2), "--memory", str(memory_of(name)),
                     "--out", str(RESULTS / f"phase4_identity_{name}.json")))
            for name, stage2, flags in READ if flags == JRDB]
#: Every Sixth-Sense seed read as seed 0 was: (calibration, wrap stamp, scores, window).
SIXTH_SENSE_READINGS = [sixth_sense_readings(s, trained=s in SEEDS["sixth-sense"]) for s in (0, *SEEDS["sixth-sense"])]
SIXTH_SENSE_JOBS = [job for calibration, stamp_job, scores, window in SIXTH_SENSE_READINGS
                    for job in (calibration, stamp_job, *scores, window)]
#: Sixth-Sense timed on the wrapped circle, the deployed view, beside every other memory.
TIMED = [*READ, *((sixth_sense_stage3_name(s), _sixth_sense_runs(s)[0] / WRAPPED, SIXTH_SENSE_CIRCLE) for s in (0, *SEEDS["sixth-sense"]))]


def timing_flags(flags: Tuple[str, ...]) -> Tuple[str, ...]:
    """The latency sweep's view of a dataset's flags: it reads test scans, and no DROW partition changes the sensor, so
    DROW is timed on `--dataset drow` alone; its `--frog-mode` takes FROG's partitions only."""
    return ("--dataset", "drow") if "drow" in flags else flags


CALIBRATION = [Job(name=f"{name}_calibrated", outputs=(RESULTS / f"phase4_calibration_{name}.json",), needs=needs_of(name),
                   cli=("calibrate_rescore.py", "--memory", str(memory_of(name)), "--stage2", str(stage2),
                        "--out", str(RESULTS / f"phase4_calibration_{name}.json"), "--write"))
               for name, stage2, _ in READ]
PHANTOMS = [Job(name=f"{name}_phantoms", outputs=(RESULTS / f"phase4_phantoms_{name}.json",), needs=(f"{name}_calibrated",),
                cli=("empty_scene.py", *PERSON_FREE[flags], "--stage2", str(stage2), "--memory", str(memory_of(name)),
                     "--out", str(RESULTS / f"phase4_phantoms_{name}.json")))
            for name, stage2, flags in READ if flags in PERSON_FREE]
SCORES = [Job(name=f"{name}_scored", outputs=(RESULTS / f"phase4_score_{name}.json",), needs=(f"{name}_calibrated",),
              cli=("train_takheliped.py", "score", *flags, "--stage2", str(stage2), "--memory", str(memory_of(name)),
                   "--test-strides", "1", "5", "--out", str(RESULTS / f"phase4_score_{name}.json")))
          for name, stage2, flags in READ]
#: Where each timing run writes: its own directory, since `latency` names the file after the device
#: (`latency_cpu_t4.json`, `latency_gpu.json`).
LATENCY_DIR = RESULTS / "phase4_latency"
LATENCY_FILE = {"cpu": "latency_cpu_t4.json", "auto": "latency_gpu.json"}


def latency(name: str, stage2: Path, flags: Tuple[str, ...], device: str, r: int) -> Job:
    return Job(name=f"{name}_latency_{device}_r{r}", outputs=(LATENCY_DIR / f"{name}_{device}_r{r}" / LATENCY_FILE[device],),
               cli=("tracking_baselines.py", "latency", *timing_flags(flags), "--stage2", str(stage2),
                    "--memory", str(memory_of(name)), "--device", device, *(("--threads", "4") if device == "cpu" else ()),
                    "--frames", "2000", "--out", str(LATENCY_DIR / f"{name}_{device}_r{r}")))


def released_latency(r: int) -> Job:
    """Sixth-Sense's released model on the CPU under the same protocol, once in every CPU round."""
    out = LATENCY_DIR / f"sixth_sense_released_cpu_r{r}" / LATENCY_FILE["cpu"]
    return Job(name=f"sixth_sense_released_latency_cpu_r{r}", outputs=(out,),
               cli=("sixth_sense_baseline.py", "--latency", "2000", "--threads", "4", "--out", str(out)))


LATENCY = [job for device in ("cpu", "auto") for r in range(1, ROUNDS + 1)
           for job in [*(latency(name, stage2, flags, device, r) for name, stage2, flags in TIMED),
                       *((released_latency(r),) if device == "cpu" else ())]]

#: DROW's per-class and "any object" readings of every stage 2, DROW3's way (decided 2026-11-26), at the radii seed 0's
#: val chose. Stage 2 alone: the frozen memory is person-only, so these are the numbers a per-class table can hold.
DROW_STAGE2S = [(f"{DROW_NAME}_s{s}", "official") for s in (0, *SEEDS["drow"])] + [(f"{DROW_NAME}_gb_s0", "geometry-balanced")]
CLASSES = [Job(name=f"{run}_classes", outputs=(RESULTS / f"phase4_classes_{run}.json",), needs=needs_of(f"{run}_val_chosen"),
               cli=("merge_radius_sweep.py", "--stage2", str(CHECKPOINTS / run / VAL_CHOSEN), "--dataset", "drow", "--frog-mode", mode,
                    "--score-at", *DROW_DECODE, "--out", str(RESULTS / f"phase4_classes_{run}.json")))
           for run, mode in DROW_STAGE2S]

#: The sweep waits on every other job, so it runs last and every memory it times exists. The runner orders by
#: dependency, not by declaration: a sweep that declared no needs ran first (2026-11-30), before most memories were
#: trained. A job that fails anywhere therefore blocks the sweep until it is re-run.
BEFORE_SWEEP = [*TRAINING, *CALIBRATION, *PHANTOMS, *SCORES, *IDENTITY, *SIXTH_SENSE_JOBS, *CLASSES]
JOBS = [*BEFORE_SWEEP, *(replace(job, needs=tuple(j.name for j in BEFORE_SWEEP)) for job in LATENCY)]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
