#!/usr/bin/env python3
"""The per-beam norm at kernel 5: its two DROW follow-ups first, then FROG end to end (`TODO.md` rows 108-110).

Item 107 found the change -- ConvNeXt's per-beam norm in place of the scan-wide `GroupNorm`, kernel 5 in place of 7:
DROW stage 2 29.03 -> 41.79%, FROG stage 2 81.30 -> 79.80%. The owner agreed three readings of it (2026-11-12):

- **row 110**, `drow_balanced_k5`: two seeds on `geometry-balanced`, read against the cutout trained there, to split
  the remaining official gap into the train / test geometric asymmetry and the architecture's own share;
- **row 109**, `drow_multiclass_k5`: two seeds on official DROW with `--head multiclass --class-norm softmax`, for the
  look-alike part (a wheelchair or walker near nobody, 0.39-0.55 of the cutout's AP);
- **row 108**, FROG end to end: stage-2 seed 2 (seeds 0-1 are `frog_field_k5_s0` / `_s1`, the same recipe), each seed
  averaged over its val-chosen window, then stage 3 at the frozen recipe on each -- `a71_freeze_s0-2`'s pipeline with
  only stage 2's norm and kernel changed, read against their 86.29%.

The DROW pair runs first, so its two readings land within the hour; FROG's three stage-3 arms are about a GPU-day.
Row 109 was trained three times: as `drow_multiclass_k5`, as `drow_multiclass_k5_long` held to eight epochs, and as
`drow_softmax_k5` once the softmax head's person score was fixed (`CHANGELOG.md`, 2026-11-13) -- only the last is read.
Predictions are in `TODO.md` before this ran. The CPU sweep is not here: it is matched and interleaved by hand on an
idle host (`memory/commands.md`).

    python queue_position_norm_k5.py --list
    python queue_position_norm_k5.py

Launch detached through the Task Scheduler, as `memory/long-running-tasks.md` shows.
"""

from pathlib import Path

from run_tables import DROW_STAGE3_RUNS, DROW_STAGE3_SOURCES, FREEZE_RUNS, FREEZE_SEEDS, HEAD_SEEDS, NORM_SEEDS, VAL_CHOSEN_NAME as VAL_CHOSEN
from run_queue import CHECKPOINTS, Job, REPO, OLD_STAGE3_DEFAULTS, main

NEW = ("--norm", "position", "--kernel-size", "5")
STAGE2 = ("--checkpoint-every", "0.25", "--no-aggregator", "--label-sigma-m", "0.3", *NEW)
DROW = ("--dataset", "drow", "--max-range-m", "29.99", "--eval-max-range-m", "10", "--label-radius", "0.35", "0.6", "0.4")
DROW_ARMS = {"drow_balanced_k5": ("--frog-mode", "geometry-balanced"), "drow_multiclass_k5": ("--head", "multiclass", "--class-norm", "softmax")}
#: Row 109's rerun (2026-11-12): both multi-class runs above stopped early (best epochs 1.0 and 4.24), so they are
#: retrained with the patience rule held off until epoch 8, the binary head's best epochs being 7.75-9.0.
DROW_ARMS["drow_multiclass_k5_long"] = (*DROW_ARMS["drow_multiclass_k5"], "--min-epochs", "8")
#: Row 109 again (2026-11-13): the same flags as `drow_multiclass_k5`, trained after `person_logit` began scoring a
#: softmax head as its softmax probability, so stopping, checkpoint choice and schedule read the right score. No
#: `--min-epochs`, so the recipe is the binary head's own.
DROW_ARMS["drow_softmax_k5"] = DROW_ARMS["drow_multiclass_k5"]
#: The owner's DROW list (2026-11-16). The binary head's recipe is `queue_drow_field.py`'s `drow_field_k5`, flag for flag,
#: so its seeds 2-4 extend that run; the softmax head on `geometry-balanced` is the two arms above combined.
DROW_ARMS["drow_field_k5"] = ()
DROW_ARMS["drow_balanced_softmax_k5"] = (*DROW_ARMS["drow_balanced_k5"], *DROW_ARMS["drow_multiclass_k5"])
#: The frozen detector's stage 3, flag for flag as `a71_freeze_s0-2` stored them.
FROZEN = ("--recurrence", "mingru", "--chunk-s", "10", "--no-exchange", "--no-learned-match", "--no-coast")
AVERAGED = "step2_calibration.averaged.pth"
RESULTS = REPO / "results"

GATE = Job(name="gate", cli=("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"), cwd=REPO)


def drow_stage2(name: str, seed: int) -> Job:
    out = CHECKPOINTS / f"{name}_s{seed}"
    return Job(name=out.name, outputs=(out / "step2_results.json",),
               cli=("train_takheliped.py", "step2", *DROW, *STAGE2, *DROW_ARMS[name], "--seed", str(seed), "--out-dir", str(out),
                    "--resume"))


DROW_JOBS = [drow_stage2(name, seed) for seed in NORM_SEEDS for name in ("drow_balanced_k5", "drow_multiclass_k5")]
LONG_JOBS = [drow_stage2("drow_multiclass_k5_long", seed) for seed in NORM_SEEDS]
SOFTMAX_JOBS = [drow_stage2("drow_softmax_k5", seed) for seed in NORM_SEEDS]
FOLLOWUPS = Job(name="followups_reading", outputs=(RESULTS / "drow_followups.json",), needs=tuple(j.name for j in DROW_JOBS),
                cli=("drow_locality_property.py", "--readings", "followups", "--out", str(RESULTS / "drow_followups.json")))

FROG_STAGE2 = [CHECKPOINTS / f"frog_field_k5_s{s}" for s in FREEZE_SEEDS]
#: No `needs` on the DROW reading: a reading that fails must not hold back a GPU-day of FROG training.
FROG_JOBS = [Job(name="frog_field_k5_s2", outputs=(FROG_STAGE2[2] / "step2_results.json",),
                 cli=("train_takheliped.py", "step2", *STAGE2, "--seed", "2", "--out-dir", str(FROG_STAGE2[2]), "--resume"))]
for s, (stage2, stage3) in enumerate(zip(FROG_STAGE2, FREEZE_RUNS["per_beam_norm_k5"], strict=True)):
    FROG_JOBS.append(Job(name=f"frog_field_k5_s{s}_avg", outputs=(stage2 / AVERAGED,), needs=("frog_field_k5_s2",),
                         cli=("average_checkpoints.py", str(stage2))))
    FROG_JOBS.append(Job(name=stage3.name, outputs=(stage3 / "step3a_results.json",), needs=(f"frog_field_k5_s{s}_avg",),
                         cli=("train_takheliped.py", "step3a", *OLD_STAGE3_DEFAULTS, "--stage2", str(stage2 / AVERAGED), *FROZEN, "--seed", str(s),
                              "--out-dir", str(stage3), "--resume")))
FREEZE = Job(name="freeze_reading", outputs=(RESULTS / "frog_freeze_k5.json",),
             needs=tuple(r.name for r in FREEZE_RUNS["per_beam_norm_k5"]),
             cli=("drow_locality_property.py", "--readings", "freeze", "--out", str(RESULTS / "frog_freeze_k5.json")))

#: Reading 21 now reads the fixed softmax runs; `drow_multiclass_long.json`, its first output, is a withdrawn record
#: and its job is gone with the reading it ran.
SOFTMAX = Job(name="softmax_reading", outputs=(RESULTS / "drow_softmax_k5.json",), needs=tuple(j.name for j in SOFTMAX_JOBS),
              cli=("drow_locality_property.py", "--readings", "multiclass", "--out", str(RESULTS / "drow_softmax_k5.json")))

#: Row 114: where weight averaging puts each stage 2 on FROG and DROW, both norms -- a reading over checkpoints on disk.
AVERAGING = Job(name="averaging_reading", outputs=(RESULTS / "stage2_averaging.json",),
                cli=("drow_locality_property.py", "--readings", "averaging", "--out", str(RESULTS / "stage2_averaging.json")))

#: The owner's DROW list (2026-11-16), cheap half first. The model-free properties of every partition; three more seeds
#: of both heads on official DROW and the softmax head on `geometry-balanced`, read together.
PROPERTIES = Job(name="dataset_properties", outputs=(RESULTS / "dataset_properties.json",),
                 cli=("dataset_properties.py", "--out", str(RESULTS / "dataset_properties.json")))
SEED_JOBS = [drow_stage2(name, seed) for seed in HEAD_SEEDS[2:] for name in ("drow_field_k5", "drow_softmax_k5")]
BALANCED_SOFTMAX_JOBS = [drow_stage2("drow_balanced_softmax_k5", seed) for seed in NORM_SEEDS]
HEADS = Job(name="heads_reading", outputs=(RESULTS / "drow_heads_k5.json",),
            needs=tuple(j.name for j in SEED_JOBS + BALANCED_SOFTMAX_JOBS),
            cli=("drow_locality_property.py", "--readings", "heads", "--out", str(RESULTS / "drow_heads_k5.json")))


def val_chosen(run: Path, *flags: str, needs: tuple = ()) -> Job:
    """`average_checkpoints.py --val-chosen` on one run, into its own file beside the recipe's average."""
    return Job(name=f"{run.name}_val_chosen", outputs=(run / VAL_CHOSEN,), needs=needs,
               cli=("average_checkpoints.py", str(run), *flags, "--val-chosen"))


def stage3(name: str, stage2: Path, seed: int, *flags: str) -> Job:
    """Stage 3 at the frozen recipe on a stage 2's `--val-chosen` checkpoint."""
    out = CHECKPOINTS / name
    return Job(name=name, outputs=(out / "step3a_results.json",), needs=(f"{stage2.name}_val_chosen",),
               cli=("train_takheliped.py", "step3a", *OLD_STAGE3_DEFAULTS, *flags, "--stage2", str(stage2 / VAL_CHOSEN), *FROZEN, "--seed", str(seed),
                    "--out-dir", str(out), "--resume"))


#: DROW end to end: each stage 2 averaged by val's choice, unaveraged allowed, then stage 3 on it -- the binary pair
#: (old norm, per-beam norm) seed by seed first, the softmax arm after. `drow_softmax_k5` was trained here.
DROW_SOURCES = [CHECKPOINTS / f"{source}_s{s}" for source in DROW_STAGE3_SOURCES.values() for s in NORM_SEEDS]
DROW_AVERAGES = [val_chosen(run, "--dataset", "drow", needs=(run.name,) if run.name.startswith("drow_softmax_k5") else ())
                 for run in DROW_SOURCES]
DROW_STAGE3 = []
for arms in (("scan_norm", "per_beam_norm_k5"), ("per_beam_norm_k5_softmax",)):
    for i, seed in enumerate(NORM_SEEDS):
        for arm in arms:
            DROW_STAGE3.append(stage3(DROW_STAGE3_RUNS[arm][i].name, CHECKPOINTS / f"{DROW_STAGE3_SOURCES[arm]}_s{seed}", seed,
                                      "--dataset", "drow"))
DROW_STAGE3_READING = Job(name="drow_stage3_reading", outputs=(RESULTS / "drow_stage3_k5.json",), needs=tuple(j.name for j in DROW_STAGE3),
                          cli=("drow_locality_property.py", "--readings", "drow-stage3", "--out", str(RESULTS / "drow_stage3_k5.json")))
#: FROG's per-beam stage 3 again, on averages val chose from both menus: the first end-to-end run's three stood on the
#: standard menu, placed before the stage 2's peak.
FROG_AVERAGES = [val_chosen(run, needs=("frog_field_k5_s2",)) for run in FROG_STAGE2]
FROG_STAGE3 = [stage3(d.name, stage2, s) for s, (stage2, d) in
               enumerate(zip(FROG_STAGE2, FREEZE_RUNS["per_beam_norm_k5_val_chosen"], strict=True))]
FROG_READING = Job(name="freeze_val_chosen_reading", outputs=(RESULTS / "frog_freeze_k5_val_chosen.json",),
                   needs=tuple(j.name for j in FROG_STAGE3),
                   cli=("drow_locality_property.py", "--readings", "freeze", "--out", str(RESULTS / "frog_freeze_k5_val_chosen.json")))

JOBS = [*DROW_JOBS, FOLLOWUPS, *FROG_JOBS, FREEZE, *LONG_JOBS, *SOFTMAX_JOBS, SOFTMAX, AVERAGING,
        PROPERTIES, *SEED_JOBS, *BALANCED_SOFTMAX_JOBS, HEADS, *DROW_AVERAGES, *DROW_STAGE3, DROW_STAGE3_READING,
        *FROG_AVERAGES, *FROG_STAGE3, FROG_READING]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
