#!/usr/bin/env python3
"""Phase 1's screens, one seed each (owner, 2026-11-17: no pass bars, decisions in phase 3).

Each arm is an existing run plus one change, so the pair prices that change alone:

- `drow_scan_softmax_s0`: the frozen stage 2 (scan-wide norm, kernel 7) on DROW with the softmax head over its three
  classes, against `drow_default_radii_s0` (binary) and `drow_softmax_k5_s0` (per-beam). If wheelchairs and walkers
  are why the per-beam norm helps on DROW, the norm's gain shrinks under a head that teaches them; the old arm of this
  pair carried the softmax score defect fixed on 2026-11-13.
- `frog_field_k5_drow_pattern_s0`: the per-beam norm at kernel 5 on FROG under DROW's annotation pattern (5% of
  scans, in bursts), against the scan-wide norm's `frog_drow_pattern_s0`: does the norm's cost on FROG change when
  FROG is supervised as sparsely as DROW.
- `frog_field_k5_half_s0`: the same at 0.5 deg (`--beam-stride 2`), against the scan-wide `frog_half_stage2_s0`:
  does it change at DROW's angular resolution.
- The geometry augmentation (`--enclose`), on the per-beam norm at kernel 5 with the binary head: on official DROW at
  probability 0.5 as designed and at 1.0 as a dose point, against `drow_field_k5_s0`; on `geometry-balanced` DROW at
  0.5, where there is little asymmetry for it to remove, against `drow_balanced_k5_s0`; and on FROG at 0.5, against
  `frog_field_k5_s0`, to know whether it is harmless there.
- Once each had its own reading (2026-11-18): the augmentation on the softmax head, `drow_softmax_k5_enclose_s0`
  against `drow_softmax_k5_s0`; and the augmented stage 2 end to end on DROW, averaged by val's choice and stage 3 at
  the frozen recipe, as the DROW end-to-end runs were (`queue_position_norm_k5.py`).
- The two designs the owner approved on 2026-11-18, on the per-beam norm at kernel 5 with the binary head: the
  range-gated metric field (`--field-m`, `docs/METRIC_FIELD.temp.md`) at 1 and 2 m on DROW and FROG, against
  `drow_field_k5_s0` and `frog_field_k5_s0`; and the corridor-shaped draw (`--enclose-shape corridor`) on both,
  against the room-shaped `drow_field_k5_enclose_s0` and `frog_field_k5_enclose_s0`.

Stage 2 alone, val-best weights; each run's `step2_results.json` holds its test AP.

    python queue_phase1.py --list
    python queue_phase1.py

Launch detached through the Task Scheduler, as `memory/long-running-tasks.md` shows.
"""

from queue_position_norm_k5 import stage3, val_chosen
from run_queue import CHECKPOINTS, Job, REPO, main

STAGE2 = ("--checkpoint-every", "0.25", "--no-aggregator", "--label-sigma-m", "0.3")
DROW = ("--dataset", "drow", "--max-range-m", "29.99", "--eval-max-range-m", "10", "--label-radius", "0.35", "0.6", "0.4")
PER_BEAM_K5 = ("--norm", "position", "--kernel-size", "5")
SOFTMAX = ("--head", "multiclass", "--class-norm", "softmax")
SEED = 0
ARMS = {"drow_scan_softmax": (*DROW, *SOFTMAX),
        "frog_field_k5_drow_pattern": (*PER_BEAM_K5, "--annotation-pattern", "drow"),
        "frog_field_k5_half": (*PER_BEAM_K5, "--beam-stride", "2", "--label-radius", "0.6"),   # the scan-wide run's own flags
        "drow_field_k5_enclose": (*DROW, *PER_BEAM_K5, "--enclose", "0.5"),
        "drow_field_k5_enclose_all": (*DROW, *PER_BEAM_K5, "--enclose", "1.0"),
        "drow_balanced_k5_enclose": (*DROW, *PER_BEAM_K5, "--frog-mode", "geometry-balanced", "--enclose", "0.5"),
        "frog_field_k5_enclose": (*PER_BEAM_K5, "--enclose", "0.5"),
        "drow_softmax_k5_enclose": (*DROW, *PER_BEAM_K5, *SOFTMAX, "--enclose", "0.5"),
        "drow_field_k5_metric_1m": (*DROW, *PER_BEAM_K5, "--field-m", "1.0"),
        "drow_field_k5_metric_2m": (*DROW, *PER_BEAM_K5, "--field-m", "2.0"),
        "frog_field_k5_metric_1m": (*PER_BEAM_K5, "--field-m", "1.0"),
        "frog_field_k5_metric_2m": (*PER_BEAM_K5, "--field-m", "2.0"),
        "drow_field_k5_corridor": (*DROW, *PER_BEAM_K5, "--enclose", "0.5", "--enclose-shape", "corridor"),
        "frog_field_k5_corridor": (*PER_BEAM_K5, "--enclose", "0.5", "--enclose-shape", "corridor")}

GATE = Job(name="gate", cli=("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"), cwd=REPO)


def stage2(name: str) -> Job:
    out = CHECKPOINTS / f"{name}_s{SEED}"
    return Job(name=out.name, outputs=(out / "step2_results.json",),
               cli=("train_takheliped.py", "step2", *STAGE2, *ARMS[name], "--seed", str(SEED), "--out-dir", str(out), "--resume"))


#: Stage 2s taken end to end: averaged by val's choice, then stage 3 at the frozen recipe.
END_TO_END = ("drow_field_k5_enclose", "drow_softmax_k5_enclose")
JOBS = [stage2(name) for name in ARMS]
for name in END_TO_END:
    run = CHECKPOINTS / f"{name}_s{SEED}"
    JOBS += [val_chosen(run, "--dataset", "drow", needs=(run.name,)), stage3(f"{name}_stage3_s{SEED}", run, SEED, "--dataset", "drow")]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
