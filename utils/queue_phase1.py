#!/usr/bin/env python3
"""Phase 1's screens that need no new code, one seed each (owner, 2026-11-17: no pass bars, decisions in phase 3).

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

Stage 2 alone, val-best weights; each run's `step2_results.json` holds its test AP.

    python queue_phase1.py --list
    python queue_phase1.py

Launch detached through the Task Scheduler, as `memory/long-running-tasks.md` shows.
"""

from run_queue import CHECKPOINTS, Job, REPO, main

STAGE2 = ("--checkpoint-every", "0.25", "--no-aggregator", "--label-sigma-m", "0.3")
DROW = ("--dataset", "drow", "--max-range-m", "29.99", "--eval-max-range-m", "10", "--label-radius", "0.35", "0.6", "0.4")
PER_BEAM_K5 = ("--norm", "position", "--kernel-size", "5")
SOFTMAX = ("--head", "multiclass", "--class-norm", "softmax")
SEED = 0
ARMS = {"drow_scan_softmax": (*DROW, *SOFTMAX),
        "frog_field_k5_drow_pattern": (*PER_BEAM_K5, "--annotation-pattern", "drow"),
        "frog_field_k5_half": (*PER_BEAM_K5, "--beam-stride", "2", "--label-radius", "0.6")}   # the scan-wide run's own flags

GATE = Job(name="gate", cli=("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"), cwd=REPO)


def stage2(name: str) -> Job:
    out = CHECKPOINTS / f"{name}_s{SEED}"
    return Job(name=out.name, outputs=(out / "step2_results.json",),
               cli=("train_takheliped.py", "step2", *STAGE2, *ARMS[name], "--seed", str(SEED), "--out-dir", str(out), "--resume"))


JOBS = [stage2(name) for name in ARMS]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
