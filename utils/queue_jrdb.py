#!/usr/bin/env python3
"""The proposed architecture trained natively on JRDB, one seed: how far it is from DR-SPAAM's numbers, roughly.

**What this queue answers.** Whether the frozen FROG architecture, given JRDB's own values and nothing else,
lands near the published 2D-laser detectors on JRDB or far from them -- 20% or 80% is the resolution asked for
(decided 2026-11-14). One seed, because the question is the order of magnitude; the norm, kernel and head arms
that DROW needed are deliberately not here and wait until DROW is done.

**The decisions it runs under** (decided 2026-11-14), each recorded in `CHANGELOG.md`:

1. **DR-SPAAM's split**: its 10 test recordings, and its 17 training ones less three held out as val
   (`JRDB_SPLITS`). DR-SPAAM itself trained on all 17 and chose its checkpoint on test.
2. **DR-SPAAM's reading of the data**: the merged `scan_multi` on its `linspace(-pi, pi, 1091)` grid, each label
   rotated by its `pi / 120`, and a label counted only when the laser sees it -- more than five returns within 0.4 m.
3. **The frozen architecture with JRDB's values**: the 25 m range limit the driver itself uses, and a 0.4 m label
   radius, the visibility radius, because in a crowd FROG's 0.6 m disk reaches the next person. Everything else is
   `docs/ARCHITECTURE.md` section 5.1 unchanged.

**Stage 3 learns from stage 2's val-best checkpoint, not a weight average**: the averaging menu's windows are
placed for FROG's early peak and end by epoch 2.25, where DROW's runs peaked at 5.5-10.5 (`CHANGELOG.md`, 2026-11-13).
The periodic checkpoints are kept, so an average can still be taken afterwards without retraining.

    python queue_jrdb.py --list
    python queue_jrdb.py

Launch detached through the Task Scheduler, as `memory/long-running-tasks.md` shows.
"""

from run_queue import CHECKPOINTS, REPO, Job, OLD_STAGE3_DEFAULTS, main

STAGE2 = CHECKPOINTS / "jrdb_stage2_s0"
STAGE3 = CHECKPOINTS / "jrdb_stage3_s0"
BEST = "step2_calibration.best.pth"

#: The dataset, which every subcommand takes.
JRDB = ("--dataset", "jrdb")
#: The range limit is step2's alone: it shapes the network, stage 3 reads it back from the checkpoint and rejects the flag.
#: Its default is FROG's 10 m whatever the dataset, so it is never left to default here.
LIMIT = ("--max-range-m", "25")
#: The adopted recipe, spelled out so this run reads against the FROG and DROW runs it will be compared with:
#: no whole-scan aggregator, the soft Gaussian beam target at 0.3 m, and JRDB's own 0.4 m label radius.
RECIPE = ("--checkpoint-every", "0.25", "--no-aggregator", "--label-sigma-m", "0.3", "--label-radius", "0.4")
#: The frozen memory: no slot exchange, no learned matching, no coasting head.
FROZEN = ("--no-exchange", "--no-learned-match", "--no-coast")

GATE = Job(name="gate", cli=("-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"), cwd=REPO)

JOBS = [
    Job(name="stage2", outputs=(STAGE2 / "step2_results.json",),
        cli=("train_takheliped.py", "step2", *JRDB, *LIMIT, *RECIPE, "--seed", "0", "--out-dir", str(STAGE2), "--resume")),
    Job(name="stage3", outputs=(STAGE3 / "step3a_results.json",), needs=("stage2",),
        cli=("train_takheliped.py", "step3a", *OLD_STAGE3_DEFAULTS, *JRDB, "--stage2", str(STAGE2 / BEST), *FROZEN,
             "--chunk-s", "10", "--seed", "0", "--out-dir", str(STAGE3), "--resume")),
]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
