#!/usr/bin/env python3
"""The range paste screened at one seed on FROG's stage 2 (decided 2026-12-10).

The paste lifts every class on DROW's stage 2 over five seeds, and ties on JRDB and Sixth-Sense at one seed. Sixth-Sense's
tie says little, since its test holds almost nobody at range. Whether a class's distant training labels should be
counted as labels or as labelled time is still open, and FROG is the dataset that can settle it. Its test is 59% at
4-10 m, and the two counts disagree on it: 280,606 labels at 2-7 m, past JRDB's tie, but 1.95 h, between DROW's
pedestrian and JRDB (`memory/dataset-properties.md`, "Training labels at range").

The adopted FROG seed-0 stage 2 (`queue_freeze.stage2`) is trained again with `--paste 0.5` and nothing else changed.
Beside it, the same command is retrained with nothing changed at all, as a control: FROG's stage-2 seeds lie within
+-0.10 pp, and six weeks of code separate the stored reference from today. Each is averaged as the reference was. The
stored reference, the control and the paste are then scored by one command, band by band at 2 / 4 / 7 m.

    python queue_frog_paste.py --list
    python queue_frog_paste.py

About 25 minutes a stage 2 and minutes a score. Launch detached through the Task Scheduler, behind
`conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from dataclasses import replace

from queue_drow_paste import PASTE
from queue_freeze import AVERAGED, STAGE2_DIRS, stage2
from queue_phase4 import GATE, RESULTS
from run_queue import CHECKPOINTS, Job, main

BANDS = ("--eval-range-edges", "2", "4", "7")


def trained(name: str, *flags: str) -> list:
    """The adopted seed-0 stage 2 into `name`'s directory with `flags` added, and its weight average."""
    train, average = stage2(0)
    out = CHECKPOINTS / name
    cli = list(train.cli)
    cli[cli.index("--out-dir") + 1] = str(out)
    cli[cli.index("--seed"):cli.index("--seed")] = flags
    train = replace(train, name=name, outputs=(out / "step2_results.json",), cli=tuple(cli))
    return [train, replace(average, name=f"{name}_avg", outputs=(out / AVERAGED,), needs=(name,), cli=(average.cli[0], str(out)))]


def score(tag: str, weights, needs: tuple = ()) -> Job:
    """Stage 2 alone on FROG's official test, every frame and every fifth, band by band."""
    out = RESULTS / f"frog_{tag}score_stage2.json"
    return Job(name=out.stem, outputs=(out,), needs=needs,
               cli=("train_takheliped.py", "score", "--dataset", "frog", "--frog-mode", "official", "--stage2", str(weights),
                    "--test-strides", "1", "5", *BANDS, "--out", str(out)))


PASTED = trained("frog_stage2_paste_s0", *PASTE)
RETRAINED = trained("frog_stage2_retrained_s0")
SCORES = [score("banded_", CHECKPOINTS / STAGE2_DIRS[0] / AVERAGED),
          score("retrained_", RETRAINED[1].outputs[0], (RETRAINED[1].name,)),
          score("paste_", PASTED[1].outputs[0], (PASTED[1].name,))]
JOBS = [*PASTED, *RETRAINED, *SCORES]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
