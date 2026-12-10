#!/usr/bin/env python3
"""The range paste screened at one seed on Sixth-Sense's stage 2 (owner, 2026-12-10).

Sixth-Sense is the one dataset where the paste's two counts disagree. It has 26,649 training labels at 2-7 m, twice
DROW's pedestrian, whose gain did not hold across partitions. But those labels cover 0.74 h of recording, between DROW's
walker, whose gain held, and its wheelchair (`memory/dataset-properties.md`, "Training labels at range"). So its
stage 2 says which count the paste's condition should be read in.

Phase 4's seed-0 stage 2 is trained again with `--paste 0.5` and nothing else changed. It is then scored by stage 2
alone in the three views its reference was: the camera's crop against OptiTrack, the crop wrapped round the full
circle, and the crop against the head camera's tracker labels. Each view is also scored band by band of range
(`--eval-range-edges`). So is the reference, whose stored scores carry no bands; its whole-range figures must come
back unchanged.

    python queue_sixth_sense_paste.py --list
    python queue_sixth_sense_paste.py

About 20 minutes of training and minutes of scoring. Launch detached through the Task Scheduler, behind
`conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from dataclasses import replace
from pathlib import Path

from queue_drow_paste import PASTE
from queue_phase4 import (BEST, CHECKPOINTS, ENCLOSED, GATE, SIXTH_SENSE, SIXTH_SENSE_CIRCLE, SIXTH_SENSE_NAME, WRAPPED,
                          sixth_sense, sixth_sense_score)
from queue_sixth_sense_tracker import TRACKER
from run_queue import Job, main

RUN = CHECKPOINTS / f"{SIXTH_SENSE_NAME}_paste_s0"
REFERENCE = CHECKPOINTS / f"{SIXTH_SENSE_NAME}_s0"
BANDS = ("--eval-range-edges", "2", "4", "7")

STAGE2 = sixth_sense(0, f"{SIXTH_SENSE_NAME}_paste", plug_ins=(*ENCLOSED, *PASTE))[0][0]
WRAP = Job(name=f"{RUN.name}_circular", outputs=(RUN / WRAPPED,), needs=(STAGE2.name,), cli=("stamp_circular.py", str(RUN / BEST)))


def _banded(job: Job) -> Job:
    return replace(job, cli=(*job.cli, *BANDS))


def scores(run: Path, tag: str, needs: tuple = (), wrapped_needs: tuple = ()) -> list:
    """`run`'s stage 2 alone on the crop against OptiTrack, round the wrapped circle and on the crop against the tracker's
    labels, band by band, into files named by `tag`."""
    return [_banded(sixth_sense_score(0, "crop", SIXTH_SENSE, False, run / BEST, needs, tag=tag)),
            _banded(sixth_sense_score(0, "circle_wrapped", SIXTH_SENSE_CIRCLE, False, run / WRAPPED, wrapped_needs, tag=tag)),
            _banded(sixth_sense_score(0, "crop", TRACKER, False, run / BEST, needs, tag=f"{tag}tracker_"))]


JOBS = [STAGE2, WRAP, *scores(RUN, "paste_", (STAGE2.name,), (WRAP.name,)), *scores(REFERENCE, "banded_")]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
