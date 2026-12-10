#!/usr/bin/env python3
"""The range paste screened at one seed on Sixth-Sense's stage 2 (owner, 2026-12-10), on official and on
`geometry-balanced`.

Sixth-Sense is the one dataset where the paste's two counts disagree. It has 26,649 training labels at 2-7 m, twice
DROW's pedestrian, whose gain did not hold across partitions. But those labels cover 0.74 h of recording, between DROW's
walker, whose gain held, and its wheelchair (`memory/dataset-properties.md`, "Training labels at range"). So its
stage 2 says which count the paste's condition should be read in.

Phase 4's seed-0 stage 2 is trained again with `--paste 0.5` and nothing else changed. It is then scored by stage 2
alone in the three views its reference was: the camera's crop against OptiTrack, the crop wrapped round the full
circle, and the crop against the head camera's tracker labels. Each view is also scored band by band of range
(`--eval-range-edges`). So is the reference, whose stored scores carry no bands; its whole-range figures must come
back unchanged.

Official tied in every view, but its test holds almost nobody at range: 162 of the tracker crop's 3,715 people are at
4-7 m. So the owner asked for the split that changes the test (2026-12-10). `geometry-balanced` keeps sessions whole,
and its test has 1,359 of 9,057 people at 4-7 m, with 16,889 training labels at 2-7 m
(`results/label_ranges_sixth-sense-tracker_geometry-balanced.json`). Its seed-0 stage 2 (`queue_sixth_sense_geometry.py`)
is trained again with the paste and scored as it was, on the crop against the tracker's labels, band by band, beside
the reference re-scored the same way.

    python queue_sixth_sense_paste.py --list
    python queue_sixth_sense_paste.py

About 25 minutes a stage 2 and minutes a score. Launch detached through the Task Scheduler, behind
`conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from dataclasses import replace
from pathlib import Path

from queue_drow_paste import PASTE
from queue_phase4 import (BEST, CHECKPOINTS, ENCLOSED, GATE, SIXTH_SENSE, SIXTH_SENSE_CIRCLE, SIXTH_SENSE_NAME, WRAPPED,
                          sixth_sense, sixth_sense_score)
from queue_sixth_sense_geometry import FLAGS as GEOMETRY_FLAGS, NAME as GEOMETRY_NAME, TRACKER as GEOMETRY_TRACKER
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


GEOMETRY_RUN = CHECKPOINTS / f"{GEOMETRY_NAME}_paste_s0"
GEOMETRY_STAGE2 = sixth_sense(0, f"{GEOMETRY_NAME}_paste", plug_ins=(*ENCLOSED, *PASTE), flags=GEOMETRY_FLAGS)[0][0]


def geometry_score(run: Path, tag: str, needs: tuple = ()) -> Job:
    """`run`'s stage 2 alone on `geometry-balanced`'s test, the crop against the tracker's labels, band by band."""
    return _banded(sixth_sense_score(0, "crop", GEOMETRY_TRACKER, False, run / BEST, needs, tag=tag))


GEOMETRY = [GEOMETRY_STAGE2, geometry_score(GEOMETRY_RUN, "geometry_paste_tracker_", (GEOMETRY_STAGE2.name,)),
            geometry_score(CHECKPOINTS / f"{GEOMETRY_NAME}_s0", "geometry_banded_tracker_")]
JOBS = [STAGE2, WRAP, *scores(RUN, "paste_", (STAGE2.name,), (WRAP.name,)), *scores(REFERENCE, "banded_"), *GEOMETRY]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
