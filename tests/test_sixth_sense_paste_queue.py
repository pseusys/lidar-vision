"""The range paste screened on Sixth-Sense's stage 2 at seed 0 (decided 2026-12-10).

The stage 2 must be phase 4's seed 0 in everything but the paste and its own names; each view must be scored by the
command its reference was scored with, on the pasted weights, with range bands added; and the reference must be scored
again with the same bands and nothing else, so that its whole-range figures can be checked against the ones on file.
The same holds on `geometry-balanced`, whose test has eight times as many people at 4-7 m, read on its own view.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_phase4 as phase4  # noqa: E402
import queue_sixth_sense as seed0  # noqa: E402
import queue_sixth_sense_geometry as geometry  # noqa: E402
import queue_sixth_sense_paste as q  # noqa: E402
import queue_sixth_sense_tracker as tracker  # noqa: E402
from run_queue import validate  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

BANDS = [2.0, 4.0, 7.0]
REFERENCE = phase4.sixth_sense(0)[0][0]
_, REFERENCE_WRAP, READINGS, _ = phase4.sixth_sense_readings(0)
#: Seed 0's stage-2 scores on file, in the queue's order: the crop against OptiTrack, the wrapped circle, and the crop
#: against the head camera's tracker labels.
REFERENCE_SCORES = [READINGS[1], READINGS[3], tracker.JOBS[1]]


def _args(job):
    return vars(build_parser().parse_args(list(job.cli[1:])))


def _differences(mine, theirs):
    a, b = _args(mine), _args(theirs)
    return {k for k in a if a[k] != b[k]}, a, b


def _starting(prefix):
    return [j for j in q.JOBS if j.name.startswith(prefix)]


def test_the_references_are_seed_0s_stage_2_scores():
    assert [_args(j)["memory"] for j in REFERENCE_SCORES] == [None] * 3
    assert [_args(j)["dataset"] for j in REFERENCE_SCORES] == ["sixth-sense", "sixth-sense-circle", "sixth-sense-tracker"]
    assert all(Path(_args(j)["stage2"]).parent.name == "sixth_sense_field_k5_enclose_s0" for j in REFERENCE_SCORES)


def test_the_stage_2_is_phase_4s_seed_0_with_the_paste_and_nothing_else():
    diff, mine, _ = _differences(q.STAGE2, REFERENCE)
    assert diff == {"paste", "out_dir"}
    assert mine["paste"] == 0.5 and mine["seed"] == 0
    assert Path(mine["out_dir"]).name == "sixth_sense_field_k5_enclose_paste_s0" == q.RUN.name


def test_the_wrap_stamp_is_the_references_on_the_pasted_weights():
    assert q.WRAP.cli == (REFERENCE_WRAP.cli[0], str(q.RUN / phase4.BEST))
    assert q.WRAP.outputs == (q.RUN / phase4.WRAPPED,) and q.WRAP.needs == (q.STAGE2.name,)


def test_each_view_is_scored_as_its_reference_was_on_the_pasted_weights_band_by_band():
    pasted = _starting("sixth_sense_paste_")
    assert len(pasted) == len(REFERENCE_SCORES)
    for mine, theirs in zip(pasted, REFERENCE_SCORES):
        diff, a, b = _differences(mine, theirs)
        assert diff == {"stage2", "out", "eval_range_edges"}
        assert Path(a["stage2"]) == q.RUN / Path(b["stage2"]).name
        assert a["eval_range_edges"] == BANDS


def test_the_pasted_scores_wait_for_their_weights():
    crop, circle, tracked = _starting("sixth_sense_paste_")
    assert crop.needs == tracked.needs == (q.STAGE2.name,) and circle.needs == (q.WRAP.name,)


def test_the_reference_is_scored_again_with_the_same_bands_and_nothing_else():
    again = _starting("sixth_sense_banded_")
    assert len(again) == len(REFERENCE_SCORES)
    for mine, theirs in zip(again, REFERENCE_SCORES):
        diff, a, _ = _differences(mine, theirs)
        assert diff == {"out", "eval_range_edges"} and a["eval_range_edges"] == BANDS
        assert mine.needs == ()


def test_the_geometry_stage_2_is_its_reference_with_the_paste_and_nothing_else():
    diff, mine, _ = _differences(q.GEOMETRY_STAGE2, geometry.TRAINING[0])
    assert diff == {"paste", "out_dir"} and mine["paste"] == 0.5 and mine["frog_mode"] == "geometry-balanced"
    assert Path(mine["out_dir"]).name == "sixth_sense_geometry_field_k5_enclose_paste_s0" == q.GEOMETRY_RUN.name


def test_the_geometry_split_is_scored_as_its_reference_was_band_by_band():
    pasted, again = _starting("sixth_sense_geometry_paste_"), _starting("sixth_sense_geometry_banded_")
    assert len(pasted) == len(again) == 1
    reference = geometry.SCORES[1]
    assert _args(reference)["memory"] is None and _args(reference)["dataset"] == "sixth-sense-tracker"
    diff, a, b = _differences(pasted[0], reference)
    assert diff == {"stage2", "out", "eval_range_edges"} and a["eval_range_edges"] == BANDS
    assert Path(a["stage2"]) == q.GEOMETRY_RUN / Path(b["stage2"]).name and pasted[0].needs == (q.GEOMETRY_STAGE2.name,)
    diff, a, _ = _differences(again[0], reference)
    assert diff == {"out", "eval_range_edges"} and again[0].needs == ()


def test_it_validates_and_its_files_are_its_own():
    validate(q.JOBS)
    outputs = [p for j in q.JOBS for p in j.outputs]
    theirs = {p for queue in (phase4.JOBS, seed0.JOBS, tracker.JOBS, geometry.JOBS) for j in queue for p in j.outputs}
    assert len(outputs) == len(set(outputs)) and not set(outputs) & theirs
