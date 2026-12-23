"""The range paste screened on FROG's stage 2 at seed 0 (decided 2026-12-10).

The pasted stage 2 must be the adopted FROG seed-0 stage 2 in everything but the paste and its directory, and its
control the same command in everything but its directory: FROG's stage-2 seeds lie within +-0.10 pp, so six weeks of
code between the stored reference and today could pass for an effect. Each is averaged as the reference was, and all
three -- the stored reference, its retrained control and the paste -- are scored by one command, band by band.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_freeze as freeze  # noqa: E402
import queue_frog_paste as q  # noqa: E402
import queue_phase4 as phase4  # noqa: E402
from run_queue import validate  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

REFERENCE, REFERENCE_AVERAGE = freeze.stage2(0)


def _args(job):
    return vars(build_parser().parse_args(list(job.cli[1:])))


def _differences(mine, theirs):
    a, b = _args(mine), _args(theirs)
    return {k for k in a if a[k] != b[k]}, a


def test_the_pasted_stage_2_is_the_adopted_seed_0_with_the_paste_and_nothing_else():
    diff, mine = _differences(q.PASTED[0], REFERENCE)
    assert diff == {"paste", "out_dir"} and mine["paste"] == 0.5 and mine["seed"] == 0
    assert Path(mine["out_dir"]).name == "frog_stage2_paste_s0"


def test_the_control_is_the_adopted_seed_0_retrained_with_nothing_changed():
    diff, mine = _differences(q.RETRAINED[0], REFERENCE)
    assert diff == {"out_dir"} and Path(mine["out_dir"]).name == "frog_stage2_retrained_s0"


def test_each_is_averaged_as_the_reference_was_after_it_trains():
    for train, average in (q.PASTED, q.RETRAINED):
        run = Path(_args(train)["out_dir"])
        assert average.cli == (REFERENCE_AVERAGE.cli[0], str(run)) and average.needs == (train.name,)
        assert average.outputs == (run / freeze.AVERAGED,)


def test_all_three_are_scored_by_one_command_on_their_own_averaged_weights_band_by_band():
    stored, retrained, pasted = q.SCORES
    weights = [freeze.CHECKPOINTS / freeze.STAGE2_DIRS[0] / freeze.AVERAGED, q.RETRAINED[1].outputs[0], q.PASTED[1].outputs[0]]
    for job, stage2 in zip(q.SCORES, weights):
        args = _args(job)
        assert job.cli[1] == "score" and Path(args["stage2"]) == stage2 and args["memory"] is None
        assert args["dataset"] == "frog" and args["frog_mode"] == "official"
        assert args["eval_range_edges"] == [2.0, 4.0, 7.0] and args["test_strides"] == [1, 5]
    for job in (retrained, pasted):
        diff, _ = _differences(job, stored)
        assert diff == {"stage2", "out"}
    assert stored.needs == () and retrained.needs == (q.RETRAINED[1].name,) and pasted.needs == (q.PASTED[1].name,)


def test_it_validates_and_its_files_are_its_own():
    validate(q.JOBS)
    outputs = [p for j in q.JOBS for p in j.outputs]
    theirs = {p for queue in (phase4.JOBS, freeze.JOBS) for j in queue for p in j.outputs}
    assert len(outputs) == len(set(outputs)) and not set(outputs) & theirs
