"""Why two third-party cells read below what they should: LFE trained on Sixth-Sense's circle with its loss in the
camera's window, and DROW3 and DR-SPAAM retrained on JRDB, 11-14 pp under their authors' figures.

What must hold: LFE's control is the window run's chain with only its training rays outside the window blanked, written
beside the window run's files, not over them; the two cells it is read against are re-scored by window into files of
their own, so no cell's file changes; the authors' own JRDB networks are scored by the exact commands the retrains
were, only the weights and the output swapped; all four JRDB networks are scored once more with the authors' own
suppression beside this project's decoder, into files of their own; the queue runs behind the full suite and the memory
guard, no time cap.
"""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_drspaam_jrdb  # noqa: E402
import queue_jrdb_cutout  # noqa: E402
import queue_third_party_gaps as q  # noqa: E402
import released_jrdb_weights as rjw  # noqa: E402
from lfe_upstream import SIXTH_SENSE_CIRCLE_SCAN, SIXTH_SENSE_DATA, SIXTH_SENSE_WINDOW  # noqa: E402
from queue_lfe_drow import lfe_jobs  # noqa: E402
from queue_phase4 import GATE  # noqa: E402
from run_queue import validate  # noqa: E402

JOBS = {job.name: job for job in q.JOBS}


def _swapped(cli, flag, value):
    cli = list(cli)
    cli[cli.index(flag) + 1] = str(value)
    return cli


def test_the_queue_runs_behind_the_full_suite_and_a_memory_guard_with_no_time_cap():
    validate(q.JOBS)
    assert q.GATE == GATE
    assert q.GUARD.hard_stop is None
    assert all(job.estimate_h is None for job in q.JOBS)


def test_lfes_control_is_the_window_chain_on_the_blanked_layout():
    chain = lfe_jobs("sixth-sense-window-blanked", SIXTH_SENSE_DATA, ("test",), scan=SIXTH_SENSE_CIRCLE_SCAN,
                     window=SIXTH_SENSE_WINDOW)
    for job in chain:
        assert JOBS[job.name].cli == job.cli and JOBS[job.name].outputs == job.outputs, job.name


def test_the_two_cells_it_is_read_against_are_rescored_into_files_of_their_own():
    for model, cell in q.RESCORED.items():
        job = JOBS[f"{model}_by_window"]
        assert job.cli[:2] == ("lfe_on_drow.py", "score") and Path(job.cli[2]).name == f"{cell}.npz"
        out = Path(job.cli[job.cli.index("--json") + 1])
        assert out == job.outputs[0] and out.name.endswith("_by_window.json")
        assert out.name != f"lfe_{model}_seg_test.json"                     # the cell's own file is left as it is


def test_the_authors_networks_are_converted_then_scored_by_the_retrains_own_commands():
    convert = JOBS[q.CONVERTED]
    assert convert.cli[0] == "released_jrdb_weights.py" and set(convert.outputs) == set(rjw.OUT.values())
    drow3 = JOBS[q.DROW3]
    retrain = queue_jrdb_cutout.score("test")
    expected = _swapped(_swapped(retrain.cli, "--drow", rjw.OUT["drow3"]), "--out", drow3.outputs[0])
    assert list(drow3.cli) == expected and drow3.needs == (q.CONVERTED,)
    drspaam = JOBS[q.DRSPAAM]
    retrain = next(job for job in queue_drspaam_jrdb.JOBS if job.name == queue_drspaam_jrdb.SCORED)
    expected = _swapped(_swapped(retrain.cli, "--drspaam", rjw.OUT["dr-spaam"]), "--out", drspaam.outputs[0])
    assert list(drspaam.cli) == expected and drspaam.needs == (q.CONVERTED,)
    assert drow3.outputs[0] != retrain.outputs[0] and drspaam.outputs[0].name.startswith("drspaam_jrdb_released")


def test_the_decoder_check_rescores_all_four_networks_with_the_grid_into_files_of_their_own():
    """The two released networks and the two retrains, each by its own scoring command with `--upstream-grid` added: the
    authors' suppression beside this project's decoder over one pass. The output moves to a `_grid` file, so no file an
    earlier job wrote changes; the released two still wait for their conversion, the retrains' weights already exist."""
    retrains = (queue_jrdb_cutout.score("test"),
                next(job for job in queue_drspaam_jrdb.JOBS if job.name == queue_drspaam_jrdb.SCORED))
    for scored in (JOBS[q.DROW3], JOBS[q.DRSPAAM], *retrains):
        grid = JOBS[f"{scored.name}_grid"]
        out = scored.outputs[0].with_name(scored.outputs[0].stem + "_grid.json")
        assert grid.outputs == (out,) and grid.estimate_h is None, grid.name
        assert list(grid.cli) == [*_swapped(scored.cli, "--out", out), "--upstream-grid"], grid.name
    assert JOBS[f"{q.DROW3}_grid"].needs == JOBS[f"{q.DRSPAAM}_grid"].needs == (q.CONVERTED,)
    assert all(JOBS[f"{retrain.name}_grid"].needs == () for retrain in retrains)


@pytest.mark.parametrize("name", sorted(JOBS))
def test_every_job_parses_with_its_own_scripts_arguments(name):
    """`--help` last: argparse checks every option before it, so an unknown flag fails here, not in the queue."""
    job = JOBS[name]
    result = subprocess.run([sys.executable, *job.cli, "--help"], cwd=job.cwd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
