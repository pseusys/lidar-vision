"""The range paste carried past DROW's stage 2: DROW's whole detector with its day folds, and JRDB's stage 2.

Each job must be the run it is compared with in everything but the paste and its own names: DROW's day folds are the
combined stage 2's (`queue_combined_drow.py`), its memory is seed 0's (`queue_drow_full_recipe.py`), read as phase 4 read
it, and JRDB's stage 2 is phase 4's seed 0 (`queue_phase4.jrdb`).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_combined_drow as combined  # noqa: E402
import queue_drow_full_recipe as full_recipe  # noqa: E402
import queue_drow_paste as screen  # noqa: E402
import queue_paste_drow_jrdb as q  # noqa: E402
import queue_phase4 as phase4  # noqa: E402
from run_queue import validate  # noqa: E402

NAME = combined.NAME
PASTE = ("--paste", "0.5")
SEED0_MEMORY = full_recipe.JOBS[0].name


def _unpasted(cli):
    """`cli` without its `--paste` and the value after it."""
    i = cli.index("--paste")
    assert cli[i:i + 2] == PASTE
    return cli[:i] + cli[i + 2:]


def _renamed(cli, old, new):
    return tuple(s.replace(old, new) for s in cli)


def _job(name):
    return next(j for j in q.JOBS if j.name == name)


class TestDrowsWholeDetector:
    def test_each_day_fold_is_the_combined_stage_2s_but_for_the_paste(self):
        for k in range(2):
            fold, reference = _job(f"{NAME}_paste_day{k}_s0"), combined.STAGE2[1 + k]
            assert _unpasted(fold.cli) == _renamed(reference.cli, f"{NAME}_", f"{NAME}_paste_")
            assert fold.outputs == tuple(Path(str(p).replace(f"{NAME}_", f"{NAME}_paste_")) for p in reference.outputs)

    def test_val_chooses_each_folds_weights_as_it_chose_the_references(self):
        for k in range(2):
            chosen, reference = _job(f"{NAME}_paste_day{k}_s0_val_chosen"), combined.AVERAGES[1 + k]
            assert chosen.cli == _renamed(reference.cli, f"{NAME}_", f"{NAME}_paste_")
            assert chosen.needs == (f"{NAME}_paste_day{k}_s0",)

    def test_the_memory_is_seed_0s_on_the_pasted_stage_2s(self):
        memory = _job(f"{NAME}_paste_day_oof_nofeat_slots64_long_stage3_s0")
        reference = full_recipe.JOBS[0]
        assert memory.cli == _renamed(reference.cli, f"{NAME}_", f"{NAME}_paste_")
        assert "--paste" not in memory.cli
        assert set(memory.needs) == {f"{NAME}_paste_s0_val_chosen", *(f"{NAME}_paste_day{k}_s0_val_chosen" for k in range(2))}

    def test_it_is_calibrated_and_scored_as_phase_4_read_seed_0(self):
        memory = f"{NAME}_paste_day_oof_nofeat_slots64_long_stage3_s0"
        for suffix, readings in (("calibrated", phase4.CALIBRATION), ("scored", phase4.SCORES)):
            job = _job(f"{memory}_{suffix}")
            reference = next(j for j in readings if j.name == f"{SEED0_MEMORY}_{suffix}")
            assert job.cli == _renamed(_renamed(reference.cli, "phase4_", "paste_"), f"{NAME}_", f"{NAME}_paste_")
        assert _job(f"{memory}_calibrated").needs == (memory,)
        assert _job(f"{memory}_scored").needs == (f"{memory}_calibrated",)

    def test_the_screened_stage_2_is_the_screens_own_and_on_file(self):
        train, chosen, _ = screen.screened("official")
        assert _job(train.name) == train and _job(chosen.name) == chosen


class TestJrdbsStage2:
    def test_it_is_phase_4s_seed_0_but_for_the_paste(self):
        jrdb = _job(f"{phase4.JRDB_NAME}_paste_s0")
        reference = phase4.jrdb(0)[0][0]
        assert _unpasted(jrdb.cli) == _renamed(reference.cli, f"{phase4.JRDB_NAME}_s0", f"{phase4.JRDB_NAME}_paste_s0")
        assert jrdb.needs == ()


class TestTheQueue:
    def test_it_validates_and_runs_every_job_after_what_it_reads(self):
        validate(q.JOBS)

    def test_its_files_are_its_own(self):
        theirs = {p for queue in (phase4.JOBS, combined.JOBS, full_recipe.JOBS) for j in queue for p in j.outputs}
        new = [j for j in q.JOBS if j.name not in {j.name for j in screen.JOBS}]
        assert new and not {p for j in new for p in j.outputs} & theirs
