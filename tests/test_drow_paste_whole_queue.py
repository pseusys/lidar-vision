"""DROW's whole detector with the range paste over seeds 1-4: each job must be phase 4's run for the same seed in
everything but the paste and its own names, read as phase 4 read it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_combined_drow as combined  # noqa: E402
import queue_drow_paste as screen  # noqa: E402
import queue_drow_paste_whole as q  # noqa: E402
import queue_phase4 as phase4  # noqa: E402
from run_queue import validate  # noqa: E402

NAME = combined.NAME
PASTE = ("--paste", "0.5")
SEEDS = (1, 2, 3, 4)


def _unpasted(cli):
    """`cli` without its `--paste` and the value after it."""
    i = cli.index("--paste")
    assert cli[i:i + 2] == PASTE
    return cli[:i] + cli[i + 2:]


def _renamed(cli, old=f"{NAME}_", new=f"{NAME}_paste_"):
    return tuple(s.replace(old, new) for s in cli)


def _job(name):
    return next(j for j in q.JOBS if j.name == name)


def _reference(seed, name):
    jobs, memory = phase4.drow(seed)
    return next(j for j in (*jobs, memory) if j.name == name)


def test_it_covers_seeds_1_to_4_as_phase_4_did():
    assert q.SEEDS == SEEDS == phase4.SEEDS["drow"]


def test_each_stage_2_is_phase_4s_but_for_the_paste():
    for seed in SEEDS:
        for run in (f"{NAME}_s{seed}", *(f"{NAME}_day{k}_s{seed}" for k in range(2))):
            job, reference = _job(run.replace(f"{NAME}_", f"{NAME}_paste_")), _reference(seed, run)
            assert _unpasted(job.cli) == _renamed(reference.cli)
            assert job.outputs == tuple(Path(_renamed((str(p),))[0]) for p in reference.outputs)


def test_val_chooses_each_runs_weights_as_phase_4_chose_them():
    for seed in SEEDS:
        for run in (f"{NAME}_s{seed}", *(f"{NAME}_day{k}_s{seed}" for k in range(2))):
            job, reference = _job(f"{run}_val_chosen".replace(f"{NAME}_", f"{NAME}_paste_")), _reference(seed, f"{run}_val_chosen")
            assert job.cli == _renamed(reference.cli)
            assert job.needs == _renamed(reference.needs)


def test_the_memory_is_phase_4s_on_the_pasted_stage_2s():
    for seed in SEEDS:
        memory, reference = _job(f"{NAME}_paste_day_oof_nofeat_slots64_stage3_s{seed}"), phase4.drow(seed)[1]
        assert memory.cli == _renamed(reference.cli)
        assert "--paste" not in memory.cli
        assert memory.needs == _renamed(reference.needs)


def test_it_is_calibrated_and_scored_as_phase_4_read_each_seed():
    for seed in SEEDS:
        memory, reference = f"{NAME}_paste_day_oof_nofeat_slots64_stage3_s{seed}", phase4.drow_stage3_name(seed)
        for suffix, readings in (("calibrated", phase4.CALIBRATION), ("scored", phase4.SCORES)):
            job = _job(f"{memory}_{suffix}")
            expected = next(j for j in readings if j.name == f"{reference}_{suffix}")
            assert job.cli == _renamed(_renamed(expected.cli, "phase4_", "paste_"))
        assert _job(f"{memory}_calibrated").needs == (memory,)
        assert _job(f"{memory}_scored").needs == (f"{memory}_calibrated",)


def test_the_screened_stage_2s_are_the_screens_own_and_on_file():
    for seed in SEEDS:
        train, chosen, _ = screen.screened("official", seed)
        assert _job(train.name) == train and _job(chosen.name) == chosen


def test_the_queue_validates():
    validate(q.JOBS)
