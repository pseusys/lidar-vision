"""TAKHeLiPeD's seeds on every sub-row of the comparison table: each job must be the run its sub-row's seed 0 was, or
the run the row above it settled on, in everything but its seed and its own names, and read the way that run was read.

- FROG `balanced` seeds 1-2: seed 0's full stage 2 (`queue_balanced.py`), then phase 4's fold networks and memory with
  the partition, read as phase 4 read seed 0.
- DROW `balanced` with the range paste at seeds 0-2: seed 0's `balanced` runs (`queue_drow_balanced.py`) with the paste,
  the full stage 2 being the paste screen's own (`queue_drow_paste.py`).
- Sixth-Sense `balanced` and `geometry-balanced` at seeds 0-2: phase 4's crop networks, wrapped round the circle, and
  the memory trained on the full circle as official's seeds were (`queue_sixth_sense_window_memory.py`), read on the
  stall-unscored test the owner chose for Sixth-Sense.
"""
import subprocess
import sys
from pathlib import Path

import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_balanced as frog_seed0  # noqa: E402
import queue_drow_balanced as drow_seed0  # noqa: E402
import queue_drow_paste as paste  # noqa: E402
import queue_phase4 as phase4  # noqa: E402
import queue_sixth_sense_window_memory as window  # noqa: E402
import queue_sixth_sense_window_seeds as window_seeds  # noqa: E402
import queue_sub_row_seeds as q  # noqa: E402
from run_queue import validate  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

DROW = phase4.DROW_NAME
PASTE = ("--paste", "0.5")
SIXTH_SENSE = {"balanced": "sixth_sense_balanced_field_k5_enclose", "geometry-balanced": "sixth_sense_geometry_field_k5_enclose"}
#: What a Sixth-Sense memory's arguments may differ in from official's: its networks, its seed, where it writes, its partition.
OWN = {"out_dir", "stage2", "fold_stage2", "seed", "frog_mode", "memory", "out"}


def _job(name):
    matches = [j for j in q.JOBS if j.name == name]
    assert len(matches) == 1, f"{name}: {len(matches)} jobs"
    return matches[0]


def _renamed(values, *pairs):
    out = tuple(values)
    for old, new in pairs:
        out = tuple(str(v).replace(old, new) for v in out)
    return out


def _parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def _differences(cli, reference):
    mine, base = _parsed(cli), _parsed(reference)
    return {k for k in set(mine) | set(base) if mine.get(k) != base.get(k)} - OWN


def test_the_seeds_are_the_agreed_ones():
    assert q.FROG_SEEDS == (1, 2)
    assert q.DROW_SEEDS == (0, 1, 2)
    assert q.SIXTH_SENSE_SEEDS == (0, 1, 2)
    assert set(q.SIXTH_SENSE_PARTITIONS) == {"balanced", "geometry-balanced"}


# ---- FROG `balanced`
def test_frog_each_seed_trains_seed_0s_full_stage_2_but_for_its_seed():
    [reference] = [j for j in frog_seed0.JOBS if j.name == "stage2"]
    for seed in q.FROG_SEEDS:
        job = _job(f"balanced_stage2_s{seed}")
        expected = list(_renamed(reference.cli, ("balanced_stage2_s0", f"balanced_stage2_s{seed}")))
        expected[expected.index("--seed") + 1] = str(seed)
        assert job.cli == tuple(expected)
        assert job.outputs == (q.CHECKPOINTS / f"balanced_stage2_s{seed}" / "step2_results.json",)


def test_frog_each_full_stage_2_is_averaged_on_its_own_partition():
    [reference] = [j for j in frog_seed0.JOBS if j.name == "stage2_avg"]
    for seed in q.FROG_SEEDS:
        job = _job(f"balanced_stage2_s{seed}_avg")
        assert job.cli == _renamed(reference.cli, ("balanced_stage2_s0", f"balanced_stage2_s{seed}"))
        assert job.needs == (f"balanced_stage2_s{seed}",)


def test_frog_folds_and_memory_are_phase_4s_with_the_partition():
    for seed in q.FROG_SEEDS:
        jobs, memory = phase4.frog(seed, "balanced", f"balanced_stage2_s{seed}", "frog_balanced_rec")
        for reference in jobs:
            assert _job(reference.name) == reference
        mine = _job(memory.name)
        assert mine.cli == memory.cli
        assert set(mine.needs) == {*memory.needs, f"balanced_stage2_s{seed}_avg"}


def test_frog_each_seed_is_read_as_phase_4_read_seed_0():
    seed0 = phase4.BALANCED_FROG
    for seed in q.FROG_SEEDS:
        memory = seed0.replace("_s0", f"_s{seed}")
        for suffix, readings in (("calibrated", phase4.CALIBRATION), ("phantoms", phase4.PHANTOMS), ("scored", phase4.SCORES)):
            [reference] = [j for j in readings if j.name == f"{seed0}_{suffix}"]
            job = _job(f"{memory}_{suffix}")
            assert job.cli == _renamed(reference.cli, ("phase4_", "sub_row_"), (seed0, memory),
                                       ("balanced_stage2_s0", f"balanced_stage2_s{seed}"))
        assert _job(f"{memory}_calibrated").needs == (memory,)
        assert _job(f"{memory}_phantoms").needs == _job(f"{memory}_scored").needs == (f"{memory}_calibrated",)


# ---- DROW `balanced` with the range paste
def _drow_seed(seed):
    return ((f"{DROW}_bal_", f"{DROW}_bal_paste_"), ("_s0", f"_s{seed}"), ("phase4_", "sub_row_"))


def test_drow_the_full_stage_2_and_its_val_choice_are_the_paste_screens():
    for seed in q.DROW_SEEDS:
        train, chosen, _ = paste.screened("balanced", seed)
        assert _job(train.name) == train and _job(chosen.name) == chosen


def test_drow_the_day_folds_are_seed_0s_balanced_folds_with_the_paste():
    for seed in q.DROW_SEEDS:
        for k in range(2):
            reference = next(j for j in drow_seed0.TRAINING if j.name == f"{DROW}_bal_day{k}_s0")
            job = _job(f"{DROW}_bal_paste_day{k}_s{seed}")
            i = job.cli.index("--paste")
            assert job.cli[i:i + 2] == PASTE
            without = job.cli[:i] + job.cli[i + 2:]
            expected = list(_renamed(reference.cli, *_drow_seed(seed)))
            expected[expected.index("--seed") + 1] = str(seed)
            assert without == tuple(expected)


def test_drow_val_chooses_each_folds_weights_as_seed_0s_were_chosen():
    for seed in q.DROW_SEEDS:
        for k in range(2):
            reference = next(j for j in drow_seed0.CHOSEN if j.name == f"{DROW}_bal_day{k}_s0_val_chosen")
            job = _job(f"{DROW}_bal_paste_day{k}_s{seed}_val_chosen")
            assert job.cli == _renamed(reference.cli, *_drow_seed(seed))
            assert job.needs == _renamed(reference.needs, *_drow_seed(seed))


def test_drow_the_memory_is_seed_0s_balanced_memory_on_the_pasted_networks():
    for seed in q.DROW_SEEDS:
        reference = drow_seed0.MEMORY_JOB
        job = _job(f"{DROW}_bal_paste_day_oof_nofeat_slots64_stage3_s{seed}")
        expected = list(_renamed(reference.cli, *_drow_seed(seed)))
        expected[expected.index("--seed") + 1] = str(seed)
        assert job.cli == tuple(expected)
        assert "--paste" not in job.cli
        assert job.needs == _renamed(reference.needs, *_drow_seed(seed))


def test_drow_each_seed_is_calibrated_scored_and_read_per_class_as_seed_0_was():
    for seed in q.DROW_SEEDS:
        memory = f"{DROW}_bal_paste_day_oof_nofeat_slots64_stage3_s{seed}"
        for reference in (drow_seed0.CALIBRATION, drow_seed0.SCORE, drow_seed0.CLASSES):
            job = _job(_renamed((reference.name,), *_drow_seed(seed))[0])
            assert job.cli == _renamed(reference.cli, *_drow_seed(seed))
            assert job.needs == _renamed(reference.needs, *_drow_seed(seed))
        assert _job(f"{memory}_scored").needs == (f"{memory}_calibrated",)


# ---- Sixth-Sense `balanced` and `geometry-balanced`
def test_sixth_sense_each_seed_trains_phase_4s_crop_networks_on_its_partition():
    for partition, name in SIXTH_SENSE.items():
        flags = (*phase4.SIXTH_SENSE, "--frog-mode", partition)
        for seed in q.SIXTH_SENSE_SEEDS:
            networks, _ = phase4.sixth_sense(seed, name=name, flags=flags)
            for reference in networks:
                assert _job(reference.name) == reference


def test_sixth_sense_no_memory_is_trained_on_the_crop():
    for job in q.JOBS:
        if job.cli[:2] == ("train_takheliped.py", "step3a") and "sixth-sense" in " ".join(job.cli):
            assert job.cli[job.cli.index("--dataset") + 1] == "sixth-sense-window"


def _memory(partition, seed):
    return _job(f"{SIXTH_SENSE[partition]}_window_oof_nofeat_long_slots64_stage3_s{seed}")


def test_sixth_sense_every_network_is_wrapped_before_the_memory_trains():
    for partition in SIXTH_SENSE:
        for seed in q.SIXTH_SENSE_SEEDS:
            memory = _memory(partition, seed)
            args = _parsed(memory.cli)
            stamps = [_job(n) for n in memory.needs]
            assert all(j.cli[0] == "stamp_circular.py" for j in stamps)
            assert {out for j in stamps for out in j.outputs} == {args["stage2"], *args["fold_stage2"]}
            for stamp in stamps:
                run = Path(stamp.cli[1]).parent
                assert stamp.cli == ("stamp_circular.py", str(run / phase4.BEST))
                assert stamp.needs == (run.name,)


def test_sixth_sense_the_memory_is_officials_full_circle_memory_on_its_partition():
    for partition in SIXTH_SENSE:
        for seed in q.SIXTH_SENSE_SEEDS:
            memory, reference = _memory(partition, seed), window.window_memory(seed).training
            assert _differences(memory.cli, reference.cli) == set()
            args = _parsed(memory.cli)
            assert args["frog_mode"] == partition and args["seed"] == seed
            assert args["dataset"] == "sixth-sense-window"
            assert all(SIXTH_SENSE[partition] in str(p) and f"_s{seed}" in str(p) for p in (args["stage2"], *args["fold_stage2"]))


def test_sixth_sense_each_memory_is_calibrated_as_officials_were():
    for partition in SIXTH_SENSE:
        for seed in q.SIXTH_SENSE_SEEDS:
            memory = _memory(partition, seed)
            job = _job(f"{memory.name}_calibrated")
            reference = window.window_memory(seed).calibration
            assert job.cli[0] == reference.cli[0] == "calibrate_rescore.py"
            assert job.cli[-1] == "--write" and job.needs == (memory.name,)
            assert job.cli[job.cli.index("--memory") + 1] == str(phase4.memory_of(memory.name))
            assert job.cli[job.cli.index("--stage2") + 1] == str(_parsed(memory.cli)["stage2"])


#: Each partition's reading: the view official's seeds were read in for it, and the stall variant of its test.
READ = {"balanced": ("circle", "sixth-sense-circle"), "geometry-balanced": ("window_tracker", "sixth-sense-window-tracker")}


def test_sixth_sense_each_partition_is_read_whole_and_by_stage_2_on_its_stall_unscored_test():
    for partition, (view, dataset) in READ.items():
        for seed in q.SIXTH_SENSE_SEEDS:
            memory = _memory(partition, seed)
            official = {j.name: j for j in window.window_memory(seed).scores}
            for what, whole in (("window_trained", True), ("stage2", False)):
                reference = window_seeds.on_the_chosen_test(official[f"sixth_sense_window_memory_score_{view}_{what}_s{seed}"])
                [job] = [j for j in q.JOBS if j.cli[:2] == ("train_takheliped.py", "score") and SIXTH_SENSE[partition] in j.name
                         and f"_{view}_" in j.name and j.name.endswith(f"_{'whole' if whole else 'stage2'}_s{seed}")]
                assert _differences(job.cli, reference.cli) == set()
                args = _parsed(job.cli)
                assert args["dataset"] == dataset and args["frog_mode"] == f"{partition}-stall-unscored"
                assert args["stage2"] == _parsed(memory.cli)["stage2"]
                assert (args["memory"] == phase4.memory_of(memory.name)) if whole else args["memory"] is None
                assert job.needs == ((f"{memory.name}_calibrated",) if whole else (f"{SIXTH_SENSE[partition]}_s{seed}_circular",))


# ---- the queue as a whole
def test_no_job_times_anything():
    """Every speed comes from the comparison's one matched session at the end of phase 5 (`speed_session.py`)."""
    assert not [j for j in q.JOBS if "latency" in " ".join(j.cli) or "latency" in j.name]


def test_every_reading_writes_a_file_of_its_own():
    outputs = [out for j in q.JOBS for out in j.outputs]
    assert len(outputs) == len(set(outputs))
    for job in q.JOBS:
        if "--out" in job.cli and job.cli[0] != "train_takheliped.py" or job.cli[:2] == ("train_takheliped.py", "score"):
            out = Path(job.cli[job.cli.index("--out") + 1])
            assert out.parent == q.RESULTS and out.name.startswith("sub_row_")


def test_the_gate_is_phase_4s():
    assert q.GATE == phase4.GATE


def test_the_queue_validates():
    validate(q.JOBS)


def _shape(cli):
    """A command with its paths and numbers blanked: the flags and the choices it passes are what argparse checks."""
    return tuple("<path>" if ("\\" in a or "/" in a) else "<n>" if a.replace(".", "", 1).isdigit() else a for a in cli)


#: One job per command shape: 110 `--help` runs would import torch 110 times to check the same few dozen commands.
SHAPES = {}
for _job_ in q.JOBS:
    SHAPES.setdefault(_shape(_job_.cli), _job_)


@pytest.mark.parametrize("name", sorted(j.name for j in SHAPES.values()))
def test_every_command_shape_parses_with_its_own_scripts_arguments(name):
    """`--help` goes last: argparse checks every option before it, so an unknown flag or choice fails here and not three
    attempts into the queue (`memory/long-running-tasks.md`)."""
    job = _job(name)
    result = subprocess.run([sys.executable, *job.cli, "--help"], cwd=job.cwd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
