"""Sixth-Sense's memory trained on the full circle, finalised on seeds 0 and 2, every reading on the test the owner chose
(2026-12-06: `-stall-unscored` reports Sixth-Sense's test).

Each seed's memory is seed 1's in everything but its seed and its networks; each reading is seed 1's on the
`official-stall-unscored` test, filed where the stall queue filed seed 1's; a reading whose released command the stall
queue already re-read is not run twice; and every job still waits on what it read."""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_sixth_sense_stall as stall  # noqa: E402
import queue_sixth_sense_window_memory as seed1  # noqa: E402
import queue_sixth_sense_window_seeds as q  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = {"out_dir", "stage2", "fold_stage2", "seed"}
VARIANT = "official-stall-unscored"


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def flag(job, name):
    return job.cli[job.cli.index(name) + 1]


def of_seed(seed, script=None):
    jobs = [j for j in q.JOBS if f"_s{seed}" in j.name]
    return [j for j in jobs if j.cli[0] == script] if script else jobs


def test_seed_1s_queue_is_the_same_function_at_seed_1():
    assert seed1.JOBS == seed1.window_memory(1).jobs


def test_seeds_0_and_2():
    assert q.SEEDS == (0, 2)


def test_each_memory_is_seed_1s_but_for_its_seed_and_networks():
    base = parsed(seed1.MEMORY_JOB.cli)
    for seed in q.SEEDS:
        [job] = [j for j in of_seed(seed, "train_takheliped.py") if j.cli[1] == "step3a"]
        mine = parsed(job.cli)
        assert {k for k in mine if k not in IGNORED and mine[k] != base[k]} == set()
        assert mine["seed"] == seed and f"_s{seed}" in str(mine["stage2"])
        assert all(f"_s{seed}" in str(p) for p in mine["fold_stage2"])


def test_both_fold_networks_and_the_full_one_are_wrapped_before_the_memory_trains():
    for seed in q.SEEDS:
        stamps = of_seed(seed, "stamp_circular.py")
        [memory] = [j for j in of_seed(seed, "train_takheliped.py") if j.cli[1] == "step3a"]
        args = parsed(memory.cli)
        assert {out for j in stamps for out in j.outputs} == {args["stage2"], *args["fold_stage2"]}
        assert set(memory.needs) == {j.name for j in stamps}


def test_every_reading_is_on_the_test_the_owner_chose_filed_beside_seed_1s():
    readings = [j for j in q.JOBS if j.cli[0] in ("train_takheliped.py", "memory_ranking.py") and j.cli[1] != "step3a"]
    assert readings and all(flag(j, "--frog-mode") == VARIANT for j in readings)
    assert all(out.parent == stall.OUT and out.stem.endswith("_stall_unscored") for j in readings for out in j.outputs)


def test_each_seed_reads_what_seed_1_read_less_what_the_stall_queue_already_read():
    done = set(stall.released())
    for seed in q.SEEDS:
        window = seed1.window_memory(seed)
        expected = {stall.re_read(j, "stall-unscored").outputs for j in window.scores if stall._without(j.cli, "--out") not in done}
        scores = [j for j in of_seed(seed, "train_takheliped.py") if j.cli[1] == "score"]
        assert {j.outputs for j in scores} == expected
        read = {(flag(j, "--dataset"), "--memory" in j.cli) for j in scores}
        assert ("sixth-sense-circle", False) not in read and ("sixth-sense-window", False) in read
        assert len(scores) == 7


def test_what_is_left_out_is_the_circles_stage_2_and_phase_4_reading_which_the_stall_queue_read_on_this_test():
    done, read = stall.released(), {out for j in stall.JOBS for out in j.outputs}
    for seed in q.SEEDS:
        window = seed1.window_memory(seed)
        skipped = [j for j in window.scores if stall._without(j.cli, "--out") in done]
        assert {(flag(j, "--dataset"), flag(j, "--memory") if "--memory" in j.cli else None) for j in skipped} == \
               {("sixth-sense-circle", None), ("sixth-sense-circle", str(window.phase4))}
        assert all(stall.re_read(done[stall._without(j.cli, "--out")], "stall-unscored").outputs[0] in read for j in skipped)


def test_readings_wait_on_the_calibrated_memory_and_the_wrapped_network():
    for seed in q.SEEDS:
        window = seed1.window_memory(seed)
        [calibration] = of_seed(seed, "calibrate_rescore.py")
        [full_stamp] = [j for j in of_seed(seed, "stamp_circular.py") if window.stage2 in j.outputs]
        for job in of_seed(seed):
            if job.cli[0] == "memory_ranking.py" or job.cli[1] == "score":
                assert (calibration.name in job.needs) == (flag(job, "--memory") == str(window.memory) if "--memory" in job.cli else False)
            if job.cli[1] == "score":
                assert full_stamp.name in job.needs


def test_seed_1_gets_its_ranking_on_this_test_too():
    [ranking] = of_seed(1, "memory_ranking.py")
    assert flag(ranking, "--memory") == str(seed1.WINDOW_MEMORY) and flag(ranking, "--dataset") == "sixth-sense-circle"


def test_its_files_are_its_own():
    names = [j.name for j in q.JOBS]
    others = {j.name for j in [*stall.JOBS, *seed1.JOBS]}
    assert len(names) == len(set(names))
    assert not (set(names) - {j.name for j in q.JOBS if j.cli[0] == "stamp_circular.py"}) & others
    outputs = [out for j in q.JOBS for out in j.outputs]
    assert len(outputs) == len(set(outputs))
