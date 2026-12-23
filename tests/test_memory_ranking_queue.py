"""The memory's ranking read on DROW, FROG and JRDB, no training (decided 2026-12-04; scheduled first 2026-12-06).

Each replay reads exactly what phase 4 scored at seed 0 on the dataset's released partition -- its stage 2, its memory,
its partition -- on the test split, so its AP checks against phase 4's `score` before anything is read from it."""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_phase4 as p4  # noqa: E402
import queue_memory_ranking as q  # noqa: E402
from train_takheliped import DATASETS, PARTITIONS  # noqa: E402


def flag(cli, name, default=None):
    return cli[cli.index(name) + 1] if name in cli else default


def test_one_replay_per_dataset_on_its_test():
    assert [flag(j.cli, "--dataset") for j in q.JOBS] == ["drow", "jrdb", "frog"]
    assert all(j.cli[0] == "memory_ranking.py" and flag(j.cli, "--split") == "test" for j in q.JOBS)


def test_each_reads_what_phase_4_scored_at_seed_0_on_the_released_partition():
    scored = {j.name: j for j in p4.JOBS}
    for job in q.JOBS:
        source = scored[q.SCORED[flag(job.cli, "--dataset")]]
        assert source.cli[:2] == ("train_takheliped.py", "score") and "_s0" in source.name
        for name in ("--stage2", "--memory"):
            assert flag(job.cli, name) == flag(source.cli, name)
        assert flag(job.cli, "--dataset") == flag(source.cli, "--dataset", "frog")
        assert flag(job.cli, "--frog-mode") == flag(source.cli, "--frog-mode", "official")
    assert [flag(j.cli, "--frog-mode") for j in q.JOBS] == ["official-densified", "official", "official"]


def test_the_flags_are_ones_the_trainer_knows():
    for job in q.JOBS:
        assert flag(job.cli, "--dataset") in DATASETS and flag(job.cli, "--frog-mode") in PARTITIONS


def test_each_declares_its_reading_the_file_it_writes_last():
    outs = [j.outputs for j in q.JOBS]
    assert all(len(o) == 1 and o[0].suffix == ".json" and Path(flag(j.cli, "--out")) == o[0] for j, o in zip(q.JOBS, outs))
    assert len({o[0] for o in outs}) == len(outs) and all(o[0].name.startswith("memory_ranking_") for o in outs)
    assert not {j.name for j in q.JOBS} & {j.name for j in p4.JOBS} and all(not j.needs for j in q.JOBS)
