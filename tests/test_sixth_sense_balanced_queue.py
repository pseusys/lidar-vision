"""Sixth-Sense's `balanced` partition trained and read as phase 4 trained and read the official one (decided 2026-12-04):
every network and memory phase 4's in everything but the partition, and every reading phase 4's plus the crop against
the head camera's tracker, so the two partitions differ in the split alone."""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_phase4 as p4  # noqa: E402
import queue_sixth_sense_balanced as q  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = {"out_dir", "stage2", "fold_stage2", "init"}


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def test_every_network_and_memory_is_phase_4_s_but_for_its_partition():
    for seed in q.ALL_SEEDS:
        mine_jobs, mine_memory = p4.sixth_sense(seed, name=q.NAME, flags=q.FLAGS)
        theirs_jobs, theirs_memory = p4.sixth_sense(seed)
        for mine, theirs in zip([*mine_jobs, mine_memory], [*theirs_jobs, theirs_memory], strict=True):
            a, b = parsed(mine.cli), parsed(theirs.cli)
            assert {k for k in a if k not in IGNORED and a[k] != b[k]} == {"frog_mode"} and a["frog_mode"] == "balanced"
            assert mine in q.JOBS


def test_one_seed_as_every_second_partition():
    """A new split is a screen: one seed, read and decided on before anything more runs (decided 2026-12-04)."""
    assert q.ALL_SEEDS == (0,)


def test_the_seed_is_read_on_the_crop_the_circle_the_window_and_the_tracker():
    scores = [j for j in q.JOBS if j.cli[:2] == ("train_takheliped.py", "score")]
    assert len(scores) == 6 * len(q.ALL_SEEDS)                  # crop and circle as phase 4, plus the tracker; whole and stage 2
    datasets = {j.cli[j.cli.index("--dataset") + 1] for j in scores}
    assert datasets == {"sixth-sense", "sixth-sense-circle", "sixth-sense-tracker"}
    assert all(j.cli[j.cli.index("--frog-mode") + 1] == "balanced" for j in scores)
    assert sum(j.cli[0] == "sixth_sense_window.py" for j in q.JOBS) == len(q.ALL_SEEDS)
    assert sum(j.cli[0] == "calibrate_rescore.py" for j in q.JOBS) == len(q.ALL_SEEDS)


def test_its_files_are_its_own():
    names = [j.name for j in q.JOBS]
    assert len(names) == len(set(names)) and not set(names) & {j.name for j in p4.JOBS}
    assert all("balanced" in str(out) for j in q.JOBS for out in j.outputs)
