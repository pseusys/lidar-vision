"""DROW's `balanced` partition trained and read as phase 4 trained and read `geometry-balanced` (decided 2026-12-04).

The new partition is geometry- and label-balanced; everything else -- the recipe, the fold networks, the val pick, the
memory and the readings -- has to be `geometry-balanced`'s, so the two differ in the partition alone.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_drow_balanced as q  # noqa: E402
import queue_phase4 as p4  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = {"out_dir", "stage2", "fold_stage2", "init"}


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def p4_job(name):
    return next(j for j in p4.JOBS if j.name == name)


def mine(name):
    return next(j for j in q.JOBS if j.name == name)


def test_every_network_is_geometry_balanced_s_but_for_its_partition():
    for suffix in ("_s0", "_day0_s0", "_day1_s0"):
        new, old = parsed(mine(f"{q.NAME}{suffix}").cli), parsed(p4_job(f"{p4.DROW_NAME}_gb{suffix}").cli)
        assert {k for k in new if k not in IGNORED and new[k] != old[k]} == {"frog_mode"}
        assert new["frog_mode"] == "balanced-densified"


def test_the_memory_is_geometry_balanced_s_but_for_its_partition():
    new, old = parsed(mine(q.MEMORY).cli), parsed(p4_job(p4.BALANCED_DROW).cli)
    assert {k for k in new if k not in IGNORED and new[k] != old[k]} == {"frog_mode"}
    assert (new["frog_mode"], new["seed"], new["slots"], new["candidate_features"]) == ("balanced-densified", 0, 64, False)


def test_it_is_read_as_geometry_balanced_was_calibrated_scored_and_per_class():
    readings = {j.cli[0]: j for j in q.JOBS if j.cli[0] in ("calibrate_rescore.py", "merge_radius_sweep.py") or j.cli[:2] == ("train_takheliped.py", "score")}
    assert set(readings) == {"calibrate_rescore.py", "merge_radius_sweep.py", "train_takheliped.py"}
    score = readings["train_takheliped.py"]
    assert score.needs == (f"{q.MEMORY}_calibrated",) and score.cli[score.cli.index("--frog-mode") + 1] == "balanced-densified"
    classes = readings["merge_radius_sweep.py"]
    assert classes.cli[classes.cli.index("--frog-mode") + 1] == "balanced"
    assert tuple(classes.cli[classes.cli.index("--score-at") + 1:][:len(p4.DROW_DECODE)]) == p4.DROW_DECODE
    assert all(str(p4.RESULTS) in str(out) for j in readings.values() for out in j.outputs)


def test_the_gate_is_phase_4_s():
    assert q.GATE is p4.GATE
