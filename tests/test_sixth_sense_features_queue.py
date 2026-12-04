"""The memory reading stage 2's decoder features on Sixth-Sense, screened at one seed (owner, 2026-12-04).

A memory that reads the features learns only the networks that produced them, so it is trained out of fold as phase
4's is and served by fold network 0. Everything it is compared with is read on that same network: fold 0 alone, and
phase 4's featureless memory, which serves any stage 2 -- so the two memories differ in the features alone."""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_phase4 as p4  # noqa: E402
import queue_sixth_sense_features as q  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = {"out_dir", "stage2"}


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def flag(job, name):
    return job.cli[job.cli.index(name) + 1]


def test_the_memory_is_phase_4_s_seed_but_for_the_features_and_the_network_serving_it():
    _, theirs = p4.sixth_sense(q.SEED)
    mine, base = parsed(q.MEMORY_JOB.cli), parsed(theirs.cli)
    assert {k for k in mine if k not in IGNORED and mine[k] != base[k]} == {"candidate_features"}
    assert mine["candidate_features"] is True and base["candidate_features"] is False
    assert mine["stage2"] == q.FOLD0 and mine["stage2"] in mine["fold_stage2"]


def test_one_seed_the_one_still_losing_inside_the_window_and_on_the_circle():
    """Seed 1 loses 9.5 pp inside the window and 5.1 on the circle, where seeds 0 and 2 are near even or gaining."""
    assert q.SEED == 1


def test_every_reading_is_served_by_fold_0():
    readings = [j for j in q.JOBS if j.cli[0] in ("train_takheliped.py", "sixth_sense_window.py", "sixth_sense_ranking.py")
                and j is not q.MEMORY_JOB]
    assert readings and all(Path(flag(j, "--stage2")) in (q.FOLD0, q.FOLD0_CIRCULAR) for j in readings)


def test_stage_2_alone_and_both_memories_are_read_on_the_crop_the_tracker_and_the_circle():
    scores = [j for j in q.JOBS if j.cli[:2] == ("train_takheliped.py", "score")]
    read = {(flag(j, "--dataset"), flag(j, "--memory") if "--memory" in j.cli else None) for j in scores}
    views = {"sixth-sense", "sixth-sense-tracker", "sixth-sense-circle"}
    assert read == {(v, m) for v in views for m in (None, str(q.FEATURES), str(q.FEATURELESS))}
    assert all(Path(flag(j, "--stage2")) == (q.FOLD0_CIRCULAR if flag(j, "--dataset") == "sixth-sense-circle" else q.FOLD0)
               for j in scores)


def test_both_memories_get_the_window_reading_and_the_ranking_split():
    for script in ("sixth_sense_window.py", "sixth_sense_ranking.py"):
        memories = sorted(flag(j, "--memory") for j in q.JOBS if j.cli[0] == script)
        assert set(memories) == {str(q.FEATURES), str(q.FEATURELESS)}


def test_only_the_new_memory_is_calibrated():
    """`--write` stores the fit in the memory's checkpoint: phase 4's must keep the one fitted on its own stage 2."""
    calibrations = [j for j in q.JOBS if j.cli[0] == "calibrate_rescore.py"]
    assert [flag(j, "--memory") for j in calibrations] == [str(q.FEATURES)]
    assert flag(calibrations[0], "--stage2") == str(q.FOLD0)


def test_its_files_are_its_own():
    names = [j.name for j in q.JOBS]
    assert len(names) == len(set(names)) and not set(names) & {j.name for j in p4.JOBS}
    outputs = [out for j in q.JOBS for out in j.outputs]
    assert len(outputs) == len(set(outputs))
    assert all("fold0" in str(out) or "_oof_feat_" in str(out) for out in outputs)
