"""Sixth-Sense's memory trained on the full circle, its loss inside the camera's window, screened at one seed (owner,
2026-12-04).

The memory is phase 4's in everything but what it reads: the `sixth-sense-window` dataset, the full circle with the
crop's labels, from the crop-trained stage 2 and its fold networks wrapped round the circle. It is read where phase 4's
read it -- inside the window, on the tracker's labels there, and over the full circle -- beside stage 2 alone and phase
4's own memory on the same wrapped network, so the new scorer is checked against `sixth_sense_window.py`'s figures."""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_phase4 as p4  # noqa: E402
import queue_sixth_sense_features as features  # noqa: E402
import queue_sixth_sense_window_memory as q  # noqa: E402
from train_takheliped import build_parser  # noqa: E402

IGNORED = {"out_dir", "stage2", "fold_stage2"}


def parsed(cli):
    assert cli[0] == "train_takheliped.py"
    return vars(build_parser().parse_args(list(cli[1:])))


def flag(job, name):
    return job.cli[job.cli.index(name) + 1]


def test_the_memory_is_phase_4_s_seed_but_for_what_it_reads():
    _, theirs = p4.sixth_sense(q.SEED)
    mine, base = parsed(q.MEMORY_JOB.cli), parsed(theirs.cli)
    assert {k for k in mine if k not in IGNORED and mine[k] != base[k]} == {"dataset"}
    assert mine["dataset"] == "sixth-sense-window" and mine["candidate_features"] is False


def test_it_learns_from_the_crop_trained_networks_wrapped_round_the_circle():
    _, theirs = p4.sixth_sense(q.SEED)
    mine, base = parsed(q.MEMORY_JOB.cli), parsed(theirs.cli)
    assert mine["stage2"] == base["stage2"].with_name(p4.WRAPPED)
    assert mine["fold_stage2"] == [p.with_name(p4.WRAPPED) for p in base["fold_stage2"]]
    stamped = {out for j in q.JOBS if j.cli[0] == "stamp_circular.py" for out in j.outputs}
    assert stamped >= {mine["stage2"], *mine["fold_stage2"]}
    assert set(q.MEMORY_JOB.needs) == {j.name for j in q.JOBS if j.cli[0] == "stamp_circular.py"}


def test_the_seed_the_features_screen_reads():
    assert q.SEED == features.SEED == 1


def test_stage_2_alone_and_both_memories_are_read_inside_the_window_on_both_label_sources_and_on_the_circle():
    scores = [j for j in q.JOBS if j.cli[:2] == ("train_takheliped.py", "score")]
    read = {(flag(j, "--dataset"), flag(j, "--memory") if "--memory" in j.cli else None) for j in scores}
    views = {"sixth-sense-window", "sixth-sense-window-tracker", "sixth-sense-circle"}
    assert read == {(v, m) for v in views for m in (None, str(q.WINDOW_MEMORY), str(q.PHASE4_MEMORY))}
    assert all(Path(flag(j, "--stage2")) == q.STAGE2 for j in scores)


def test_the_new_memory_gets_the_window_reading_and_the_circle_s_ranking():
    for script in ("sixth_sense_window.py", "sixth_sense_ranking.py"):
        jobs = [j for j in q.JOBS if j.cli[0] == script]
        assert [flag(j, "--memory") for j in jobs] == [str(q.WINDOW_MEMORY)] and Path(flag(jobs[0], "--stage2")) == q.STAGE2
    ranking = next(j for j in q.JOBS if j.cli[0] == "sixth_sense_ranking.py")
    assert flag(ranking, "--dataset") == "sixth-sense-circle"


def test_only_the_new_memory_is_calibrated():
    calibrations = [j for j in q.JOBS if j.cli[0] == "calibrate_rescore.py"]
    assert [flag(j, "--memory") for j in calibrations] == [str(q.WINDOW_MEMORY)]
    assert Path(flag(calibrations[0], "--stage2")) == q.STAGE2


def test_its_files_are_its_own():
    stamps = [j for j in q.JOBS if j.cli[0] == "stamp_circular.py"]
    names = [j.name for j in q.JOBS if j not in stamps]
    assert len(names) == len(set(names)) and not set(names) & {j.name for j in [*p4.JOBS, *features.JOBS]}
    outputs = [out for j in q.JOBS if j not in stamps for out in j.outputs]
    assert len(outputs) == len(set(outputs)) and all("window_memory" in str(out) or "_window_oof_" in str(out) for out in outputs)
