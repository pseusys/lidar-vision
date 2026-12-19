"""The comparison table's one matched speed session (decided 2026-12-14, `memory/interpreting-evaluation.md`, "The
comparison table's speeds"): every run it times, in which build, how its rounds are ordered, what a busy host or two
disagreeing rounds cost, and how a cell is read from its runs."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_phase4 as phase4  # noqa: E402
import queue_sub_row_seeds as sub_rows  # noqa: E402
import speed_session as s  # noqa: E402

REPO = UTILS.parent
STOCK = REPO / ".venv-ort-dml" / "Scripts" / "python.exe"
ROCM = REPO / ".venv" / "Scripts" / "python.exe"


def _ours(row, device):
    return [r for r in s.RUNS if r.column == "TAKHeLiPeD" and r.row == row and r.device == device]


def _arg(run, flag):
    return run.args[run.args.index(flag) + 1]


# ---- what is timed
def test_every_seed_of_every_row_and_sub_row_is_timed_on_both_devices():
    seeds = {"FROG official": 3, "FROG balanced": 3, "DROW official": 5, "DROW balanced": 3, "JRDB": 3,
             "Sixth-Sense official": 3, "Sixth-Sense balanced": 3, "Sixth-Sense geometry-balanced": 3}
    for row, count in seeds.items():
        for device in ("cpu", "gpu"):
            runs = _ours(row, device)
            assert len(runs) == count, (row, device)
            assert len({_arg(r, "--memory") for r in runs}) == count


def test_each_sub_rows_memories_are_the_ones_the_sub_row_queue_trains():
    trained = {j.name for j in sub_rows.JOBS if j.cli[:2] == ("train_takheliped.py", "step3a")}
    timed = {Path(_arg(r, "--memory")).parent.name for r in s.RUNS if r.column == "TAKHeLiPeD" and r.device == "cpu"}
    assert trained <= timed


def test_drow_official_is_timed_on_the_range_pastes_five_seeds():
    for run in _ours("DROW official", "cpu"):
        assert "_paste_" in _arg(run, "--memory") and "_paste_" in _arg(run, "--stage2")


def test_sixth_sense_is_timed_on_the_full_circle_memory_round_the_wrapped_circle():
    for row in ("Sixth-Sense official", "Sixth-Sense balanced", "Sixth-Sense geometry-balanced"):
        for run in _ours(row, "cpu"):
            assert "_window_oof_" in _arg(run, "--memory")
            assert _arg(run, "--stage2").endswith(phase4.WRAPPED)
            assert _arg(run, "--dataset") == "sixth-sense-circle"


def test_frog_balanced_is_timed_on_its_own_test():
    for run in _ours("FROG balanced", "cpu"):
        assert _arg(run, "--frog-mode") == "balanced"


def test_the_third_parties_are_timed_on_every_dataset_they_have_a_cell_on():
    timed = {(r.row, r.column, r.device) for r in s.RUNS if r.column != "TAKHeLiPeD"}
    for row in ("FROG official", "DROW official", "JRDB", "Sixth-Sense official"):
        for column in ("DROW3", "DR-SPAAM streaming", "DR-SPAAM windowed", "LFE-PPN", "LFE-Peaks", "Sixth-Sense's model"):
            assert {(row, column, "cpu"), (row, column, "gpu")} <= timed, (row, column)


def test_the_third_parties_on_sixth_sense_are_timed_round_its_circle():
    for run in s.RUNS:
        if run.row == "Sixth-Sense official" and run.script == "cpu_latency.py":
            assert _arg(run, "--dataset") == "sixth-sense"


def test_sixth_senses_model_elsewhere_is_its_run_on_that_datasets_own_test():
    """Their network trained on FROG, DROW and JRDB, timed on each dataset's test written in their layout, as the
    released model is timed on its own."""
    rows = {"FROG official": "frog", "DROW official": "drow", "JRDB": "jrdb"}
    for run in s.RUNS:
        if run.column == "Sixth-Sense's model" and run.row in rows:
            assert run.script == "sixth_sense_retrain.py" and run.args[0] == "latency"
            assert _arg(run, "--dataset") == rows[run.row]
            assert _arg(run, "--device") == ("cpu" if run.device == "cpu" else "cuda")


def test_the_cpu_rows_run_under_the_stock_wheel_and_the_gpu_rows_under_rocm_but_lfes_graphs():
    for run in s.RUNS:
        if run.device == "cpu":
            assert run.python == STOCK, run.name
        elif run.column.startswith("LFE"):
            assert run.python == STOCK, run.name             # onnxruntime's DirectML provider
        else:
            assert run.python == ROCM, run.name


def test_every_run_is_on_four_threads():
    for run in s.RUNS:
        assert _arg(run, "--threads") == "4", run.name


def test_frames_follow_the_protocol():
    for run in s.RUNS:
        if run.column in ("DR-SPAAM windowed", "Li2Former"):
            assert run.frames == 300, run.name
        elif run.row == "JRDB" and run.column != "TAKHeLiPeD":
            assert run.frames == 900, run.name
        else:
            assert run.frames == 2000, run.name


def test_run_names_are_unique_and_every_round_writes_its_own_file():
    names = [r.name for r in s.RUNS]
    assert len(names) == len(set(names))
    outputs = [s.output(r, k) for r in s.RUNS for k in (1, 2, 3)]
    assert len(outputs) == len(set(outputs))
    assert all(s.SESSION in out.parents for out in outputs)


def test_the_command_puts_frames_and_output_where_each_tool_reads_them():
    for run in s.RUNS:
        python, cli = s.command(run, 2)
        assert python == run.python and cli[0] == run.script
        if run.script == "sixth_sense_baseline.py":
            assert cli[cli.index("--latency") + 1] == str(run.frames)
        else:
            assert cli[cli.index("--frames") + 1] == str(run.frames)
        out = Path(cli[cli.index("--out") + 1])
        assert s.output(run, 2) == (out / s.TRACKING_FILE[run.device] if run.script == "tracking_baselines.py" else out)


def test_the_smoke_is_every_run_at_20_frames_into_a_directory_of_its_own():
    for run in s.RUNS:
        smoke = s.smoke(run)
        assert smoke.frames == 20 and smoke.name == run.name and smoke.python == run.python
        assert s.SMOKE in s.output(smoke, 1).parents and s.SESSION / "smoke" == s.SMOKE


# ---- the rounds
def test_the_cpus_two_rounds_come_first_then_the_gpus_each_second_round_reversed():
    rounds = s.schedule(s.RUNS)
    assert [(device, k) for device, k, _ in rounds] == [("cpu", 1), ("cpu", 2), ("gpu", 1), ("gpu", 2)]
    cpu = [r for r in s.RUNS if r.device == "cpu"]
    gpu = [r for r in s.RUNS if r.device == "gpu"]
    assert rounds[0][2] == cpu and rounds[1][2] == cpu[::-1]
    assert rounds[2][2] == gpu and rounds[3][2] == gpu[::-1]


def _fake_runs(n=3):
    return [s.Run(name=f"r{i}", row="FROG official", column="TAKHeLiPeD", device="cpu", python=STOCK,
                  script="tracking_baselines.py", args=("latency", "--threads", "4"), frames=2000) for i in range(n)]


def test_a_step_that_would_start_on_a_busy_host_goes_to_the_end_of_its_round(tmp_path):
    runs, ran = _fake_runs(), []
    loads = iter([0.02, 0.40, 0.03, 0.05])          # r0 quiet, r1 busy, r2 quiet, r1 quiet at the round's end
    log = s.play(runs, 1, execute=lambda run, k: ran.append(run.name) or 0, load=lambda: next(loads),
                 done=lambda run, k: False, journal=tmp_path / "session.jsonl")
    assert ran == ["r0", "r2", "r1"]
    assert [entry["run"] for entry in log] == ["r0", "r1", "r2", "r1"]
    assert [bool(e.get("deferred")) for e in log] == [False, True, False, False]
    assert len((tmp_path / "session.jsonl").read_text().splitlines()) == 4


def test_a_step_still_busy_at_the_end_of_its_round_runs_and_says_so(tmp_path):
    runs, ran = _fake_runs(1), []
    loads = iter([0.5, 0.5])
    log = s.play(runs, 1, execute=lambda run, k: ran.append(run.name) or 0, load=lambda: next(loads),
                 done=lambda run, k: False, journal=tmp_path / "session.jsonl")
    assert ran == ["r0"] and log[-1]["busy"]


def test_a_step_whose_output_exists_is_not_run_again(tmp_path):
    runs, ran = _fake_runs(2), []
    s.play(runs, 1, execute=lambda run, k: ran.append(run.name) or 0, load=lambda: 0.0,
           done=lambda run, k: run.name == "r0", journal=tmp_path / "session.jsonl")
    assert ran == ["r1"]


# ---- reading the runs
def _tracking(median, p99):
    return {"stage2": {"median": median / 2, "p99": p99 / 2, "mean": 0}, "decode": {"median": 0.1, "p99": 0.2, "mean": 0},
            "memory": {"median": median / 2 - 0.1, "p99": p99 / 2, "mean": 0}, "total": {"median": median, "p99": p99, "mean": 0},
            "device": "cpu", "threads": 4, "frames": 1999}


def test_each_tools_output_is_read_as_its_total_and_phases(tmp_path):
    tracking = tmp_path / "t.json"
    tracking.write_text(json.dumps(_tracking(12.0, 15.0)))
    assert s.measured(tracking, None) == {"median": 12.0, "p99": 15.0, "phases": {"stage2": 6.0, "decode": 0.1, "memory": 5.9}}
    table = tmp_path / "c.json"
    table.write_text(json.dumps({"rows": {"drow": {"phases": {"preprocess": {"median": 300.0}, "network": {"median": 20.0}},
                                                   "total": {"median": 321.0, "p99": 340.0}},
                                          "takheliped": {"total": {"median": 1.0, "p99": 1.0}}}}))
    assert s.measured(table, "drow") == {"median": 321.0, "p99": 340.0, "phases": {"preprocess": 300.0, "network": 20.0}}
    released = tmp_path / "r.json"
    released.write_text(json.dumps({"network": {"median": 5.0, "p99": 6.0}, "suppression": {"median": 0.5, "p99": 0.6},
                                    "total": {"median": 5.5, "p99": 6.5}, "frames": 2000}))
    assert s.measured(released, None) == {"median": 5.5, "p99": 6.5, "phases": {"network": 5.0, "suppression": 0.5}}


def test_a_failed_detector_reads_as_not_measured(tmp_path):
    table = tmp_path / "c.json"
    table.write_text(json.dumps({"rows": {"drow": {"phases": {}, "total": {"median": None, "p99": None}, "failed": "OOM"}}}))
    assert s.measured(table, "drow") is None


def test_a_cell_is_the_median_of_its_runs_medians_over_every_seed_and_round():
    readings = {("FROG official", "TAKHeLiPeD", "cpu"): [
        {"median": 10.0, "p99": 20.0, "phases": {"memory": 4.0}}, {"median": 12.0, "p99": 24.0, "phases": {"memory": 5.0}},
        {"median": 30.0, "p99": 22.0, "phases": {"memory": 6.0}}]}
    [cell] = s.cells(readings).values()
    assert cell["median"] == 12.0 and cell["p99"] == 22.0 and cell["runs"] == 3
    assert cell["phases"] == {"memory": 5.0}
    assert cell["budget_p99"] == pytest.approx(22.0 / s.PERIOD_MS["FROG official"])


def test_the_laser_periods_are_the_protocols():
    assert s.PERIOD_MS["FROG official"] == pytest.approx(25.0, abs=0.01)
    assert s.PERIOD_MS["DROW balanced"] == pytest.approx(78.7, abs=0.05)
    assert s.PERIOD_MS["JRDB"] == pytest.approx(66.7, abs=0.05)
    assert s.PERIOD_MS["Sixth-Sense geometry-balanced"] == 100.0


def test_a_cell_whose_two_rounds_disagree_by_more_than_5_percent_gets_a_third():
    cell, steady = ("DROW official", "TAKHeLiPeD", "cpu"), ("JRDB", "TAKHeLiPeD", "cpu")
    by_round = {cell: {1: [10.0, 10.2], 2: [10.7, 10.9]}, steady: {1: [20.0], 2: [20.9]}}
    assert s.unsteady(by_round) == [cell]


def test_cpu_load_is_a_share_of_the_whole_machine():
    if sys.platform != "win32":
        pytest.skip("GetSystemTimes is Windows'")
    busy = s.cpu_busy(0.2)
    assert 0.0 <= busy <= 1.0


def _shape(cli):
    """A command with its paths and numbers blanked: the flags and the choices it passes are what argparse checks."""
    return tuple("<path>" if ("\\" in a or "/" in a) else "<n>" if a.replace(".", "", 1).isdigit() else a for a in cli)


SHAPES = {}
for _run_ in s.RUNS:
    SHAPES.setdefault(_shape(s.command(_run_, 1)[1]), _run_)


@pytest.mark.parametrize("name", sorted(r.name for r in SHAPES.values()))
def test_every_command_shape_parses_with_its_own_scripts_arguments(name):
    """`--help` goes last, so the tool's own parser checks every option the session passes it, under the runner's
    interpreter: the session's two builds run the same scripts."""
    [run] = [r for r in s.RUNS if r.name == name]
    result = subprocess.run([sys.executable, *s.command(run, 1)[1], "--help"], cwd=UTILS, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
