"""The third-party speed queue: every third-party cell of `docs/COMPARISON.md` timed on its own dataset's scans, on the
CPU and on the GPU, DR-SPAAM in the streaming form its authors published as well as the windowed one, the published forms
first and the three hours of windowed DR-SPAAM on the CPU last."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import queue_third_party_speed as q  # noqa: E402
from run_queue import ordered, validate  # noqa: E402

JOBS = {job.name: job for job in q.JOBS}


def _flag(cli, name):
    return cli[cli.index(name) + 1]


def _detectors(job):
    cli = job.cli
    start = cli.index("--detectors") + 1
    end = next((i for i in range(start, len(cli)) if cli[i].startswith("--")), len(cli))
    return set(cli[start:end])


def _timed(dataset, device):
    """Every detector the queue times on this dataset and device, across its jobs."""
    return set().union(*(_detectors(job) for job in q.JOBS if job.cli[0] == "cpu_latency.py"
                         and _flag(job.cli, "--dataset") == dataset and _flag(job.cli, "--device") == device))


def test_the_queue_runs():
    validate(q.JOBS)


def test_it_runs_in_the_order_it_is_written():
    """No job waits on another, so the published forms are timed before the windowed rows however long those take."""
    assert all(not job.needs for job in q.JOBS)
    assert [job.name for job in ordered(q.JOBS)] == [job.name for job in q.JOBS]


def test_the_windowed_dr_spaam_rows_on_the_cpu_come_last():
    tail = q.JOBS[-3:]
    assert all(_detectors(job) == {"drspaam"} and _flag(job.cli, "--device") == "cpu" for job in tail)
    assert {_flag(job.cli, "--dataset") for job in tail} == {"frog", "drow", "jrdb"}


def test_the_first_job_re_times_drow3_on_frog_as_this_sessions_anchor():
    """The FROG CPU rows of 2026-10-11 are kept; DROW3 timed again beside them says whether the host still reads 320.93."""
    first = q.JOBS[0]
    assert _flag(first.cli, "--dataset") == "frog" and _flag(first.cli, "--device") == "cpu" and "drow" in _detectors(first)


def test_lfe_on_frog_is_re_timed_at_the_protocols_four_threads():
    """Its rows of 2026-10-11 ran on onnxruntime's own thread pool, every core, while the table said four threads."""
    assert {"lfe_peaks", "lfe_ppn"} <= _detectors(q.JOBS[0])


@pytest.mark.parametrize("dataset, device, wanted", [
    ("frog", "cpu", {"drow", "drspaam", "drspaam_stream", "lfe_peaks", "lfe_ppn"}),
    ("frog", "gpu", {"drow", "drspaam", "drspaam_stream", "lfe_peaks", "lfe_ppn"}),
    ("drow", "cpu", {"algorithmic", "lfe_peaks", "lfe_ppn", "drow", "drspaam", "drspaam_stream"}),
    ("drow", "gpu", {"lfe_peaks", "lfe_ppn", "drow", "drspaam", "drspaam_stream"}),
    ("jrdb", "cpu", {"drow", "drspaam", "drspaam_stream"}),
    ("jrdb", "gpu", {"drow", "drspaam", "drspaam_stream"}),
])
def test_every_third_party_cell_is_timed(dataset, device, wanted):
    assert _timed(dataset, device) == wanted


def test_lfe_on_the_gpu_runs_under_the_directml_venv_and_nothing_else_does():
    for job in q.JOBS:
        onnx_on_gpu = job.cli[0] == "cpu_latency.py" and _flag(job.cli, "--device") == "gpu" and _detectors(job) & {"lfe_peaks", "lfe_ppn"}
        assert (job.python == q.DIRECTML_PYTHON) == bool(onnx_on_gpu), job.name
    assert all(not ({"lfe_peaks", "lfe_ppn"} & _detectors(job) and _detectors(job) - {"lfe_peaks", "lfe_ppn"})
               for job in q.JOBS if job.python == q.DIRECTML_PYTHON)


def test_sixth_senses_model_is_timed_on_the_gpu():
    job = JOBS["latency_sixth_sense_gpu"]
    assert job.cli[0] == "sixth_sense_baseline.py" and _flag(job.cli, "--device") == "cuda"
    assert _flag(job.cli, "--latency") == "2000" and _flag(job.cli, "--threads") == "4"


def test_every_job_writes_its_own_file_and_is_judged_by_it():
    outputs = [job.outputs for job in q.JOBS]
    assert all(len(o) == 1 for o in outputs)
    assert len({o[0] for o in outputs}) == len(outputs)
    assert all(Path(_flag(job.cli, "--out")) == job.outputs[0] for job in q.JOBS)


def test_the_drow_graphs_it_times_are_the_ones_the_export_writes():
    import cpu_latency
    import lfe_to_onnx

    assert set(cpu_latency.LFE_DROW_GRAPHS.values()) == set(lfe_to_onnx.GRAPHS.values())


@pytest.mark.parametrize("name", sorted(JOBS))
def test_every_job_parses_with_its_own_scripts_arguments(name):
    job = JOBS[name]
    python = job.python or Path(sys.executable)
    if not Path(python).exists():
        pytest.skip(f"{python} is made by hand (memory/commands.md)")
    result = subprocess.run([str(python), *job.cli, "--help"], cwd=job.cwd, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
