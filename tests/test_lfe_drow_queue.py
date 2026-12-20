"""LFE on DROW's queue: each head's chain runs in order on the files the previous job wrote, PPN learns on the
segmentation head's own backbone, and every setting given to their scripts is one their scripts assign."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import lfe_upstream  # noqa: E402
import queue_lfe_drow as q  # noqa: E402
from run_queue import validate  # noqa: E402

JOBS = {job.name: job for job in q.JOBS}


def _settings(job):
    cli = job.cli
    return dict(item.split("=", 1) for item in cli[cli.index("--set") + 1:cli.index("--collect")])


def test_the_queue_runs():
    validate(q.JOBS)


def test_ppn_learns_on_the_segmentation_heads_backbone():
    seg, ppn = JOBS["lfe_drow_seg"], JOBS["lfe_drow_ppn"]
    assert seg.outputs == (q.MODELS["seg"],) and ppn.outputs == (q.MODELS["ppn"],)
    assert lfe_upstream.UPSTREAM / _settings(ppn)["BACKBONE_MODEL"] == q.MODELS["seg"]
    assert ppn.needs == ("lfe_drow_seg",)
    assert _settings(seg)["DATASET_FILE"] == _settings(ppn)["DATASET_FILE"] == str(q.DATASETS["train_val"])


@pytest.mark.parametrize("head", ["seg", "ppn"])
@pytest.mark.parametrize("split", ["test", "train"])
def test_each_heads_detections_are_scored_on_the_split_they_ran_on(head, split):
    tested, scored = JOBS[f"lfe_drow_{head}_on_{split}"], JOBS[f"lfe_drow_{head}_{split}_scored"]
    settings = _settings(tested)
    assert settings["DATASET_FILE"] == str(q.DATASETS[split])
    assert lfe_upstream.UPSTREAM / settings["MODEL_FILE"] == q.MODELS[head]
    assert str(tested.outputs[0]) in scored.cli and scored.cli[scored.cli.index("--split") + 1] == split
    assert scored.needs == (tested.name,)


@pytest.mark.parametrize("queue", ["queue_lfe_drow", "queue_lfe_jrdb", "queue_sixth_sense_third_party",
                                   "queue_sixth_sense_window"])
def test_every_lfe_job_waits_for_the_file_it_writes_and_is_scored_on_it(queue):
    """A job's declared output is the file its `--collect` copies into place, whatever directory the exported training
    files sit in: the window queue's export shares the crop's directory while its models are named after the window,
    and a job declaring the crop's directory was retried over a model it had already written (2026-12-20)."""
    jobs = {job.name: job for job in __import__(queue).JOBS}
    upstream = {name: job for name, job in jobs.items() if job.cli[0] == "lfe_upstream.py"}
    assert upstream
    for job in upstream.values():
        assert job.outputs == (lfe_upstream.UPSTREAM / job.cli[job.cli.index("--collect") + 2],)
        settings = _settings(job)
        for setting in ("BACKBONE_MODEL", "MODEL_FILE"):
            if setting in settings:
                (needed,) = job.needs
                assert lfe_upstream.UPSTREAM / settings[setting] == jobs[needed].outputs[0]
    for job in jobs.values():
        if job.cli[:2] == ("lfe_on_drow.py", "score"):
            (needed,) = job.needs
            assert Path(job.cli[2]) == jobs[needed].outputs[0]


def test_their_scripts_assign_every_setting_given():
    for job in q.JOBS:
        if job.cli[0] != "lfe_upstream.py":
            continue
        script = lfe_upstream.UPSTREAM / job.cli[1]
        if not script.exists():
            pytest.skip("LFE's repository is not cloned here")
        lfe_upstream.configured(script.read_text(encoding="utf-8"), _settings(job))
