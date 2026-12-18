"""LFE on JRDB's queue: DROW's chain on JRDB's files, every one of their scripts reading JRDB through the widened
loader, PPN on the segmentation head's backbone, and each head scored on JRDB test as every JRDB cell is."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import lfe_upstream  # noqa: E402
import queue_lfe_jrdb as q  # noqa: E402
from run_queue import validate  # noqa: E402

JOBS = {job.name: job for job in q.JOBS}


def _settings(job):
    cli = job.cli
    return dict(item.split("=", 1) for item in cli[cli.index("--set") + 1:cli.index("--collect")])


def test_the_queue_runs():
    validate(q.JOBS)


def test_every_script_of_theirs_reads_jrdb_through_the_widened_loader():
    upstream = [job for job in q.JOBS if job.cli[0] == "lfe_upstream.py"]
    assert len(upstream) == 4
    for job in upstream:
        scan = job.cli[job.cli.index("--scan") + 1:job.cli.index("--scan") + 6]
        assert tuple(float(v) for v in scan) == tuple(float(v) for v in lfe_upstream.JRDB_SCAN)


def test_ppn_learns_on_the_segmentation_heads_backbone():
    seg, ppn = JOBS["lfe_jrdb_seg"], JOBS["lfe_jrdb_ppn"]
    assert lfe_upstream.UPSTREAM / _settings(ppn)["BACKBONE_MODEL"] == seg.outputs[0]
    assert ppn.needs == ("lfe_jrdb_seg",)
    assert _settings(seg)["DATASET_FILE"] == _settings(ppn)["DATASET_FILE"] == str(lfe_upstream.JRDB_DATA / "jrdb_train_val.h5")


def test_each_head_is_scored_on_jrdb_test():
    for head in ("seg", "ppn"):
        tested, scored = JOBS[f"lfe_jrdb_{head}_on_test"], JOBS[f"lfe_jrdb_{head}_test_scored"]
        assert _settings(tested)["DATASET_FILE"] == str(lfe_upstream.JRDB_DATA / "jrdb_test.h5")
        assert scored.cli[scored.cli.index("--dataset") + 1] == "jrdb" and scored.cli[scored.cli.index("--split") + 1] == "test"
        assert str(tested.outputs[0]) in scored.cli and scored.needs == (tested.name,)


def test_the_export_writes_jrdb():
    export = JOBS["lfe_jrdb_export"]
    assert export.cli[export.cli.index("--dataset") + 1] == "jrdb"
    assert {p.name for p in export.outputs} == {"jrdb_train_val.h5", "jrdb_train.h5", "jrdb_test.h5"}


def test_every_command_gets_through_its_own_parser():
    """Each job's command with `--help` appended, so the script's own parser checks every flag before it."""
    import subprocess
    utils = Path(__file__).parent.parent / "utils"
    for job in q.JOBS:
        run = subprocess.run([sys.executable, *job.cli, "--help"], cwd=utils, capture_output=True, text=True)
        assert run.returncode == 0, (job.name, run.stderr[-2000:])
