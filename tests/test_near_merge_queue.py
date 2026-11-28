"""`utils/queue_near_merge.py` and `queue_near_merge_e2e.py`: the near-range merge chosen on val, then read end to end.

The rules the two must keep: the sweep moves nothing but the person's near merge (the per-class radius fixed at 0.5 m,
nothing across classes), so a change is the near merge's alone; the stage-2 fold networks are stamped beside the full one,
so out-of-fold candidates decode alike; and the end-to-end half runs only where val moved -- the agreed rule that a
decode chosen on val is retrained once, and a tie leaves the decoder as it is.
"""
import json
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_near_merge as q  # noqa: E402
import queue_near_merge_e2e as e2e  # noqa: E402


def _flag(job, flag):
    return job.cli[job.cli.index(flag) + 1]


def _values(job, flag):
    i = job.cli.index(flag) + 1
    out = []
    while i < len(job.cli) and not str(job.cli[i]).startswith("--"):
        out.append(str(job.cli[i]))
        i += 1
    return out


class TestSweeps:
    def test_three_sweeps_none_waiting_on_anything(self):
        assert [j.name for j in q.JOBS] == ["near_merge_jrdb", "near_merge_jrdb_circular", "near_merge_drow"]
        assert all(not j.needs and j.cli[0] == "merge_radius_sweep.py" for j in q.JOBS)

    def test_only_the_near_merge_moves(self):
        for job in q.JOBS:
            assert _values(job, "--radii") == ["0.5"] and _values(job, "--cross") == ["0"]
            assert _values(job, "--near-m") and _values(job, "--range-edges") == ["1", "1.5", "3", "5", "10"]

    def test_the_fold_networks_are_stamped_where_an_end_to_end_read_follows(self):
        jrdb, circular, drow = q.JOBS
        assert len(_values(jrdb, "--stamp")) == 2 and len(_values(drow, "--stamp")) == 2
        assert "--stamp" not in circular.cli

    def test_drow_is_chosen_on_its_annotations(self):
        assert _flag(q.JOBS[2], "--frog-mode") == "official"


def _chosen(tmp_path, name, default, tag="merge-0.5-x0-near1.5-0.8"):
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(dict(chosen=dict(default=default, tag=tag))), encoding="utf-8")
    return path


class TestEndToEnd:
    def test_nothing_runs_where_val_kept_the_default_or_the_sweep_is_missing(self, tmp_path):
        _chosen(tmp_path, "near_merge_jrdb", default=True)
        assert e2e.jobs(tmp_path) == []

    def test_jrdb_moved_reads_the_memory_on_stamped_candidates_then_retrains_it(self, tmp_path):
        _chosen(tmp_path, "near_merge_jrdb", default=False)
        jobs = e2e.jobs(tmp_path)
        names = [j.name for j in jobs]
        assert names == ["near_range_jrdb_near_merge_whole", "jrdb_field_k5_enclose_merge-0.5-x0-near1.5-0.8_oof_nofeat_long_slots64_stage3_s0",
                         "near_range_jrdb_near_merge_retrained"]
        reread, retrain, retrained = jobs
        assert _flag(reread, "--stage2").endswith("step2_calibration.best.merge-0.5-x0-near1.5-0.8.pth")
        assert all(p.endswith(".merge-0.5-x0-near1.5-0.8.pth") for p in _values(retrain, "--fold-stage2"))
        assert retrained.needs == (retrain.name,)

    def test_the_retrain_is_the_reference_memory_but_for_its_candidates(self, tmp_path):
        _chosen(tmp_path, "near_merge_jrdb", default=False)
        retrain = e2e.jobs(tmp_path)[1]
        reference = e2e.JRDB_REFERENCE
        strip = {"--stage2", "--fold-stage2", "--out-dir"}

        def kept(cli):
            out, skip = [], 0
            for i, a in enumerate(cli):
                if a in strip:
                    skip = 2 if a == "--fold-stage2" else 1
                    continue
                if skip:
                    skip -= 1
                    continue
                out.append(a)
            return out
        assert kept(list(retrain.cli)) == kept(list(reference.cli))

    def test_drow_moved_is_read_without_a_retrain(self, tmp_path):
        _chosen(tmp_path, "near_merge_drow", default=False, tag="merge-0.5-x0-near1-0.8")
        assert [j.name for j in e2e.jobs(tmp_path)] == ["near_range_drow_near_merge_whole"]
