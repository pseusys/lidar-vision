"""Two choices made on val, then read end to end (owner, 2026-11-29: "go ahead and run them").

- **Stage 2's decoder per dataset** (`DecodeSettings.decoder`): on Sixth-Sense's full circle DROW's vote grid read 66.82%
  at stage 2 against `nms-mean`'s 60.91%, on test; `nms-mean` was chosen on FROG alone. The vote grid travels with a
  stamped checkpoint as the merge radius does, so every reader of candidates sees it; off unless stamped, and then no
  tag, cache key or number moves.
- **Sixth-Sense's one-sided scan** on its val (the camera's crop), and if val agrees, a seed-0 retrain on it: the
  `sixth-sense-one-sided` view is the crop through the same rule, so training and test can both read it.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from train_takheliped import (DATASETS, DecodeSettings, decode_settings, decode_votes, person_detections,  # noqa: E402
                              stamp_decode, voting_beams)

N_BEAMS = 450
ANGLES = np.linspace(-np.radians(112.25), np.radians(112.25), N_BEAMS)
GRID = DecodeSettings(decoder="vote-grid")


def _scene():
    rng = np.random.default_rng(0)
    scan = np.full(N_BEAMS, 8.0)
    prob, votes = np.zeros(N_BEAMS), np.zeros((N_BEAMS, 2))
    for x, y, beams in ((0.0, 3.0, np.arange(200, 212)), (1.5, 5.0, np.arange(150, 158))):
        scan[beams] = np.hypot(x, y) - 0.1
        r, phi = np.hypot(x, y), np.arctan2(-x, y)
        votes[beams, 0] = r * np.sin(phi - ANGLES[beams])
        votes[beams, 1] = r * np.cos(phi - ANGLES[beams]) - scan[beams]
        prob[beams] = 0.6 + 0.3 * rng.random(len(beams))
    return scan, prob, votes


class TestTheDecoderStamp:
    def test_the_vote_grid_is_not_the_default_and_names_itself(self):
        assert not GRID.is_default and DecodeSettings().decoder == "nms-mean"
        assert GRID.tag == "merge-0.5-x0-grid" and DecodeSettings((0.4,), 0.3).tag == "merge-0.4-x0.3"

    def test_it_travels_with_the_checkpoint(self, tmp_path):
        source = tmp_path / "step2_calibration.best.pth"
        torch.save(dict(model={}, args={"head": "binary"}), source)
        assert decode_settings(torch.load(stamp_decode(source, GRID), weights_only=False)["args"]) == GRID

    def test_a_stamped_vote_grid_decodes_as_the_vote_grid(self):
        scan, prob, votes = _scene()
        clean, p = voting_beams(scan, prob, 29.0)
        got = person_detections(clean, ANGLES, p, votes, 29.0, None, GRID)
        want = np.asarray(decode_votes(clean, ANGLES, p, votes), np.float64).reshape(-1, 3)
        assert np.array_equal(got, want) and len(got) == 2

    def test_the_sweep_can_stamp_it_without_sweeping(self, tmp_path):
        import json
        from merge_radius_sweep import main
        path = tmp_path / "step2_calibration.best.pth"
        torch.save(dict(model={}, args={"head": "binary"}), path)
        out = tmp_path / "applied.json"
        assert main(["--stage2", str(path), "--apply", "0.5", "--apply-decoder", "vote-grid", "--out", str(out)]) == 0
        stamped = json.loads(out.read_text(encoding="utf-8"))["stamped"]
        got = decode_settings(torch.load(stamped[0], weights_only=False)["args"])
        assert got.decoder == "vote-grid" and got.radius(0) == 0.5 and not got.is_default


class TestTheOneSidedCrop:
    def test_the_crop_through_the_rule_is_its_own_dataset(self):
        spec = DATASETS["sixth-sense-one-sided"]
        assert spec.source_beams == 64 and spec.fov_deg == 64.0


class TestTheBuildersTakeTheDataset:
    def test_another_view_trains_and_reads_in_runs_of_its_own_and_the_defaults_are_unchanged(self):
        from queue_phase4 import sixth_sense, sixth_sense_readings
        jobs, memory = sixth_sense(0, "sixth_sense_one_sided", flags=("--dataset", "sixth-sense-one-sided"))
        assert all("sixth-sense-one-sided" in j.cli for j in jobs) and "sixth-sense-one-sided" in memory.cli
        default_jobs, _ = sixth_sense(0)
        assert all("sixth-sense" in j.cli and "sixth-sense-one-sided" not in j.cli for j in default_jobs)
        _, _, scores, _ = sixth_sense_readings(0, name="sixth_sense_one_sided", tag="one_sided_", flags=("--dataset", "sixth-sense-one-sided"),
                                               circle=("--dataset", "sixth-sense-circle-one-sided"))
        assert {s.cli[s.cli.index("--dataset") + 1] for s in scores} == {"sixth-sense-one-sided", "sixth-sense-circle-one-sided"}


class TestTheQueues:
    def test_the_val_reads(self):
        import queue_val_choices as q
        probes = [j for j in q.JOBS if j.cli[0] == "stage2_probe.py"]
        # all four, FROG included: the decoder is chosen by a circumstance the four points reveal, not per dataset
        assert sorted(j.cli[j.cli.index("--dataset") + 1] for j in probes) == ["drow", "frog", "jrdb", "sixth-sense"]
        assert all(j.cli[j.cli.index("--split") + 1] == "val" for j in probes)
        scores = [j for j in q.JOBS if j.cli[0] == "train_takheliped.py"]
        assert len(scores) == 4 and all(j.cli[j.cli.index("--split") + 1] == "val" for j in scores)

    def test_the_end_to_end_half_runs_only_where_val_moved(self, tmp_path):
        import json
        import queue_val_choices_e2e as e2e
        assert e2e.jobs(tmp_path) == []
        for name, ap in (("drow", (0.60, 0.61)), ("jrdb", (0.70, 0.69)), ("sixth_sense", (0.80, 0.80))):
            (tmp_path / f"decoder_val_{name}.json").write_text(json.dumps(
                dict(stage2={"x": dict(decoders={"nms-mean": dict(ap=ap[0]), "vote-grid": dict(ap=ap[1])})})), encoding="utf-8")
        names = [j.name for j in e2e.jobs(tmp_path)]
        assert any(n.startswith("decoder_grid_drow") for n in names)
        assert not any("jrdb" in n or "sixth_sense_grid" in n for n in names)     # JRDB's val prefers nms-mean, Sixth-Sense ties

    def test_the_one_sided_retrain_waits_on_val_agreeing(self, tmp_path):
        import json
        import queue_val_choices_e2e as e2e
        for side, ap in (("raw", 0.70), ("one_sided", 0.72)):
            (tmp_path / f"sixth_sense_val_{side}_whole.json").write_text(json.dumps(dict(test={"stride_1": dict(memory=dict(ap=ap))})), encoding="utf-8")
        names = [j.name for j in e2e.jobs(tmp_path)]
        assert any("one_sided" in n and "stage3" in n for n in names)
