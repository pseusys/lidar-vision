"""`utils/export_weights.py`: a trained pair as `safetensors` and a JSON config, loaded back with no pickle and no dataset.

The release format approved 2026-11-25. What must hold: the loaded networks are the trained ones tensor for
tensor; everything a `.pth` checkpoint's `args` carry -- the shape keys, the stamped decode, the memory's calibration,
whether it reads features -- survives in the config; and the files the config names are the files written, by hash.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from export_weights import export_pair, load_pair  # noqa: E402
from takheliped.detectors.takheliped import CalibrationNetwork, ObjectMemory, SlotRules  # noqa: E402
from train_takheliped import DROW, DecodeSettings, decode_settings  # noqa: E402


def trained_pair(tmp_path):
    torch.manual_seed(0)
    angles = torch.from_numpy(DROW.angles())
    net = CalibrationNetwork(angles, channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1, head="multiclass",
                             class_norm="softmax", classes=3, max_range_m=29.99)
    stage2_args = {"dataset": "drow", "frog_mode": "official", "beam_stride": "1", "channels": "(8, 16, 32)", "blocks": "(1, 1, 1)",
                   "bottleneck_blocks": "1", "head": "multiclass", "class_norm": "softmax", "classes": "3", "max_range_m": "29.99",
                   "merge_radii_m": "[0.5, 1.0, 1.2]", "cross_class_m": "0.0"}
    stage2 = tmp_path / "run" / "step2_calibration.val_chosen.pth"
    stage2.parent.mkdir()
    torch.save(dict(model=net.state_dict(), epoch=6.5, args=stage2_args, dataset="drow", frog_mode="official", beam_stride=1), stage2)
    memory = ObjectMemory(SlotRules(capacity=64), dim=16, heads=2, recurrence="mingru", exchange=False, learned_match=False)
    memory_args = {"dim": "16", "heads": "2", "recurrence": "mingru", "slots": "64", "coast": "False", "exchange": "False",
                   "learned_match": "False", "candidate_features": "False", "stage2": str(stage2)}
    stage3 = tmp_path / "memory" / "step3a_object_memory.best.pth"
    stage3.parent.mkdir()
    torch.save(dict(model=memory.state_dict(), epoch=8, args=memory_args, calibration=dict(temperature=0.8, bias=-0.1),
                    dataset="drow", frog_mode="official", beam_stride=1), stage3)
    return net, memory, stage2, stage3


def test_the_loaded_pair_is_the_trained_one_tensor_for_tensor(tmp_path):
    net, memory, stage2, stage3 = trained_pair(tmp_path)
    config = export_pair(stage2, stage3, "drow_s0", tmp_path / "release")
    loaded_net, loaded_memory, _ = load_pair(config)
    for mine, theirs in ((net.state_dict(), loaded_net.state_dict()), (memory.state_dict(), loaded_memory.state_dict())):
        assert mine.keys() == theirs.keys()
        for k in mine:
            torch.testing.assert_close(mine[k], theirs[k], rtol=0, atol=0)


def test_the_config_carries_the_decode_the_calibration_and_the_files_by_hash(tmp_path):
    _, _, stage2, stage3 = trained_pair(tmp_path)
    path = export_pair(stage2, stage3, "drow_s0", tmp_path / "release", recommended=True)
    config = json.loads(path.read_text(encoding="utf-8"))
    assert decode_settings(config["stage2"]["args"]) == DecodeSettings((0.5, 1.0, 1.2), 0.0)
    assert config["stage3"]["calibration"] == {"temperature": 0.8, "bias": -0.1}
    assert config["dataset"] == "drow" and config["recommended"] is True
    for part in ("stage2", "stage3"):
        file = path.parent / config["files"][part]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == config["sha256"][part]
    _, loaded_memory, _ = load_pair(path)
    assert loaded_memory.feature_dim == 0 and loaded_memory.rules.capacity == 64


def test_the_release_needs_no_pickle(tmp_path):
    _, _, stage2, stage3 = trained_pair(tmp_path)
    path = export_pair(stage2, stage3, "drow_s0", tmp_path / "release")
    assert sorted(p.suffix for p in path.parent.iterdir()) == [".json", ".safetensors", ".safetensors"]
    np.testing.assert_array_equal(sorted(json.loads(path.read_text(encoding="utf-8"))["files"]), ["stage2", "stage3"])


# ---- the release: every reported seed, the median-val seed recommended, no local path

import pytest  # noqa: E402

import export_weights as ex  # noqa: E402
import queue_phase4 as phase4  # noqa: E402


def test_no_config_names_this_machines_repository(tmp_path):
    _, _, stage2, stage3 = trained_pair(tmp_path)
    checkpoint = torch.load(stage3, map_location="cpu", weights_only=False)
    checkpoint["args"]["stage2"] = str(ex.REPO / "checkpoints_three_horizon" / "x_s0" / "a.pth")
    checkpoint["args"]["fold_stage2"] = repr([str(ex.REPO / "y" / "b.pth")])
    torch.save(checkpoint, stage3)
    text = export_pair(stage2, stage3, "drow_s0", tmp_path / "release").read_text(encoding="utf-8")
    for root in (str(ex.REPO), ex.REPO.as_posix(), json.dumps(str(ex.REPO))[1:-1]):
        assert root not in text
    config = json.loads(text)
    assert config["stage3"]["args"]["stage2"] == "checkpoints_three_horizon/x_s0/a.pth"
    assert config["stage3"]["args"]["fold_stage2"] == repr(["y/b.pth"])


@pytest.mark.parametrize("aps, seed", [({0: 0.80, 1: 0.85, 2: 0.82}, 2), ({0: 0.7, 1: 0.9, 2: 0.6, 3: 0.8, 4: 0.75}, 4), ({0: 0.5}, 0)])
def test_the_median_val_seed_is_recommended(aps, seed):
    assert ex.median_seed(aps) == seed


def test_export_all_recommends_one_seed_a_group_and_indexes_it(tmp_path):
    releases = []
    for seed, ap in ((0, 0.80), (1, 0.85), (2, 0.82)):
        (tmp_path / f"s{seed}").mkdir()
        _, _, stage2, stage3 = trained_pair(tmp_path / f"s{seed}")
        checkpoint = torch.load(stage3, map_location="cpu", weights_only=False)
        torch.save({**checkpoint, "val": {"memory": {"ap": ap}}}, stage3)
        releases.append(ex.Release("drow", "official", seed, stage2, stage3, ("--dataset", "drow")))
    index = json.loads(ex.export_all(releases, tmp_path / "release").read_text(encoding="utf-8"))
    (group,) = index["groups"]
    assert group["recommended"] == "drow_official_s2" and group["licence"] == ex.LICENCES["drow"]
    configs = [json.loads((tmp_path / "release" / "drow_official" / f"drow_official_s{s}.json").read_text(encoding="utf-8")) for s in range(3)]
    assert [c["recommended"] for c in configs] == [False, False, True]
    assert all(c["read_with"] == ["--dataset", "drow"] for c in configs)


def _of(dataset, partition):
    return sorted(r.seed for r in ex.RELEASES if (r.dataset, r.partition) == (dataset, partition))


SUB_ROWS = (("frog", "balanced"), ("drow", "balanced"), ("sixth-sense", "balanced"), ("sixth-sense", "geometry-balanced"))


def test_every_reported_seed_and_every_sub_rows_seeds_are_released():
    assert _of("frog", "official") == [0, 1, 2] and _of("drow", "official") == [0, 1, 2, 3, 4]
    assert _of("jrdb", "official") == [0, 1, 2] and _of("sixth-sense", "official") == [0, 1, 2]
    assert all(_of(*sub_row) == [0, 1, 2] for sub_row in SUB_ROWS)
    assert len(ex.RELEASES) == 3 + 5 + 3 + 3 + 3 * len(SUB_ROWS)


def test_each_sub_row_seed_is_the_pair_its_score_read_with_its_flags():
    """Every sub-row of the comparison table holds three seeds (`queue_sub_row_seeds.py`): FROG `balanced`'s seed 0 is
    phase 4's, the rest are that queue's, and DROW `balanced`'s three are trained with the range paste."""
    import queue_sub_row_seeds as sub_rows
    read = {}
    for job in sub_rows.JOBS:
        if job.cli[:2] == ("train_takheliped.py", "score") and "--memory" in job.cli:
            cut = job.cli.index("--stage2")
            read[Path(job.cli[job.cli.index("--memory") + 1])] = (Path(job.cli[cut + 1]), tuple(job.cli[2:cut]))
    name, stage2, flags = phase4.SECOND[0]
    read[phase4.memory_of(name)] = (stage2, tuple(flags))
    sub = [r for r in ex.RELEASES if (r.dataset, r.partition) in SUB_ROWS]
    assert all(read[r.memory] == (r.stage2, r.flags) for r in sub)
    assert all(r.memory.parent.name.endswith(f"_s{r.seed}") for r in sub)
    assert all("_paste_" in r.memory.parent.name for r in sub if r.dataset == "drow")


def test_a_groups_seeds_are_read_with_one_set_of_flags():
    """`index.json` carries one `read_with` a group, its first seed's."""
    flags = {}
    for r in ex.RELEASES:
        flags.setdefault((r.dataset, r.partition), set()).add(r.flags)
    assert all(len(group) == 1 for group in flags.values())


def test_each_memory_ships_with_the_stage_2_it_was_scored_on():
    read = {phase4.memory_of(name): stage2 for name, stage2, _ in phase4.READ}
    assert all(r.stage2 == read[r.memory] for r in ex.RELEASES if r.memory in read)
    sixth = [r for r in ex.RELEASES if r.dataset == "sixth-sense"]
    assert all(r.stage2.name == phase4.WRAPPED and "_window_" in r.memory.parent.name for r in sixth)
    assert all("_gb_" not in r.memory.parent.name for r in ex.RELEASES)      # superseded by `balanced`


# ---- the way back: a release's pairs as the `.pth` checkpoints every script reads by path

def exported_from(tmp_path, monkeypatch, **memory_args):
    """`trained_pair` exported as if `tmp_path` were the repository it was trained in, so its config's paths are
    relative to it the way a real release's are, with `memory_args` over the memory's stored arguments; the two
    trained networks and the config's path."""
    origin = tmp_path.resolve()
    monkeypatch.setattr(ex, "_ROOTS", (f"{origin}\\", f"{str(origin).replace(chr(92), chr(92) * 2)}\\\\", f"{origin.as_posix()}/"))
    net, memory, stage2, stage3 = trained_pair(origin)
    checkpoint = torch.load(stage3, map_location="cpu", weights_only=False)
    checkpoint["args"].update(fold_stage2=repr([Path(origin / "run_fold0" / "a.pth"), Path(origin / "run_fold1" / "a.pth")]),
                              out_dir=str(stage3.parent), **memory_args)
    torch.save(checkpoint, stage3)
    return net, memory, export_pair(stage2, stage3, "drow_s0", origin / "release")


def test_a_restored_pair_is_the_trained_one_where_it_was_trained(tmp_path, monkeypatch):
    net, memory, config = exported_from(tmp_path, monkeypatch)
    clone = tmp_path / "clone"
    written = ex.restore_pair(config, clone)
    assert written == [clone / "run" / "step2_calibration.val_chosen.pth", clone / "memory" / "step3a_object_memory.best.pth"]
    for trained, path in ((net, written[0]), (memory, written[1])):
        restored = torch.load(path, map_location="cpu", weights_only=False)["model"]
        assert trained.state_dict().keys() == restored.keys()
        for k in restored:
            torch.testing.assert_close(trained.state_dict()[k], restored[k], rtol=0, atol=0)


def test_a_restored_checkpoint_carries_what_its_readers_read(tmp_path, monkeypatch):
    _, _, config = exported_from(tmp_path, monkeypatch)
    stage2, stage3 = ex.restore_pair(config, tmp_path / "clone")
    s2 = torch.load(stage2, map_location="cpu", weights_only=False)
    s3 = torch.load(stage3, map_location="cpu", weights_only=False)
    assert (s2["epoch"], s2["dataset"], s2["frog_mode"], s2["beam_stride"]) == (6.5, "drow", "official", 1)
    assert decode_settings(s2["args"]) == DecodeSettings((0.5, 1.0, 1.2), 0.0)
    assert (s3["epoch"], s3["calibration"]) == (8, {"temperature": 0.8, "bias": -0.1})


def test_each_half_keeps_its_own_dataset_and_partition(tmp_path, monkeypatch):
    """Sixth-Sense's memories were trained on the window dataset over a stage 2 trained on the circle, and
    `split_for_memory` reads the memory's own, so the config's one `dataset` must not stand in for it."""
    _, _, config = exported_from(tmp_path, monkeypatch, dataset="sixth-sense-window", frog_mode="balanced", beam_stride="1")
    _, restored = ex.restore_pair(config, tmp_path / "clone")
    s3 = torch.load(restored, map_location="cpu", weights_only=False)
    assert (s3["dataset"], s3["frog_mode"], s3["beam_stride"]) == ("sixth-sense-window", "balanced", 1)


def test_the_restored_memory_names_the_restored_stage_2(tmp_path, monkeypatch):
    """`coarse_e2e.py` follows a memory's stored `stage2` to its network, and `memory_ranking.py` its `fold_stage2`."""
    _, _, config = exported_from(tmp_path, monkeypatch)
    clone = tmp_path / "clone"
    stage2, stage3 = ex.restore_pair(config, clone)
    args = torch.load(stage3, map_location="cpu", weights_only=False)["args"]
    assert Path(args["stage2"]) == stage2 and Path(args["out_dir"]) == stage3.parent
    import memory_ranking
    assert memory_ranking.fold_networks(args) == [clone / "run_fold0" / "a.pth", clone / "run_fold1" / "a.pth"]


def test_a_checkpoint_already_there_is_kept(tmp_path, monkeypatch):
    """A release carries no optimiser, no validation readings, nothing a resume reads, so it never replaces the real file."""
    _, _, config = exported_from(tmp_path, monkeypatch)
    clone = tmp_path / "clone"
    kept = clone / "run" / "step2_calibration.val_chosen.pth"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"the original")
    assert ex.restore_pair(config, clone) == [clone / "memory" / "step3a_object_memory.best.pth"]
    assert kept.read_bytes() == b"the original"


def test_a_file_that_does_not_match_its_hash_restores_nothing(tmp_path, monkeypatch):
    _, _, config = exported_from(tmp_path, monkeypatch)
    stage3 = config.parent / "drow_s0.stage3.safetensors"
    stage3.write_bytes(stage3.read_bytes()[:-1] + b"\x00")
    with pytest.raises(ValueError, match="hash"):
        ex.restore_pair(config, tmp_path / "clone")
    assert not (tmp_path / "clone").exists()


def test_restore_writes_back_every_pair_of_a_release_and_skips_its_index(tmp_path, monkeypatch):
    _, _, config = exported_from(tmp_path, monkeypatch)
    (config.parent / "index.json").write_text(json.dumps(dict(format=ex.FORMAT, groups=[])), encoding="utf-8")
    clone = tmp_path / "clone"
    monkeypatch.setattr(ex, "REPO", clone)
    assert ex.main(["--restore", str(tmp_path / "release")]) == 0
    assert sorted(p.name for p in clone.rglob("*.pth")) == ["step2_calibration.val_chosen.pth", "step3a_object_memory.best.pth"]


def test_drows_official_seeds_are_the_range_paste_pairs_their_scores_read():
    """The range paste is DROW's drop-in (decided 2026-12-10), so DROW's group ships its five pasted seeds in place of
    phase 4's, each memory with the stage 2 its score was read on."""
    import queue_drow_paste_whole as whole
    import queue_paste_drow_jrdb as seed0
    scored = {Path(j.cli[j.cli.index("--memory") + 1]): Path(j.cli[j.cli.index("--stage2") + 1])
              for j in (seed0.SCORED, *(j for j in whole.JOBS if j.name.endswith("_scored")))}
    drow = [r for r in ex.RELEASES if (r.dataset, r.partition) == ("drow", "official")]
    assert sorted(r.seed for r in drow) == [0, 1, 2, 3, 4]
    assert all(scored.get(r.memory) == r.stage2 for r in drow)
    assert all("_paste_" in r.memory.parent.name and r.memory.parent.name.endswith(f"_s{r.seed}") for r in drow)
    assert all(r.flags == drow[0].flags and "drow" in r.flags for r in drow)
