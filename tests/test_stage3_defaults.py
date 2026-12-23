"""Stage 3's defaults are the adopted memory (decided 2026-11-25): 64 slots and no decoder features, on all three datasets.

The flip must not move anything already measured. A checkpoint trained before it loads exactly as it was trained, and
every finished queue script still spells out the old defaults, so re-running one reproduces its command rather than a
near-miss of it.
"""
import importlib
import sys
from pathlib import Path

import pytest
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from takheliped.detectors.takheliped import ObjectMemory, SlotRules, initial_slots  # noqa: E402
from train_takheliped import build_parser, object_memory, reads_candidate_features  # noqa: E402

FEATURES = 32


def step3a(*flags):
    return build_parser().parse_args(["step3a", "--stage2", "a.pth", *flags])


class TestTheParser:
    def test_the_default_memory_has_64_slots_and_reads_no_features(self):
        args = step3a()
        assert args.slots == 64 and args.candidate_features is False

    def test_the_features_are_one_flag_away_and_the_old_flag_still_parses(self):
        assert step3a("--candidate-features").candidate_features is True
        assert step3a("--no-candidate-features").candidate_features is False

    def test_the_last_flag_wins_so_a_spelled_out_default_can_be_overridden(self):
        args = step3a("--slots", "256", "--candidate-features", "--slots", "64", "--no-candidate-features")
        assert args.slots == 64 and args.candidate_features is False

    @pytest.mark.parametrize("mode", ["step1", "step3b"])
    def test_the_research_modes_keep_their_own_slot_count(self, mode):
        cli = [mode] if mode == "step1" else [mode, "--stage2", "a.pth", "--memory", "b.pth"]
        assert build_parser().parse_args(cli).slots == 256


class TestOldCheckpoints:
    """Which memory a checkpoint's stored `args` (strings) describe."""

    @pytest.mark.parametrize("args, reads", [
        ({}, True),                                    # predates both flags: trained with the features
        ({"no_candidate_features": "False"}, True),    # the old flag, off
        ({"no_candidate_features": "True"}, False),    # the old flag, on
        ({"candidate_features": "True"}, True),
        ({"candidate_features": "False"}, False),
    ])
    def test_the_features_are_read_from_whichever_flag_the_checkpoint_stored(self, args, reads):
        assert reads_candidate_features(args) is reads

    @staticmethod
    def checkpoint(feature_dim, args):
        memory = ObjectMemory(SlotRules(capacity=16), dim=16, heads=2, recurrence="mingru", feature_dim=feature_dim,
                              exchange=False, learned_match=False)
        return dict(model=memory.state_dict(), args={"dim": "16", "heads": "2", "recurrence": "mingru", "slots": "16",
                                                     "coast": "False", "exchange": "False", "learned_match": "False", **args})

    def test_a_featureless_memory_is_built_featureless_whatever_width_its_caller_offers(self):
        model = object_memory(self.checkpoint(0, {"no_candidate_features": "True"}), FEATURES)
        assert model.feature_dim == 0

    def test_a_memory_trained_before_either_flag_still_reads_the_features(self):
        model = object_memory(self.checkpoint(FEATURES, {}), FEATURES)
        assert model.feature_dim == FEATURES

    def test_a_checkpoint_without_a_slot_count_keeps_the_old_256(self):
        stored = self.checkpoint(0, {"candidate_features": "False"})
        del stored["args"]["slots"]
        assert object_memory(stored, FEATURES).rules.capacity == 256

    def test_a_featureless_memory_ignores_features_handed_to_it(self):
        model = object_memory(self.checkpoint(0, {"candidate_features": "False"}), FEATURES).eval()
        torch.manual_seed(0)
        b, p = 2, 5
        inputs = dict(cand_xy=torch.randn(b, p, 2), cand_score=torch.rand(b, p), cand_valid=torch.ones(b, p, dtype=torch.bool),
                      pose=torch.zeros(b, 3), dt=torch.full((b,), 0.025), slots=initial_slots(b, model.rules, model.dim),
                      reset=torch.ones(b, dtype=torch.bool))
        with torch.no_grad():
            bare = model.step(**inputs).candidate_logit
            offered = model.step(**inputs, cand_features=torch.randn(b, p, FEATURES)).candidate_logit
        torch.testing.assert_close(bare, offered)


def queue_modules():
    return sorted(p.stem for p in UTILS.glob("queue_*.py"))


@pytest.mark.parametrize("name", queue_modules())
def test_no_queue_leaves_a_stage_3_default_to_chance(name):
    """Every `step3a` job of every queue names its slot count and its features, so a default changing under it cannot
    change what it runs."""
    module = importlib.import_module(name)
    for job in getattr(module, "JOBS", []):
        if "step3a" not in job.cli:
            continue
        assert "--slots" in job.cli, f"{name}: {job.name} leaves --slots to the default"
        assert {"--candidate-features", "--no-candidate-features"} & set(job.cli), \
            f"{name}: {job.name} leaves the candidate features to the default"
