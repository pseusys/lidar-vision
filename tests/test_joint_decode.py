"""Stage 2's decode with a merge radius per class and suppression across classes (the merge-radius measurement).

DROW's own detectors decoded every class at once and kept one detection per place (DROW 2016, DROW3 2018); every
TAKHeLiPeD number so far decoded the person column alone at 0.5 m. `joint_decode` does both, and at 0.5 m with no
suppression across classes its person rows are today's decoder bit for bit, so no number on file moves until a
stage-2 checkpoint is stamped with other settings.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

from takheliped.detectors.takheliped import CalibrationNetwork  # noqa: E402
from train_takheliped import (NMS_DIST_M, TOP_P, DecodeSettings, class_probabilities, decode_candidates,  # noqa: E402
                              decode_frame, decode_settings, joint_decode, score_classes, stamp_decode)

N_BEAMS = 450
ANGLES = np.linspace(-np.radians(112.25), np.radians(112.25), N_BEAMS)
WALL_M = 8.0


def votes_to(scan, targets):
    """Votes `[N, 2]` sending each `beams` range to its `xy`, in `make_targets`' (across, along - range) convention."""
    votes = np.zeros((len(scan), 2))
    for xy, beams in targets:
        r, phi = np.hypot(*xy), np.arctan2(-xy[0], xy[1])
        dphi = phi - ANGLES[beams]
        votes[beams, 0] = r * np.sin(dphi)
        votes[beams, 1] = r * np.cos(dphi) - scan[beams]
    return votes


def scene(rng, objects):
    """A wall, and per object `(class, xy, beams, peak)` beams voting for it with that class's probability peaked there."""
    scan = np.full(N_BEAMS, WALL_M)
    probs = np.zeros((N_BEAMS, 3))
    for c, xy, beams, peak in objects:
        probs[beams, c] = peak * (0.6 + 0.4 * rng.random(len(beams)))
    votes = votes_to(scan, [(np.asarray(xy, float), beams) for _, xy, beams, _ in objects])
    return scan, probs, votes


class TestDecodeSettings:
    def test_unset_is_todays_decoder(self):
        settings = decode_settings({})
        assert settings.radius(0) == settings.radius(2) == NMS_DIST_M and settings.cross_class_m == 0.0 and settings.is_default

    def test_one_radius_serves_every_class_and_a_list_is_per_class(self):
        assert decode_settings({"merge_radii_m": "[0.4]"}).radius(2) == 0.4
        settings = decode_settings({"merge_radii_m": "[0.4, 0.6, 0.5]", "cross_class_m": "0.3"})
        assert (settings.radius(0), settings.radius(1), settings.radius(2), settings.cross_class_m) == (0.4, 0.6, 0.5, 0.3)
        assert not settings.is_default

    def test_a_stamp_changes_the_decode_and_nothing_else(self, tmp_path):
        source = tmp_path / "step2_calibration.val_chosen.pth"
        weights = {"w": torch.arange(3.0)}
        torch.save(dict(model=weights, epoch=4.0, args={"head": "multiclass"}), source)
        target = stamp_decode(source, DecodeSettings((0.4, 0.6, 0.5), 0.3))
        stamped = torch.load(target, weights_only=False)
        assert target.parent == source.parent and target != source
        assert decode_settings(stamped["args"]) == DecodeSettings((0.4, 0.6, 0.5), 0.3)
        assert stamped["args"]["head"] == "multiclass" and stamped["epoch"] == 4.0
        torch.testing.assert_close(stamped["model"]["w"], weights["w"])


class TestJointDecode:
    def test_at_the_defaults_the_person_rows_are_todays_decoder(self):
        rng = np.random.default_rng(0)
        scan, probs, votes = scene(rng, [(0, (0.5, 3.0), np.arange(200, 215), 0.9), (1, (0.9, 3.1), np.arange(190, 200), 0.8),
                                         (0, (-2.0, 4.0), np.arange(260, 268), 0.7)])
        rows = joint_decode(scan, ANGLES, probs, votes, DecodeSettings())
        np.testing.assert_array_equal(rows[rows[:, 0] == 0][:, 1:], decode_frame(scan, ANGLES, probs[:, 0], votes))

    def test_without_suppression_across_classes_each_class_decodes_alone_at_its_own_radius(self):
        rng = np.random.default_rng(1)
        scan, probs, votes = scene(rng, [(0, (0.5, 3.0), np.arange(200, 215), 0.9), (1, (0.9, 3.1), np.arange(190, 200), 0.8)])
        settings = DecodeSettings((0.5, 0.7, 0.5), 0.0)
        rows = joint_decode(scan, ANGLES, probs, votes, settings)
        assert set(rows[:, 0]) == {0.0, 1.0}
        np.testing.assert_array_equal(rows[rows[:, 0] == 1][:, 1:], joint_decode(scan, ANGLES, probs[:, [1]], votes, DecodeSettings((0.7,)))[:, 1:])

    def test_a_class_radius_decides_whether_two_close_votes_are_one_object(self):
        rng = np.random.default_rng(2)
        scan, probs, votes = scene(rng, [(0, (0.0, 3.0), np.arange(220, 224), 0.9), (0, (0.45, 3.0), np.arange(205, 209), 0.9)])
        assert (joint_decode(scan, ANGLES, probs, votes, DecodeSettings((0.5,)))[:, 0] == 0).sum() == 1
        assert (joint_decode(scan, ANGLES, probs, votes, DecodeSettings((0.4,)))[:, 0] == 0).sum() == 2

    def test_suppression_across_classes_keeps_the_stronger_object_of_a_place(self):
        rng = np.random.default_rng(3)
        wheelchair, person = (0.0, 3.0), (0.3, 3.0)                  # 0.3 m apart: the same object, or a pusher at its edge
        scan, probs, votes = scene(rng, [(1, wheelchair, np.arange(215, 230), 0.95), (0, person, np.arange(212, 216), 0.4)])
        independent = joint_decode(scan, ANGLES, probs, votes, DecodeSettings((0.5,), 0.0))
        across = joint_decode(scan, ANGLES, probs, votes, DecodeSettings((0.5,), 0.5))
        assert (independent[:, 0] == 0).any() and not (across[:, 0] == 0).any()
        assert (across[:, 0] == 1).sum() == 1

    def test_suppression_across_classes_leaves_an_object_beyond_its_radius(self):
        rng = np.random.default_rng(4)
        scan, probs, votes = scene(rng, [(1, (0.0, 3.0), np.arange(215, 230), 0.95), (0, (0.8, 3.0), np.arange(195, 205), 0.4)])
        across = joint_decode(scan, ANGLES, probs, votes, DecodeSettings((0.5,), 0.5))
        assert set(across[:, 0]) == {0.0, 1.0}


class TestClassProbabilities:
    @pytest.mark.parametrize("head, class_norm, shape", [("binary", "softmax", (2, 7)), ("multiclass", "softmax", (2, 7, 4)),
                                                          ("multiclass", "sigmoid", (2, 7, 3))])
    def test_the_person_column_is_the_probability_every_decoder_read(self, head, class_norm, shape):
        torch.manual_seed(0)
        logits = torch.randn(*shape)
        net = SimpleNamespace(person_column=1 if (head, class_norm) == ("multiclass", "softmax") else 0, class_norm=class_norm)
        probs = class_probabilities(head, class_norm, logits)
        assert probs.shape == (*shape[:2], 1 if head == "binary" else 3)
        torch.testing.assert_close(probs[..., 0], torch.sigmoid(CalibrationNetwork.person_logit(net, logits)))

    def test_softmax_classes_and_background_share_one_unit(self):
        torch.manual_seed(1)
        probs = class_probabilities("multiclass", "softmax", torch.randn(2, 7, 4))
        assert bool((probs.sum(-1) < 1).all())


class TestCandidatesFollowTheStage2Checkpoint:
    """Stage 3's candidates are the person rows of the joint decode, at the settings the stage-2 checkpoint carries."""

    def test_stamped_settings_give_the_joint_decodes_person_rows(self):
        rng = np.random.default_rng(5)
        scan, probs, votes = scene(rng, [(0, (0.0, 3.0), np.arange(220, 224), 0.9), (0, (0.45, 3.0), np.arange(205, 209), 0.8),
                                         (1, (0.2, 3.1), np.arange(212, 222), 0.95)])
        settings = DecodeSettings((0.4, 0.6, 0.5), 0.3)
        candidates, weights = decode_candidates(scan, ANGLES, probs[:, 0], votes, TOP_P, 20.0, probs=probs, settings=settings)
        rows = joint_decode(scan, ANGLES, probs, votes, settings)
        np.testing.assert_array_equal(candidates, rows[rows[:, 0] == 0][:, 1:])
        assert weights.shape == (len(candidates), N_BEAMS)

    def test_at_the_default_settings_the_class_columns_change_nothing(self):
        rng = np.random.default_rng(6)
        scan, probs, votes = scene(rng, [(0, (0.0, 3.0), np.arange(220, 224), 0.9), (1, (0.3, 3.0), np.arange(205, 219), 0.9)])
        plain = decode_candidates(scan, ANGLES, probs[:, 0], votes, TOP_P, 20.0)
        given = decode_candidates(scan, ANGLES, probs[:, 0], votes, TOP_P, 20.0, probs=probs, settings=DecodeSettings())
        for a, b in zip(plain, given, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_a_multiclass_network_hands_its_class_columns_to_the_decoder(self, monkeypatch):
        import train_takheliped
        torch.manual_seed(0)
        angles = np.linspace(-np.pi / 2, np.pi / 2, 48, endpoint=False).astype(np.float32)
        net = CalibrationNetwork(torch.from_numpy(angles), channels=(8, 16, 32), blocks=(1, 1, 1), bottleneck_blocks=1,
                                 head="multiclass", class_norm="softmax", classes=3).eval()
        seen = []
        real = train_takheliped.decode_candidates

        def spy(*args, **kwargs):
            seen.append((kwargs.get("probs"), kwargs.get("settings")))
            return real(*args, **kwargs)

        monkeypatch.setattr(train_takheliped, "decode_candidates", spy)
        scans = (np.random.default_rng(0).random((2, 48)) * 4 + 1).astype(np.float32)
        train_takheliped.network_candidates(net, scans, "cpu", settings=DecodeSettings((0.4,)))
        assert all(p is not None and p.shape == (48, 3) and s == DecodeSettings((0.4,)) for p, s in seen)

    @pytest.mark.parametrize("module, fn", [("train_takheliped", "decode_split_candidates"), ("tracking_baselines", "run_latency")])
    def test_every_path_from_a_checkpoint_to_candidates_reads_its_settings(self, module, fn):
        import importlib
        import inspect
        source = inspect.getsource(getattr(importlib.import_module(module), fn))
        assert "decode_settings(" in source and "settings=" in source, f"{module}.{fn} decodes at the default whatever the checkpoint says"


class TestScoreClasses:
    def test_each_class_is_matched_to_its_own_labels_only(self):
        frames = [np.array([[0, 0.9, 0.0, 3.0], [1, 0.8, 1.0, 3.0]]), np.array([[1, 0.7, 2.0, 2.0]])]
        labels = [[np.array([[0.0, 3.0]]), np.array([[1.0, 3.0]])], [np.zeros((0, 2)), np.array([[2.0, 2.0]])]]
        scored = score_classes(frames, labels)
        assert all(scored[c]["precision"] == 1.0 and scored[c]["recall"] == 1.0 for c in (0, 1))
        assert (scored[0]["people"], scored[1]["people"]) == (1, 2)

    def test_a_person_detection_on_a_wheelchair_is_a_false_positive_for_persons(self):
        frames = [np.array([[0, 0.9, 1.0, 3.0], [0, 0.5, 0.0, 3.0]])]
        labels = [[np.array([[0.0, 3.0]]), np.array([[1.0, 3.0]])]]
        assert score_classes(frames, labels)[0]["precision"] == pytest.approx(0.5)

    def test_a_class_nothing_detected_scores_zero_rather_than_crashing(self):
        frames = [np.array([[0, 0.9, 0.0, 3.0]])]
        labels = [[np.array([[0.0, 3.0]]), np.array([[1.0, 3.0]])]]
        assert (score_classes(frames, labels)[1]["ap"], score_classes(frames, labels)[1]["recall"]) == (0.0, 0.0)
