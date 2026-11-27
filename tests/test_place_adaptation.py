"""Online adaptation to an unseen place from the detector's own labels (`utils/place_adaptation.py`).

Designed with the owner on 2026-11-26. A test recording is played in time order through the whole detector (stage 2
live, the memory behind it), starting from the frozen weights every time. Each frame teaches the adapting part one
small step:
- static structure as background: a return that has held one place in the room for ten seconds while the robot
  travelled half a metre, which needs no detector;
- in the second label arm, the memory's long, confident tracks that have moved, as people.

Three parts may adapt: stage 2's per-beam head, the memory's rescoring head, or both. What these tests pin: the static
map, the track positives, the labels each part is taught, and the streaming loop's bookkeeping -- the frozen run
changes nothing, an adapting run moves only its own heads, and every recording starts from the frozen weights.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
sys.path.insert(0, str(UTILS))
sys.path.insert(0, str(UTILS.parent / "library"))

from takheliped.detectors.takheliped import CalibrationNetwork, ObjectMemory, SlotRules  # noqa: E402
from train_takheliped import FrameSplit  # noqa: E402
from place_adaptation import (StaticMap, adapted_parameters, beam_labels, candidate_labels, frame_labels, make_optimizer, play,  # noqa: E402
                              track_positives)


class TestTheStaticMap:
    def _drive(self, smap, point_of, seconds, speed, rate=10.0):
        static = []
        for k in range(int(seconds * rate)):
            t = k / rate
            robot = np.array([speed * t, 0.0])
            static.append(bool(smap.observe(np.array([point_of(t)]), t, robot)[0]))
        return static

    def test_a_wall_seen_while_the_robot_drives_turns_static_after_the_window(self):
        static = self._drive(StaticMap(window_s=10.0, travel_m=0.5), lambda t: (5.0, 2.0), seconds=14, speed=0.2)
        assert not any(static[:95]) and all(static[105:])

    def test_nothing_is_static_while_the_robot_stands_still(self):
        static = self._drive(StaticMap(window_s=10.0, travel_m=0.5), lambda t: (5.0, 2.0), seconds=20, speed=0.0)
        assert not any(static)

    def test_a_walking_person_is_never_static(self):
        static = self._drive(StaticMap(window_s=10.0, travel_m=0.5), lambda t: (5.0 + 1.0 * t, 2.0), seconds=20, speed=0.2)
        assert not any(static)

    def test_it_answers_for_a_point_without_counting_it(self):
        smap = StaticMap(window_s=1.0, travel_m=0.1)
        for k in range(30):
            smap.observe(np.array([[3.0, 0.0]]), k / 10.0, np.array([0.02 * k, 0.0]))
        assert smap.query(np.array([[3.0, 0.0], [9.0, 9.0]]), 3.0, np.array([0.6, 0.0])).tolist() == [True, False]


class TestTheTrackPositives:
    """A person is a candidate the memory scores at 0.9 or more, matched this frame by a slot alive 3 s or longer that has
    moved 0.5 m from where it started. The confidence is the rescored candidate's, never the slot's coasting logit, which
    a memory trained without its coasting head (`--no-coast`, the frozen recipe) holds at a constant -10."""

    def test_an_old_confident_slot_that_moved_backs_a_person_and_the_others_do_not(self):
        alive = torch.tensor([[True, True, True, True, True]])
        age = torch.tensor([[5.0, 1.0, 5.0, 5.0, 5.0]])
        position = torch.full((1, 5, 2), 3.0)
        origin = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [3.0, 3.0], [1.0, 0.0], [1.0, 0.0]]])
        matched = torch.tensor([[True, True, True, True, False]])
        match_index = torch.tensor([[0, 1, 2, 3, -1]])
        candidate_logit = torch.tensor([[4.0, 4.0, 4.0, -4.0]])
        cand_xy = torch.tensor([[[0.0, 2.0], [1.0, 2.0], [2.0, 2.0], [3.0, 2.0]]])
        people = track_positives(alive, age, position, origin, matched, match_index, candidate_logit, cand_xy)
        np.testing.assert_allclose(people, [[0.0, 2.0]])          # young, unmoved and unsure slots back no one

    def test_a_silent_coasting_head_does_not_silence_the_tracks(self):
        people = track_positives(torch.tensor([[True]]), torch.tensor([[9.0]]), torch.tensor([[[3.0, 0.0]]]), torch.tensor([[[0.0, 0.0]]]),
                                 torch.tensor([[True]]), torch.tensor([[0]]), torch.tensor([[3.0]]), torch.tensor([[[0.0, 2.0]]]))
        assert len(people) == 1


class TestTheLabels:
    def test_static_beams_are_background_people_s_beams_people_and_the_rest_unlabelled(self):
        angles = np.linspace(-0.5, 0.5, 21)
        scan = np.full(21, 4.0)
        static = np.zeros(21, bool)
        static[:5] = True
        labels, votes, ignore = beam_labels(scan, angles, static, np.array([[0.0, 4.0]]), radius=0.4, nearest=True,
                                            vote_frame="beam", class_ids=(3,), head="binary")
        assert (labels[:5] == 0).all() and not ignore[:5].any()
        assert (labels[9:12] > 0).all() and not ignore[9:12].any()
        assert ignore[14:].all()

    def test_with_no_label_of_either_kind_every_beam_is_unlabelled(self):
        angles = np.linspace(-0.5, 0.5, 11)
        _, _, ignore = beam_labels(np.full(11, 4.0), angles, np.zeros(11, bool), np.zeros((0, 2)), radius=0.4, nearest=True,
                                   vote_frame="beam", class_ids=(3,), head="binary")
        assert ignore.all()

    def test_a_candidate_is_a_person_near_a_track_background_on_static_structure_else_unlabelled(self):
        target, mask = candidate_labels(np.array([[0.0, 2.0], [3.0, 3.0], [-3.0, 3.0]]), np.array([True, True, True]),
                                        np.array([[0.1, 2.0]]), np.array([False, True, False]))
        assert target.tolist()[:2] == [True, False] and mask.tolist() == [True, True, False]


class TestTheCheckArms:
    """Two label arms that read the annotation, to check the machinery rather than to adapt (owner, 2026-11-27: "have we
    implemented it correctly?"). The oracle is the annotation itself -- annotated people are people, every other beam is
    background -- so adapting on it must not hurt, or the loop is wrong. The cleaned static arm is the self-labels with
    every beam an annotated person covers taken out of the background, which separates the labels' noise from their
    one-sidedness. Both learn only where a frame is annotated."""

    static = np.array([True, True, False, False, True, False])
    covered = np.array([False, True, False, False, False, True])
    tracks = np.array([[1.0, 2.0]])
    annotated = np.array([[0.0, 3.0]])

    def test_the_self_label_arms_ignore_the_annotation(self):
        background, people = frame_labels("static", self.static, self.tracks, self.annotated, self.covered)
        assert background.tolist() == self.static.tolist() and len(people) == 0
        background, people = frame_labels("static+tracks", self.static, self.tracks, None, None)
        assert background.tolist() == self.static.tolist()
        np.testing.assert_allclose(people, self.tracks)

    def test_the_oracle_is_the_annotation_with_every_other_beam_background(self):
        background, people = frame_labels("oracle", self.static, self.tracks, self.annotated, self.covered)
        assert background.all()
        np.testing.assert_allclose(people, self.annotated)

    def test_the_cleaned_static_arm_drops_the_annotated_people_from_the_background_and_adds_no_one(self):
        background, people = frame_labels("static-clean", self.static, self.tracks, self.annotated, self.covered)
        assert background.tolist() == [True, False, False, False, True, False] and len(people) == 0

    def test_the_annotation_arms_have_nothing_to_teach_on_an_unannotated_frame(self):
        assert frame_labels("oracle", self.static, self.tracks, None, None) is None
        assert frame_labels("static-clean", self.static, self.tracks, None, None) is None


class TestTheStepSize:
    """Adam moves every parameter by about the learning rate per step whatever the gradient, so thousands of one-sided
    steps drift a head by thousands of learning rates; plain SGD's step shrinks with the loss. The anchor (L2-SP, Li et
    al. 2018) pulls the adapted head back towards its frozen weights."""

    def test_sgd_is_plain_sgd(self):
        p = torch.nn.Parameter(torch.zeros(3))
        sgd = make_optimizer([p], "sgd", 0.1)
        assert type(sgd) is torch.optim.SGD and sgd.defaults["momentum"] == 0
        assert type(make_optimizer([p], "adam", 0.1)) is torch.optim.Adam

    def test_an_anchor_keeps_the_head_near_its_frozen_weights(self):
        net, memory = _nets()
        common = dict(adapt="stage2", labels="oracle", device="cpu", warmup_s=1.0, lr=1e-2, labelling=dict(
            vote_collect_radius=0.4, nearest=True, sigma_m=0.0), static=dict(window_s=1.0, travel_m=0.1))
        free = play(net, memory, _split(), **common)["head_moved"]
        anchored = play(net, memory, _split(), anchor=10.0, **common)["head_moved"]
        assert 0.0 < anchored < 0.5 * free


def _split(frames=60, beams=64, annotated_every=1):
    """The robot drives at 0.5 m/s towards a wall 6 m ahead, fixed in the room; a person stays 2 m in front of it."""
    angles = np.linspace(-math.pi / 4, math.pi / 4, beams)
    robot_x = 0.05 * np.arange(frames)
    scans = ((6.0 - robot_x)[:, None] / np.cos(angles)[None, :]).astype(np.float32)
    scans[:, 30:34] = 2.0
    poses = np.stack([robot_x, np.zeros(frames), np.zeros(frames)], 1).astype(np.float32)
    annotated = np.arange(0, frames, annotated_every)
    people = [np.array([[2.0, 0.0]])] * len(annotated)
    xy = [np.array([[0.0, 2.0]])] * len(annotated)
    return FrameSplit(scans, poses, np.zeros(frames, int), annotated, people, xy, [()] * len(annotated), time=np.arange(frames) / 10.0)


def _nets(beams=64):
    torch.manual_seed(0)
    angles = torch.linspace(-math.pi / 4, math.pi / 4, beams)
    net = CalibrationNetwork(angles, channels=(8, 16, 32), aggregator=False, norm="position", kernel_size=5).eval()
    memory = ObjectMemory(SlotRules(capacity=8), dim=16, heads=2, feature_dim=0).eval()
    return net, memory


class TestTheStream:
    def test_the_adapting_parameters_are_the_two_heads(self):
        net, memory = _nets()
        assert {id(p) for p in adapted_parameters(net, memory, "stage2")} == {id(p) for p in net.head.parameters()}
        assert all(any(p is q for q in memory.parameters()) for p in adapted_parameters(net, memory, "memory"))
        assert adapted_parameters(net, memory, "none") == []

    def test_the_frozen_run_changes_nothing_and_scores_every_frame_after_the_warm_up(self):
        net, memory = _nets()
        before = {k: v.clone() for k, v in net.state_dict().items()}
        result = play(net, memory, _split(), adapt="none", labels="static", device="cpu", warmup_s=1.0, labelling=dict(
            vote_collect_radius=0.4, nearest=True, sigma_m=0.0), static=dict(window_s=1.0, travel_m=0.1))
        assert all(torch.equal(before[k], v) for k, v in net.state_dict().items())
        assert len(result["memory"]) == 60 - 10 and result["steps"] == 0

    def test_an_adapting_run_moves_its_own_head_on_a_copy_and_leaves_the_frozen_weights(self):
        net, memory = _nets()
        head, rest = net.head.weight.clone(), net.stem.weight.clone()
        result = play(net, memory, _split(), adapt="both", labels="static", device="cpu", warmup_s=1.0, labelling=dict(
            vote_collect_radius=0.4, nearest=True, sigma_m=0.0), static=dict(window_s=1.0, travel_m=0.1))
        assert torch.equal(net.head.weight, head) and torch.equal(net.stem.weight, rest)       # the caller's copy is frozen
        assert result["steps"] > 0 and result["head_moved"] > 0.0

    def test_the_oracle_steps_on_every_annotated_frame_and_only_there(self):
        net, memory = _nets()
        result = play(net, memory, _split(annotated_every=3), adapt="both", labels="oracle", device="cpu", warmup_s=1.0, labelling=dict(
            vote_collect_radius=0.4, nearest=True, sigma_m=0.0), static=dict(window_s=1.0, travel_m=0.1))
        assert result["steps"] == 20 and result["person_beams"] > 0 and result["background_beams"] > 0
