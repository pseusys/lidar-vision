"""The appearance embedding tried for the identity gallery (`utils/appearance_embedding.py`, owner 2026-11-27).

A small head on stage 2's decoder features at each detection, trained on JRDB's training identities with the batch-hard
triplet loss, and read by verification AUC on the pairs the gallery meets before the gallery uses it. What these tests
pin: which detections carry which identity, the loss, how a batch is drawn, which pairs are read, and the AUC itself.
"""
import sys
from pathlib import Path

import numpy as np
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
sys.path.insert(0, str(UTILS))
sys.path.insert(0, str(UTILS.parent / "library"))

from appearance_embedding import (AppearanceHead, Detections, batch_hard_triplet, labelled_detections, roc_auc, sample_batch,  # noqa: E402
                                  verification_pairs)
from train_takheliped import SequenceCandidates, Split  # noqa: E402


def _split(frames=4, candidates=3, features=5):
    xy = np.zeros((frames, candidates, 2), np.float32)
    xy[:, 0], xy[:, 1], xy[:, 2] = (0.0, 2.0), (1.0, 2.0), (5.0, 5.0)
    feats = np.arange(frames * candidates * features, dtype=np.float32).reshape(frames, candidates, features)
    valid = np.ones((frames, candidates), bool)
    valid[3, 1] = False
    data = SequenceCandidates(xy=xy, score=np.ones((frames, candidates), np.float32), valid=valid, target=np.zeros((frames, candidates), bool),
                              pose=np.zeros((frames, 3), np.float32), time=np.arange(frames, dtype=np.float64), annotated=np.ones(frames, bool),
                              gt_xy=np.zeros((frames, 1, 2), np.float32), gt_valid=np.zeros((frames, 1), bool), gt_covered=np.zeros((frames, 1), bool),
                              features=feats, free_range=np.zeros((frames, 1), np.float32))
    return Split(data, offsets=np.array([0, 2]), lengths=np.array([2, 2]), dt=np.full(frames, 0.1, np.float32))


class TestTheLabelledDetections:
    def test_each_labelled_person_takes_its_nearest_candidate_one_to_one_within_the_radius(self):
        labels = {f: (np.array([[0.1, 2.0], [1.05, 2.0], [9.0, 9.0]]), ["a", "b", "c"]) for f in range(4)}
        det = labelled_detections(_split(), labels)
        # candidate 2 sits 5 m from everyone and c has no candidate; frame 3's candidate 1 is invalid
        assert len(det.identity) == 7
        assert det.recording.tolist() == [0, 0, 0, 0, 1, 1, 1]
        assert det.time.tolist() == [0, 0, 1, 1, 2, 2, 3]
        names = np.array(["a", "b"])[det.identity]
        assert names.tolist() == ["a", "b", "a", "b", "a", "b", "a"]
        np.testing.assert_array_equal(det.features[1], _split().data.features[0, 1])

    def test_a_place_is_read_in_the_room_by_the_robot_s_pose(self):
        split = _split()
        split.data.pose[:] = (10.0, 0.0, 0.0)
        det = labelled_detections(split, {0: (np.array([[0.0, 2.0]]), ["a"])})
        np.testing.assert_allclose(det.room, [[12.0, 0.0]])        # 2 m straight ahead of a robot at x = 10


class TestTheHeadAndLoss:
    def test_the_head_returns_unit_vectors(self):
        out = AppearanceHead(5)(torch.randn(7, 5))
        assert out.shape == (7, 32)
        torch.testing.assert_close(out.norm(dim=1), torch.ones(7))

    def test_the_loss_is_zero_when_every_person_is_far_from_the_others_and_positive_when_a_neighbour_is_nearer(self):
        ids = torch.tensor([0, 0, 1, 1])
        apart = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]])
        assert float(batch_hard_triplet(apart, ids)) == 0.0
        mixed = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
        assert float(batch_hard_triplet(mixed, ids)) > 1.0

    def test_a_batch_with_no_usable_anchor_gives_a_zero_loss_that_still_backpropagates(self):
        e = torch.randn(3, 2, requires_grad=True)
        loss = batch_hard_triplet(e, torch.tensor([0, 1, 2]))
        loss.backward()
        assert float(loss.detach()) == 0.0 and e.grad is not None


def _detections():
    """Two recordings: in the first, people 0 and 1 for 20 s and person 2 from 100 s; in the second, person 3 alone."""
    rows = [(0, 0, t) for t in range(20)] + [(0, 1, t) for t in range(20)] + [(0, 2, 100 + t) for t in range(20)] + [(1, 3, t) for t in range(20)]
    recording, identity, t = (np.array(c) for c in zip(*rows))
    room = np.stack([identity * 1.0, np.zeros(len(rows))], 1)
    return Detections(np.zeros((len(rows), 2), np.float32), identity, recording, t.astype(np.float64), room)


class TestTheBatches:
    def test_a_batch_is_one_recording_within_the_window_with_at_least_two_people(self):
        det, rng = _detections(), np.random.default_rng(0)
        for _ in range(50):
            batch = sample_batch(det, rng, identities=4, per_identity=3, window_s=10.0)
            if batch is None:
                continue
            assert len(set(det.recording[batch])) == 1 and len(set(det.identity[batch])) >= 2
            assert np.ptp(det.time[batch]) <= 20.0
            assert len(batch) == 3 * len(set(det.identity[batch]))

    def test_a_person_alone_in_their_window_gives_no_batch(self):
        det = _detections()
        alone = Detections(det.features[det.recording == 1], det.identity[det.recording == 1], det.recording[det.recording == 1],
                           det.time[det.recording == 1], det.room[det.recording == 1])
        assert sample_batch(alone, np.random.default_rng(0)) is None


class TestTheReading:
    def test_the_pairs_are_later_near_and_in_one_recording(self):
        det = _detections()
        i, j, same = verification_pairs(det, np.random.default_rng(0), anchors=1000, gap_s=(0.5, 3.0), near_m=1.5, per_anchor=100)
        assert len(i) > 0
        assert (det.recording[i] == det.recording[j]).all()
        gap = det.time[j] - det.time[i]
        assert (gap >= 0.5).all() and (gap <= 3.0).all()
        assert (np.linalg.norm(det.room[i] - det.room[j], axis=1) <= 1.5).all()
        np.testing.assert_array_equal(same, det.identity[i] == det.identity[j])
        assert same.any() and (~same).any()

    def test_the_queued_embedding_reads_the_stage_2_the_identity_replay_reads(self):
        import queue_identity as q
        replay, appearance = q.JOBS

        def stage2(job):
            return job.cli[job.cli.index("--stage2") + 1]
        assert appearance.cli[0] == "appearance_embedding.py" and stage2(appearance) == stage2(replay)

    def test_the_auc_is_one_for_a_perfect_ranking_zero_for_a_reversed_one_and_a_half_for_ties(self):
        positive = np.array([True, True, False, False])
        assert roc_auc(np.array([0.9, 0.8, 0.2, 0.1]), positive) == 1.0
        assert roc_auc(np.array([0.1, 0.2, 0.8, 0.9]), positive) == 0.0
        assert roc_auc(np.ones(4), positive) == 0.5
