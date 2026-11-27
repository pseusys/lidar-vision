"""The appearance embedding tried for the identity gallery (`utils/appearance_embedding.py`, owner 2026-11-27).

A small head on stage 2's decoder features at each detection, trained on JRDB's training identities with the batch-hard
triplet loss, and read by verification AUC on the pairs the gallery meets before the gallery uses it. What these tests
pin: which detections carry which identity, the loss, how a batch is drawn, which pairs are read, and the AUC itself.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
sys.path.insert(0, str(UTILS))
sys.path.insert(0, str(UTILS.parent / "library"))

from appearance_embedding import (AppearanceHead, Detections, cosine_spread, labelled_detections, load_head,  # noqa: E402
                                  roc_auc, sample_batch, supervised_contrastive, verification_pairs)
from identity_replay import frame_looks  # noqa: E402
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
    def test_a_saved_head_loads_only_for_the_stage_2_it_was_trained_on(self, tmp_path):
        head = AppearanceHead(5)
        path = tmp_path / "appearance_head.pth"
        torch.save(dict(state=head.state_dict(), features=5, hidden=64, dim=32, stage2=str(tmp_path / "a.pth")), path)
        loaded = load_head(path, tmp_path / "a.pth")
        x = torch.randn(3, 5)
        torch.testing.assert_close(loaded(x), head.eval()(x))
        with pytest.raises(SystemExit):
            load_head(path, tmp_path / "b.pth")

    def test_the_replay_gives_each_rescored_candidate_its_vector_and_each_coasting_report_none(self):
        split = _split()
        head = AppearanceHead(5).eval()
        valid_xy = split.data.xy[3][split.data.valid[3]]
        frames = [(np.array([0.9, 0.8, 0.7]), np.concatenate([valid_xy, [[7.0, 7.0]]]), np.zeros((0, 2)))]
        looks = frame_looks(head, split, frames, [3])[0]
        assert looks.shape == (3, 32) and np.isfinite(looks[:2]).all() and np.isnan(looks[2]).all()

    def test_the_replay_refuses_frames_whose_candidates_are_not_the_split_s_in_order(self):
        split = _split()
        frames = [(np.array([0.9, 0.8, 0.7]), np.array([[5.0, 5.0], [0.0, 2.0], [1.0, 2.0]]), np.zeros((0, 2)))]
        with pytest.raises(ValueError):
            frame_looks(AppearanceHead(5).eval(), split, frames, [0])

    def test_the_head_returns_unit_vectors(self):
        out = AppearanceHead(5)(torch.randn(7, 5))
        assert out.shape == (7, 32)
        torch.testing.assert_close(out.norm(dim=1), torch.ones(7))

    def test_the_loss_is_small_when_every_person_is_far_from_the_others_and_large_when_a_neighbour_is_nearer(self):
        ids = torch.tensor([0, 0, 1, 1])
        apart = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]])
        mixed = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
        assert float(supervised_contrastive(apart, ids)) < 0.1 < 5.0 < float(supervised_contrastive(mixed, ids))

    def test_a_collapsed_embedding_sits_at_the_log_of_the_batch_and_is_pushed_out_of_it(self):
        """Both triplet forms collapsed on JRDB, every val cosine above 0.986: batch-hard mining picks a mislabelled
        positive in a crowd as the hardest and pulls everything together. Every positive against every negative does not
        mine, and a near-collapsed batch is pushed apart."""
        torch.manual_seed(0)
        e = torch.nn.functional.normalize(torch.tensor([[1.0, 0.0]]).repeat(4, 1) + 1e-2 * torch.randn(4, 2), dim=1).requires_grad_(True)
        loss = supervised_contrastive(e, torch.tensor([0, 0, 1, 1]))
        loss.backward()
        assert float(loss.detach()) == pytest.approx(np.log(3.0), abs=0.2) and float(e.grad.abs().sum()) > 0.0

    def test_an_anchor_with_no_positive_leaves_the_mean(self):
        e = torch.nn.functional.normalize(torch.randn(3, 4), dim=1).requires_grad_(True)
        loss = supervised_contrastive(e, torch.tensor([0, 1, 2]))
        loss.backward()
        assert float(loss.detach()) == 0.0 and e.grad is not None

    def test_the_reading_reports_how_far_the_vectors_spread(self):
        vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        pairs = (np.array([0, 0, 0]), np.array([1, 2, 3]), np.array([True, False, False]))
        spread = cosine_spread(vectors, pairs)
        assert spread["same_median"] == pytest.approx(1.0) and spread["different_median"] == pytest.approx(-0.5)
        assert spread["all_q05"] < spread["all_q95"]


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

    def test_the_queued_embedding_reads_the_stage_2_the_identity_replay_reads_and_the_replay_reads_it_after(self):
        import queue_identity as q
        replay, appearance, looked = q.JOBS

        def flag(job, name):
            return job.cli[job.cli.index(name) + 1]
        assert appearance.cli[0] == "appearance_embedding.py" and flag(appearance, "--stage2") == flag(replay, "--stage2") == flag(looked, "--stage2")
        assert looked.needs == (appearance.name,) and Path(flag(looked, "--appearance")).parent == Path(flag(appearance, "--out"))
        assert flag(looked, "--memory") == flag(replay, "--memory") and flag(looked, "--out") != flag(replay, "--out")

    def test_the_auc_is_one_for_a_perfect_ranking_zero_for_a_reversed_one_and_a_half_for_ties(self):
        positive = np.array([True, True, False, False])
        assert roc_auc(np.array([0.9, 0.8, 0.2, 0.1]), positive) == 1.0
        assert roc_auc(np.array([0.1, 0.2, 0.8, 0.9]), positive) == 0.0
        assert roc_auc(np.ones(4), positive) == 0.5
