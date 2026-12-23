"""`step2 --afm`: Li2Former's adaptive focusing mechanism on stage 2's vote loss, the paper's adaptive version.

Yang et al. (IEEE TIM 2024, Eq. 9-10) weight each positive sample's regression loss by a Gaussian of how far it sits
from the run's historical mean loss -- an exponential moving average of each batch's mean -- with the batch's standard
deviation as the width: `w = alpha * exp(ln(delta) * (l - L*)^2 / sigma^2)`, alpha 1.5 and delta 0.33 as their
Table V reads. Samples near the history weigh most, trivial and hopeless ones least. The paper publishes no rate for
the moving average, so this project's 0.9 is a stated departure; and the released code's fixed-centre form is a
different mechanism, not read here (decided 2026-11-26). The weight reweights each beam's gradient and carries none of
its own. What these tests pin: the weight's shape, the moving average, the loss it makes, the off switch bit for bit,
and the state a resumed run restores.
"""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from train import AdaptiveFocus, compute_loss  # noqa: E402
from train_takheliped import build_parser  # noqa: E402


class TestTheWeight:
    def test_the_first_batch_sets_the_history_to_its_own_mean(self):
        focus = AdaptiveFocus()
        focus.weights(torch.tensor([1.0, 3.0]))
        assert focus.history == pytest.approx(2.0)

    def test_the_history_is_a_moving_average_of_each_batch_s_mean(self):
        focus = AdaptiveFocus(beta=0.9)
        focus.weights(torch.tensor([2.0, 2.0]))
        focus.weights(torch.tensor([4.0, 6.0]))
        assert focus.history == pytest.approx(0.9 * 2.0 + 0.1 * 5.0)

    def test_a_loss_at_the_history_weighs_alpha_and_one_sigma_off_weighs_alpha_delta(self):
        focus = AdaptiveFocus(alpha=1.5, delta=0.33)
        losses = torch.tensor([1.0, 2.0, 3.0])                    # mean 2, population sd sqrt(2/3)
        w = focus.weights(losses)
        sigma = math.sqrt(2.0 / 3.0)
        expected = [1.5 * 0.33 ** ((x - 2.0) ** 2 / sigma ** 2) for x in (1.0, 2.0, 3.0)]
        assert w.tolist() == pytest.approx(expected)
        assert w[1] == pytest.approx(1.5)

    def test_it_is_the_published_constants_by_default(self):
        focus = AdaptiveFocus()
        assert (focus.alpha, focus.delta, focus.beta) == (1.5, 0.33, 0.9)

    def test_a_batch_with_no_spread_weighs_every_beam_alike(self):
        assert AdaptiveFocus().weights(torch.tensor([0.5, 0.5])).tolist() == [1.5, 1.5]
        assert AdaptiveFocus().weights(torch.tensor([0.5])).tolist() == [1.5]

    def test_the_weight_carries_no_gradient(self):
        losses = torch.tensor([1.0, 2.0, 4.0], requires_grad=True)
        assert not AdaptiveFocus().weights(losses).requires_grad

    def test_its_state_round_trips(self):
        focus = AdaptiveFocus()
        focus.weights(torch.tensor([1.0, 3.0]))
        restored = AdaptiveFocus()
        restored.load_state(focus.state())
        assert restored.history == focus.history


def _batch():
    torch.manual_seed(0)
    labels = torch.tensor([0, 3, 3, 0, 3, 3])
    return torch.randn(6, 1), torch.randn(6, 2, requires_grad=True), labels, torch.randn(6, 2)


class TestTheLoss:
    def test_off_the_vote_term_is_the_mse_every_number_on_file_carries(self):
        logits, votes, labels, targets = _batch()
        loss, l_class, l_vote = compute_loss(logits, votes, labels, targets)
        assert l_vote == F.mse_loss(votes[labels != 0], targets[labels != 0]).item()

    def test_on_the_vote_term_is_each_positive_beam_s_mse_weighted(self):
        logits, votes, labels, targets = _batch()
        positive = labels != 0
        per_beam = ((votes[positive] - targets[positive]) ** 2).mean(-1).detach()
        weights = AdaptiveFocus().weights(per_beam)
        _, _, l_vote = compute_loss(logits, votes, labels, targets, focus=AdaptiveFocus())
        assert l_vote == pytest.approx(float((weights * per_beam).mean()))

    def test_each_beam_s_gradient_is_its_own_scaled_by_its_weight(self):
        logits, votes, labels, targets = _batch()
        positive = labels != 0
        focus = AdaptiveFocus()
        loss, _, _ = compute_loss(logits, votes, labels, targets, vote_weight=1.0, focus=focus)
        loss.backward()
        per_beam = ((votes[positive] - targets[positive]) ** 2).mean(-1).detach()
        weights = AdaptiveFocus().weights(per_beam)
        expected = weights[:, None] * (votes[positive] - targets[positive]).detach() / per_beam.numel()
        torch.testing.assert_close(votes.grad[positive], expected)


class TestTheFlag:
    def test_off_unless_asked(self):
        assert build_parser().parse_args(["step2"]).afm is False
