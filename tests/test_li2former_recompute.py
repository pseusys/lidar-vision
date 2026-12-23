"""Li2Former at its authors' batch of 16 recomputes its activations in the backward pass instead of storing them
(decided 2026-12-18): the same network, the same gradients and the same running statistics, in less memory.

At batch 16 on DROW their backbone sees 36,000 cutouts a step (16 scans x 450 beams x 5 scans of history), and the
activations it stored for the backward pass passed one process's ~10.75 GiB on this GPU at the first step. Recomputed,
each block keeps only its input. Two things could make that a different run: dropout drawing other masks in the
recomputation, and BatchNorm updating its running statistics a second time on the same batch. Both are tested here.
"""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from takheliped.detectors.li2former_official import OfficialLi2FormerDetector  # noqa: E402

N_BEAMS = 16
T = 5


def _pair():
    """The same weights twice, the second recomputing its activations."""
    torch.manual_seed(0)
    stored = OfficialLi2FormerDetector()
    recomputed = copy.deepcopy(stored)
    recomputed.recompute_activations()
    return stored, recomputed


def _scans(batch: int = 2) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.rand(batch, N_BEAMS, T, OfficialLi2FormerDetector.N_SAMP, generator=generator) * 0.5


def _step(net, scans):
    """One training forward and backward, the dropout masks drawn from the same seed."""
    net.train()
    torch.manual_seed(2)
    logits, votes = net(scans)
    (logits.square().mean() + votes.square().mean()).backward()
    return logits.detach(), votes.detach()


def _batchnorms(net):
    return {name: module for name, module in net.named_modules() if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)}


class TestTheSameRun:
    def test_the_predictions_are_the_same(self):
        stored, recomputed = _pair()
        scans = _scans()
        for theirs, ours in zip(_step(stored, scans), _step(recomputed, scans)):
            torch.testing.assert_close(ours, theirs)

    def test_every_gradient_is_the_same(self):
        stored, recomputed = _pair()
        scans = _scans()
        _step(stored, scans)
        _step(recomputed, scans)
        grads = dict(recomputed.named_parameters())
        for name, parameter in stored.named_parameters():
            if parameter.grad is None:
                assert grads[name].grad is None, name
            else:
                torch.testing.assert_close(grads[name].grad, parameter.grad, msg=name)

    def test_batchnorm_updates_its_running_statistics_once_a_step(self):
        """The recomputation runs every BatchNorm forward again in training mode, on the same batch."""
        stored, recomputed = _pair()
        scans = _scans()
        _step(stored, scans)
        _step(recomputed, scans)
        theirs, ours = _batchnorms(stored), _batchnorms(recomputed)
        assert ours.keys() == theirs.keys() and ours
        for name, module in ours.items():
            assert module.num_batches_tracked.item() == 1, name
            torch.testing.assert_close(module.running_mean, theirs[name].running_mean, msg=name)
            torch.testing.assert_close(module.running_var, theirs[name].running_var, msg=name)

    def test_two_steps_stay_the_same(self):
        """The second step's recomputation starts from the statistics the first left, not from any it restored."""
        stored, recomputed = _pair()
        for scans in (_scans(), _scans(3)):
            _step(stored, scans)
            _step(recomputed, scans)
        for name, module in _batchnorms(recomputed).items():
            assert module.num_batches_tracked.item() == 2, name
            torch.testing.assert_close(module.running_var, _batchnorms(stored)[name].running_var, msg=name)

    def test_its_checkpoint_is_the_same(self):
        """Nothing is wrapped, so a checkpoint saved by one loads into the other, key for key."""
        stored, recomputed = _pair()
        assert list(recomputed.state_dict()) == list(stored.state_dict())
        stored.load_state_dict(recomputed.state_dict())

    def test_evaluation_is_untouched(self):
        stored, recomputed = _pair()
        scans = _scans()
        stored.eval(), recomputed.eval()
        with torch.no_grad():
            for theirs, ours in zip(stored(scans), recomputed(scans)):
                torch.testing.assert_close(ours, theirs)


class TestLessMemory:
    def test_it_keeps_a_small_part_of_the_activations_for_the_backward_pass(self):
        """What autograd keeps outside the recomputed parts, against what it keeps with nothing recomputed. Each
        recomputed part's input is held besides, which is the method's cost; the bulk is in the conv layers."""
        stored, recomputed = _pair()
        scans = _scans(4)

        def kept(net) -> int:
            seen = {}

            def pack(tensor):
                seen[(tensor.untyped_storage().data_ptr(), tensor.dtype)] = tensor.untyped_storage().nbytes()
                return tensor

            net.train()
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                logits, votes = net(scans)
            parameters = {(p.untyped_storage().data_ptr(), p.dtype) for p in net.parameters()}
            return sum(size for key, size in seen.items() if key not in parameters)

        assert kept(recomputed) < kept(stored) / 10


class TestTrainPyAsksForIt:
    def test_the_flag_reaches_the_network(self):
        import train
        args = train.build_parser().parse_args(["--detector", "li2former_official", "--recompute-activations"])
        assert args.recompute_activations
        assert train._build_model(args).recomputes_activations

    def test_by_default_nothing_is_recomputed(self):
        import train
        assert not train.build_parser().parse_args(["--detector", "li2former_official"]).recompute_activations
        assert not train._build_model(train._default_args(detector="li2former_official")).recomputes_activations

    def test_another_network_is_refused_rather_than_trained_without_it(self):
        import train
        with pytest.raises(ValueError, match="recompute"):
            train._build_model(SimpleNamespace(**{**vars(train._default_args(detector="drspaam")),
                                                  "recompute_activations": True}))
