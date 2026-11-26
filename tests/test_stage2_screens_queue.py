"""What `utils/queue_stage2_screens.py` runs: each arm is its dataset's adopted stage-2 command with one flag added.

The reference runs are the ones the arms are read against -- DROW's combined stage 2 at 60.64% and JRDB's per-beam
stage 2 with the synthetic room at 71.11% -- so an arm that differs from its reference in anything but its own flag
would put a second change inside the comparison.
"""
import sys
from pathlib import Path

UTILS = Path(__file__).resolve().parents[1] / "utils"
if str(UTILS) not in sys.path:
    sys.path.insert(0, str(UTILS))

import queue_combined_drow as combined  # noqa: E402
import queue_phase2 as phase2  # noqa: E402
import queue_stage2_screens as q  # noqa: E402
from train_takheliped import build_parser  # noqa: E402


def parsed(cli):
    assert cli[0] == "train_takheliped.py" and cli[1] == "step2"
    return vars(build_parser().parse_args(list(cli[1:])))


def differences(arm, reference):
    a, b = parsed(arm.cli), parsed(reference.cli)
    return {k: a[k] for k in a if k != "out_dir" and a[k] != b.get(k)}


def job(name):
    return next(j for j in q.JOBS if j.name == name)


DROW_REFERENCE = next(j for j in combined.STAGE2 if j.name == f"{combined.NAME}_s0")
JRDB_REFERENCE = next(j for j in phase2.JOBS if j.name == "jrdb_field_k5_enclose_s0" and j.cli[1] == "step2")


class TestEachArmIsItsReferencePlusOneFlag:
    def test_batch_attention_on_drow(self):
        assert differences(job(f"{combined.NAME}_batch_attention_s0"), DROW_REFERENCE) == {"batch_attention": True}

    def test_batch_attention_on_jrdb(self):
        assert differences(job("jrdb_field_k5_enclose_batch_attention_s0"), JRDB_REFERENCE) == {"batch_attention": True}

    def test_circular_padding_on_jrdb_alone(self):
        assert differences(job("jrdb_field_k5_enclose_circular_s0"), JRDB_REFERENCE) == {"circular": True}
        assert not any("--circular" in j.cli for j in q.JOBS if "--dataset" in j.cli and "drow" in j.cli)

    def test_adaptive_focusing_on_drow(self):
        assert differences(job(f"{combined.NAME}_afm_s0"), DROW_REFERENCE) == {"afm": True}

    def test_adaptive_focusing_on_jrdb(self):
        assert differences(job("jrdb_field_k5_enclose_afm_s0"), JRDB_REFERENCE) == {"afm": True}

    def test_the_gate_is_the_whole_suite_less_the_flaky_gpu_test_alone(self):
        cli = q.SCREENS_GATE.cli
        assert cli[:3] == ("-m", "pytest", "tests") and cli.count("--deselect") == 1
        assert cli[-1].startswith("tests/test_jrdb_cutout_training.py::TestTheRecipeTrains::")

    def test_five_arms_each_writing_its_own_directory(self):
        outputs = [j.outputs[0].parent.name for j in q.JOBS]
        assert len(q.JOBS) == 5 and len(set(outputs)) == 5 and all(name.endswith("_s0") for name in outputs)
        assert {DROW_REFERENCE.outputs[0].parent.name, JRDB_REFERENCE.outputs[0].parent.name}.isdisjoint(outputs)
