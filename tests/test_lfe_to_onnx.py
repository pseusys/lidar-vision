"""LFE's models trained here, as the ONNX graphs the timing tool reads: on every dataset its queue trained it on, each
graph converted from the model that queue collects, and checked against Keras on that dataset's own test scans at its
own range."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

import cpu_latency  # noqa: E402
import lfe_to_onnx  # noqa: E402
import lfe_upstream  # noqa: E402
import queue_lfe_drow  # noqa: E402
import queue_lfe_jrdb  # noqa: E402
import queue_sixth_sense_third_party  # noqa: E402

QUEUES = {"drow": queue_lfe_drow.JOBS, "jrdb": queue_lfe_jrdb.JOBS, "sixth-sense": queue_sixth_sense_third_party.JOBS}


@pytest.mark.parametrize("dataset", sorted(QUEUES))
def test_each_graph_is_converted_from_the_model_its_queue_trains(dataset):
    collected = {job.outputs[0] for job in QUEUES[dataset] if job.name in (f"lfe_{dataset}_seg", f"lfe_{dataset}_ppn")}
    assert set(lfe_to_onnx.MODELS[dataset].values()) == collected
    for name, graph in lfe_to_onnx.GRAPHS[dataset].items():
        assert graph == lfe_to_onnx.MODELS[dataset][name].with_suffix(".onnx")


def test_the_timing_tool_reads_the_graphs_it_writes():
    assert cpu_latency.LFE_GRAPHS == lfe_to_onnx.GRAPHS


@pytest.mark.parametrize("dataset, far", [("drow", 15.0), ("jrdb", 25.0), ("sixth-sense", 10.0)])
def test_each_graph_is_checked_on_its_datasets_own_test_at_its_range(dataset, far):
    scans, scan_far = lfe_to_onnx.CHECKED_ON[dataset]
    assert scans == lfe_upstream.UPSTREAM / dataset / f"{dataset}_test.h5" and scan_far == far
