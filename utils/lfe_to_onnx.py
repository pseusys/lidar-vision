#!/usr/bin/env python3
"""LFE's two DROW-trained models as ONNX graphs, in the form their FROG models were released in, checked against Keras.

`LFEPeaksDetector` and `LFEPPNDetector` run ONNX graphs, which is how LFE released its FROG models. Its DROW models were
trained here with LFE's own code (`lfe_on_drow.py`), and that code saves Keras `.h5` files, which `.venv` cannot load. So this
script converts them, in `.venv-lfe`, where their TensorFlow lives.

LFE's test scripts apply a transform after the network:
- the segmentation model is trained `is_logistic`, and `extract_seg_out` takes the sigmoid of its output;
- `extract_loc_out` takes the sigmoid of the PPN's objectness channel and passes its two offset channels through.
The released FROG graphs include those transforms, so the export appends the same ones.
Each graph is then checked against Keras plus LFE's own transform on real DROW test scans, and a graph that disagrees is not
written.

    ../.venv-lfe/Scripts/python.exe lfe_to_onnx.py              # both graphs, then the check

`.venv-lfe` needs tf2onnx and onnxruntime added to its TensorFlow (`memory/commands.md`). TensorFlow is imported inside
`main`, so `.venv` can import `GRAPHS` from here without it.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from lfe_upstream import DROW_DATA  # noqa: E402 -- paths alone

#: The graphs written, by detector key: what `cpu_latency.py` times on DROW.
GRAPHS = dict(lfe_peaks=DROW_DATA / "LFE_seg_drow.onnx", lfe_ppn=DROW_DATA / "LFE_PPN_drow.onnx")
MODELS = dict(lfe_peaks=DROW_DATA / "LFE_seg_drow.h5", lfe_ppn=DROW_DATA / "LFE_PPN_drow.h5")
SCANS = DROW_DATA / "drow_test.h5"
SCAN_NEAR, SCAN_FAR = 0.2, 15.0         # LFE's DataLoader at DROW's 450 beams
TOLERANCE = 1e-4                        # the largest difference allowed between the ONNX graph and Keras plus LFE's transform
OPSET = 13


def their_transform(name: str, raw: np.ndarray) -> np.ndarray:
    """`extract_seg_out`'s sigmoid, or `extract_loc_out`'s sigmoid on objectness alone, applied to Keras's raw output."""
    out = np.array(raw, dtype=np.float32)
    if name == "lfe_peaks":
        return 1.0 / (1.0 + np.exp(-out))
    out[..., 0] = 1.0 / (1.0 + np.exp(-out[..., 0]))
    return out


def with_their_transform(tf, model, name: str):
    """The Keras model with LFE's post-network transform appended, so the graph returns what their test scripts score."""
    y = model.output                    # the appended layers are named: their models already hold Keras's default names
    if name == "lfe_peaks":
        y = tf.keras.layers.Activation("sigmoid", name="their_sigmoid")(y)
    else:
        objectness = tf.keras.layers.Activation("sigmoid", name="their_sigmoid")(y[..., :1])
        y = tf.keras.layers.Concatenate(axis=-1, name="their_offsets")([objectness, y[..., 1:3]])
    return tf.keras.Model(model.input, y, name=f"{model.name}_with_transform")


def normalised_scans(count: int) -> np.ndarray:
    """`count` DROW test scans spread over the split, normalised as LFE's DataLoader does: (count, 450, 1)."""
    import h5py                                                     # noqa: PLC0415

    with h5py.File(SCANS, "r") as f:
        scans = f["scans"]
        rows = np.linspace(0, len(scans) - 1, count).astype(int)
        picked = np.stack([scans[i] for i in rows]).astype(np.float32)
    return (1.0 - np.clip(picked, SCAN_NEAR, SCAN_FAR) / SCAN_FAR)[:, :, None]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-scans", type=int, default=64, help="DROW test scans the graphs are checked on")
    args = parser.parse_args()

    import onnxruntime                                              # noqa: PLC0415
    import tensorflow as tf                                         # noqa: PLC0415
    import tf2onnx                                                  # noqa: PLC0415

    scans = normalised_scans(args.check_scans)
    failed = False
    for name, source in MODELS.items():
        model = tf.keras.models.load_model(source, compile=False)
        graph = with_their_transform(tf, model, name)
        signature = (tf.TensorSpec((None, None, 1), tf.float32, name="scan"),)
        proto, _ = tf2onnx.convert.from_keras(graph, input_signature=signature, opset=OPSET)
        session = onnxruntime.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
        worst = 0.0
        for scan in scans:                                          # batch 1, as the detectors call it
            expected = their_transform(name, model(scan[None], training=False).numpy())
            got = session.run(None, {session.get_inputs()[0].name: scan[None]})[0]
            if got.shape != expected.shape:
                raise ValueError(f"{name}: the graph returns {got.shape}, Keras {expected.shape}")
            worst = max(worst, float(np.abs(got - expected).max()))
        print(f"{name}: {source.name} -> output {tuple(expected.shape)}, largest difference from Keras {worst:.2e} "
              f"over {len(scans)} DROW test scans", flush=True)
        if worst > TOLERANCE:
            print(f"{name}: over the {TOLERANCE:g} tolerance, not written", flush=True)
            failed = True
            continue
        GRAPHS[name].write_bytes(proto.SerializeToString())
        print(f"wrote {GRAPHS[name]}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
