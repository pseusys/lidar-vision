#!/usr/bin/env python3
"""LFE trained on DROW by its authors' own code, one seed, its result left as it is (owner, 2026-12-11).

A published whole-scan model on DROW: if LFE's train / test AP sits near this project's stage 2 (2.16) and far from
the cutout's (1.05), whole-scan models transfer poorly on DROW whoever designed them; near the cutout's, the gap is this
project's own. Both of LFE's heads are trained as their repository trains them on FROG -- the segmentation network
(LFE-Peaks), then the proposal network on its backbone (LFE-PPN) -- on DROW's official train split with its val split
for their early stopping, on the CPU, in `.venv-lfe`. Their test scripts then run each head on DROW test and train, and
`lfe_on_drow.py score` scores what they wrote as `evaluate.py` scores every DROW model. The released FROG weights are
scored on FROG train and test by `evaluate.py`, so LFE has the same ratio on the dataset it was published on.

    python queue_lfe_drow.py --list
    python queue_lfe_drow.py

About two hours: 26 s an epoch for the segmentation head and 16 s for PPN on the CPU, at most 100 each, on
DROW's 11,232 training scans with a person in them. Launch detached through the Task Scheduler,
behind `conhost.exe --headless`, as `memory/long-running-tasks.md` shows.
"""
from lfe_upstream import DROW_DATA as DATA
from queue_phase4 import GATE, RESULTS
from run_queue import Job, main

DATASETS = {name: DATA / f"drow_{name}.h5" for name in ("train_val", "train", "test")}
#: Each head: their training script, their test script, and the model's name.
HEADS = {"seg": ("train_segmentation.py", "test_segmentation.py", "LFE_seg_drow"),
         "ppn": ("train_localization.py", "test_localization.py", "LFE_PPN_drow")}
MODELS = {head: DATA / f"{model}.h5" for head, (_, _, model) in HEADS.items()}


def _upstream(name: str, script: str, *settings: str, collect: tuple, needs: tuple) -> Job:
    """One of their scripts run as released, configured by `settings` alone, its product copied to a fixed path."""
    return Job(name=name, outputs=(DATA / collect[1].removeprefix("drow/"),), needs=needs,
               cli=("lfe_upstream.py", script, "--as", f"drow_{name}.py", "--set", *settings, "--collect", *collect))


def _trained(head: str, *settings: str, needs: tuple) -> Job:
    train, _, model = HEADS[head]
    return _upstream(f"lfe_drow_{head}", train, f"DATASET_FILE={DATASETS['train_val']}", f"MODEL_NAME={model}", *settings,
                     collect=(f"out/{model}_*/{model}_*.h5", f"drow/{model}.h5"), needs=needs)


def _tested(head: str, split: str) -> Job:
    _, test, model = HEADS[head]
    return _upstream(f"lfe_drow_{head}_on_{split}", test, f"DATASET_FILE={DATASETS[split]}", f"MODEL_FILE=drow/{model}.h5",
                     collect=(f"test/drow/{model}.npz", f"drow/{model}_{split}.npz"), needs=(f"lfe_drow_{head}",))


def _scored(head: str, split: str) -> Job:
    npz, out = DATA / f"{HEADS[head][2]}_{split}.npz", RESULTS / f"lfe_drow_{head}_{split}.json"
    return Job(name=f"lfe_drow_{head}_{split}_scored", outputs=(out,), needs=(f"lfe_drow_{head}_on_{split}",),
               cli=("lfe_on_drow.py", "score", str(npz), "--split", split, "--json", str(out)))


def _released(split: str) -> Job:
    out = RESULTS / f"lfe_released_frog_{split}.json"
    return Job(name=f"lfe_released_frog_{split}", outputs=(out,),
               cli=("evaluate.py", "--dataset", "frog", "--split", split, "--lfe-peaks", "--lfe-ppn", "--no-bench", "--out", str(out)))


EXPORT = Job(name="lfe_drow_export", outputs=tuple(DATASETS.values()), cli=("lfe_on_drow.py", "export"))
JOBS = [EXPORT,
        _trained("seg", needs=(EXPORT.name,)),
        _trained("ppn", f"BACKBONE_MODEL=drow/{HEADS['seg'][2]}.h5", needs=("lfe_drow_seg",)),
        *(job for head in HEADS for split in ("test", "train") for job in (_tested(head, split), _scored(head, split))),
        *(_released(split) for split in ("test", "train"))]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
