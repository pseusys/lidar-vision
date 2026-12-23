#!/usr/bin/env python3
"""LFE trained on DROW by its authors' own code, one seed, its result left as it is (decided 2026-12-11).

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
from pathlib import Path

from lfe_upstream import DROW_DATA as DATA
from lfe_upstream import UPSTREAM
from queue_phase4 import GATE, RESULTS
from run_queue import Job, main

#: Each head: their training script, their test script, and the model's name before its dataset's.
HEADS = {"seg": ("train_segmentation.py", "test_segmentation.py", "LFE_seg"),
         "ppn": ("train_localization.py", "test_localization.py", "LFE_PPN")}


def lfe_jobs(dataset: str, data: Path, splits: tuple, scan: tuple = (), test_scan: tuple = (), window: tuple = ()) -> list:
    """Both heads' chain on `dataset` written to `data` by `lfe_on_drow.py export`: the segmentation head, PPN on its
    backbone, each run by their test script on `splits` and scored here. `scan` is `lfe_upstream.py --scan`'s entry
    for a dataset their loader does not know, given to every script of theirs; `test_scan` is the test file's, where
    it is written on another scan than training's (Sixth-Sense's full circle). `window`, (first, count), is the rays
    the training files label, `lfe_upstream.py --window`'s, given to the two training scripts alone."""
    files = {name: data / f"{dataset}_{name}.h5" for name in ("train_val", "train", "test")}

    def reads(split: str) -> tuple:
        entry = test_scan if split == "test" and test_scan else scan
        return ("--scan", *(str(v) for v in entry)) if entry else ()

    def upstream(name: str, script: str, *settings: str, collect: tuple, needs: tuple, split: str = "train_val",
                 keeps: tuple = ()) -> Job:
        """One of their scripts run as released, configured by `settings` alone, its product copied to a fixed path
        under their repository -- `data` holds the exported files, which a dataset may share with another."""
        return Job(name=name, outputs=(UPSTREAM / collect[1],), needs=needs,
                   cli=("lfe_upstream.py", script, "--as", f"{dataset}_{name}.py", "--set", *settings, "--collect", *collect,
                        *reads(split), *keeps))

    def trained(head: str, *settings: str, needs: tuple) -> Job:
        train, _, model = HEADS[head]
        model = f"{model}_{dataset}"
        return upstream(f"lfe_{dataset}_{head}", train, f"DATASET_FILE={files['train_val']}", f"MODEL_NAME={model}", *settings,
                        collect=(f"out/{model}_*/{model}_*.h5", f"{dataset}/{model}.h5"), needs=needs,
                        keeps=("--window", *(str(v) for v in window)) if window else ())

    def tested(head: str, split: str) -> Job:
        _, test, model = HEADS[head]
        model = f"{model}_{dataset}"
        return upstream(f"lfe_{dataset}_{head}_on_{split}", test, f"DATASET_FILE={files[split]}",
                        f"MODEL_FILE={dataset}/{model}.h5", collect=(f"test/{dataset}/{model}.npz", f"{dataset}/{model}_{split}.npz"),
                        needs=(f"lfe_{dataset}_{head}",), split=split)

    def scored(head: str, split: str) -> Job:
        npz, out = UPSTREAM / dataset / f"{HEADS[head][2]}_{dataset}_{split}.npz", RESULTS / f"lfe_{dataset}_{head}_{split}.json"
        return Job(name=f"lfe_{dataset}_{head}_{split}_scored", outputs=(out,), needs=(f"lfe_{dataset}_{head}_on_{split}",),
                   cli=("lfe_on_drow.py", "score", str(npz), "--dataset", dataset, "--split", split, "--json", str(out)))

    export = Job(name=f"lfe_{dataset}_export", outputs=tuple(files.values()),
                 cli=("lfe_on_drow.py", "export", "--dataset", dataset, "--out", str(data)))
    return [export,
            trained("seg", needs=(export.name,)),
            trained("ppn", f"BACKBONE_MODEL={dataset}/{HEADS['seg'][2]}_{dataset}.h5", needs=(f"lfe_{dataset}_seg",)),
            *(job for head in HEADS for split in splits for job in (tested(head, split), scored(head, split)))]


DATASETS = {name: DATA / f"drow_{name}.h5" for name in ("train_val", "train", "test")}
MODELS = {head: DATA / f"{model}_drow.h5" for head, (_, _, model) in HEADS.items()}


def _released(split: str) -> Job:
    out = RESULTS / f"lfe_released_frog_{split}.json"
    return Job(name=f"lfe_released_frog_{split}", outputs=(out,),
               cli=("evaluate.py", "--dataset", "frog", "--split", split, "--lfe-peaks", "--lfe-ppn", "--no-bench", "--out", str(out)))


JOBS = [*lfe_jobs("drow", DATA, ("test", "train")), *(_released(split) for split in ("test", "train"))]


if __name__ == "__main__":
    raise SystemExit(main(JOBS, gate=GATE))
