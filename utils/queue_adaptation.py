#!/usr/bin/env python3
"""Online adaptation to an unseen place, seed 0, before phase 4 (decided 2026-11-26): is there any gain at all?

`place_adaptation.py` on each dataset's frozen seed-0 whole detector. **The check comes first** (decided 2026-11-27): every
adapting arm of the screen collapsed -- "have we implemented it correctly? Maybe decreasing learning rate or slowing
adaptation could work?"): on JRDB, whose recordings play fastest, the oracle and the cleaned static labels test the
machinery and the labels' noise, and plain SGD, smaller Adam steps and an anchor to the frozen head test the step size.

The screen follows, seven arms per dataset: the frozen detector through the same live path, and stage 2, the memory or
both adapting, each on static-structure labels alone and with the memory's tracks added. DROW, JRDB and Sixth-Sense test
in places unseen in training; FROG, which does not, is the control. Sixth-Sense's detector is the one
`queue_sixth_sense.py` trains, so its arms come last.

    python queue_adaptation.py --list
    python queue_adaptation.py --steps <the check's names>
"""
from run_queue import CHECKPOINTS, REPO, Job, main

RESULTS = REPO / "results" / "adaptation"
MEMORY = "step3a_object_memory.best.pth"
DETECTORS = {
    "jrdb": CHECKPOINTS / "jrdb_field_k5_enclose_oof_nofeat_long_slots64_stage3_s0" / MEMORY,
    "drow": CHECKPOINTS / "drow_softmax_k5_transplant_roll30_densified_day_oof_nofeat_slots64_long_stage3_s0" / MEMORY,
    "frog": CHECKPOINTS / "frog_freeze_rec_oof_nofeat_slots64_stage3_s0" / MEMORY,
    "sixth-sense": CHECKPOINTS / "sixth_sense_field_k5_enclose_oof_nofeat_long_slots64_stage3_s0" / MEMORY,
}
ARMS = [("none", "static")] + [(adapt, labels) for adapt in ("stage2", "memory", "both") for labels in ("static", "static+tracks")]
#: The check, on JRDB: (part, labels, optimizer, learning rate, anchor). The screen's step was Adam at 1e-4, no anchor.
CHECKS = [
    ("stage2", "oracle", "adam", 1e-4, 0.0),
    ("stage2", "oracle", "sgd", 1e-2, 0.0),
    ("stage2", "static-clean", "adam", 1e-4, 0.0),
    ("stage2", "static-clean", "sgd", 1e-2, 0.0),
    ("stage2", "static", "adam", 1e-5, 0.0),
    ("stage2", "static", "adam", 1e-6, 0.0),
    ("stage2", "static", "sgd", 1e-2, 0.0),
    ("stage2", "static", "sgd", 1e-3, 0.0),
    ("stage2", "static", "adam", 1e-4, 1.0),
    ("memory", "oracle", "adam", 1e-4, 0.0),
    ("memory", "static", "sgd", 1e-2, 0.0),
    ("memory", "static", "adam", 1e-6, 0.0),
]


def arm(dataset: str, adapt: str, labels: str) -> Job:
    name = f"adapt_{dataset}_{adapt}_{labels.replace('+', '_')}_s0"
    out = RESULTS / f"{name}.json"
    return Job(name=name, outputs=(out,), cli=("place_adaptation.py", "--memory", str(DETECTORS[dataset]), "--adapt", adapt,
                                              "--labels", labels, "--out", str(out)))


def check(dataset: str, adapt: str, labels: str, optimizer: str, lr: float, anchor: float) -> Job:
    name = f"adapt_{dataset}_{adapt}_{labels.replace('+', '_')}_{optimizer}{lr:g}" + (f"_anchor{anchor:g}" if anchor else "") + "_s0"
    out = RESULTS / f"{name}.json"
    return Job(name=name, outputs=(out,), cli=("place_adaptation.py", "--memory", str(DETECTORS[dataset]), "--adapt", adapt,
                                              "--labels", labels, "--optimizer", optimizer, "--lr", f"{lr:g}", "--anchor", f"{anchor:g}",
                                              "--out", str(out)))


JOBS = [check("jrdb", *row) for row in CHECKS] + [arm(dataset, adapt, labels) for dataset in DETECTORS for adapt, labels in ARMS]


if __name__ == "__main__":
    raise SystemExit(main(JOBS))
