#!/usr/bin/env python3
"""Online adaptation to an unseen place, seed 0, before phase 4 (owner, 2026-11-26): is there any gain at all?

`place_adaptation.py` on each dataset's frozen seed-0 whole detector, seven arms: the frozen detector through the same
live path, and stage 2, the memory or both adapting, each on static-structure labels alone and with the memory's
tracks added. DROW, JRDB and Sixth-Sense test in places unseen in training; FROG, which does not, is the control.
Sixth-Sense's detector is tonight's (`queue_sixth_sense.py`), so its arms come last.

    python queue_adaptation.py --list
    python queue_adaptation.py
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


def arm(dataset: str, adapt: str, labels: str) -> Job:
    name = f"adapt_{dataset}_{adapt}_{labels.replace('+', '_')}_s0"
    out = RESULTS / f"{name}.json"
    return Job(name=name, outputs=(out,), cli=("place_adaptation.py", "--memory", str(DETECTORS[dataset]), "--adapt", adapt,
                                              "--labels", labels, "--out", str(out)))


JOBS = [arm(dataset, adapt, labels) for dataset in DETECTORS for adapt, labels in ARMS]


if __name__ == "__main__":
    raise SystemExit(main(JOBS))
