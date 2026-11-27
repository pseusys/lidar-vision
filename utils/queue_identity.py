#!/usr/bin/env python3
"""Identity over time at seed 0, before phase 4 (owner, 2026-11-26): does the memory keep one person in one slot?

`identity_replay.py` on JRDB's frozen whole detector (77.32% at seed 0), whose labels carry identities: IDF1, ID
switches and time on target for the memory and for SORT on its stage 2. It loads the split's candidates and scans,
so it runs alone on the host, between two training chains.

Then the appearance embedding the owner asked to try at seed 0 (2026-11-27): `appearance_embedding.py` trains a head
on JRDB's training identities through the same stage 2 and reads its verification AUC on val and test; then the replay
again with the whole detector's gallery choosing its heir by look as well as place, chosen on val and read on test
beside the place-only gallery. The replay runs whatever the AUC says, since its few minutes give the answer in the
unit that matters.

    python queue_identity.py --list
    python queue_identity.py
"""
from queue_jrdb import BEST
from run_queue import CHECKPOINTS, REPO, Job, main

RESULTS = REPO / "results"
JRDB_STAGE2 = CHECKPOINTS / "jrdb_field_k5_enclose_s0" / BEST
JRDB_MEMORY = CHECKPOINTS / "jrdb_field_k5_enclose_oof_nofeat_long_slots64_stage3_s0" / "step3a_object_memory.best.pth"
APPEARANCE = CHECKPOINTS / "jrdb_appearance_s0"

JOBS = [Job(name="identity_jrdb_s0", outputs=(RESULTS / "identity_jrdb_s0.json",),
            cli=("identity_replay.py", "--dataset", "jrdb", "--stage2", str(JRDB_STAGE2), "--memory", str(JRDB_MEMORY),
                 "--out", str(RESULTS / "identity_jrdb_s0.json"))),
        Job(name="appearance_jrdb_s0", outputs=(APPEARANCE / "appearance.json",),
            cli=("appearance_embedding.py", "--stage2", str(JRDB_STAGE2), "--out", str(APPEARANCE))),
        Job(name="identity_jrdb_appearance_s0", outputs=(RESULTS / "identity_jrdb_appearance_s0.json",), needs=("appearance_jrdb_s0",),
            cli=("identity_replay.py", "--dataset", "jrdb", "--stage2", str(JRDB_STAGE2), "--memory", str(JRDB_MEMORY),
                 "--appearance", str(APPEARANCE / "appearance_head.pth"), "--out", str(RESULTS / "identity_jrdb_appearance_s0.json")))]


if __name__ == "__main__":
    raise SystemExit(main(JOBS))
