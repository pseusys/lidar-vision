#!/usr/bin/env python3
"""Write `<stem>.circular.pth` beside a stage-2 checkpoint: the same weights read round a full circle
(`train_takheliped.stamp_circular`), for scoring a network trained without a seam on a full-circle scan.

    python stamp_circular.py ../checkpoints_three_horizon/<run>/step2_calibration.best.pth
"""
import sys
from argparse import ArgumentParser
from pathlib import Path

from train_takheliped import stamp_circular


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage2", type=Path)
    args = parser.parse_args()
    print(f"wrote {stamp_circular(args.stage2)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
