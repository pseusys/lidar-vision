# Deployment — the ROS/Docker pipeline on RobAIR

*keywords:* ROS, Docker, RobAIR, deploy, launch-docker, conf.env, node, follow-me, not deployed, rule-based detector, algorithmic_detector, AlgorithmicDetector, Aycard

Full build/setup documentation for the Docker image is [`../docs/ROS_IMAGE.md`](../docs/ROS_IMAGE.md).
This file is the operational summary: what actually runs, and what silently doesn't.

## The one deploy command

```bash
make launch-docker-local            # laptop only, ROBAIR_IP forced to 127.0.0.1
make launch-docker-robot            # against the real robot, default ROBAIR_IP=192.168.1.201
```

Both run `docker compose -f deploy/docker/docker-compose.yml up --force-recreate roslaunch`, which rebuilds the ROS package from whatever is on disk in `deploy/takheliped/` at that moment — there is no CI auto-deploy step; a code change reaches the robot only when someone runs one of these commands by hand.
`make build-image` builds the underlying Docker image (also built by CI on pushes touching `deploy/docker/**`, `library/**`, or the `Makefile`); it does not launch anything.

> **None of these three commands work on the current development host** (verified 2026-10-30): it has no `docker` on `PATH`, no daemon, and no Docker inside WSL, and its WSL2/Ubuntu has no ROS. "Laptop only" above means *a* laptop with Docker, **not this one**. CI still builds the image on the paths listed, so the image exists; it just cannot be built, launched or exercised from here. Anything whose value lands on the robot is therefore unverifiable in this working environment and must be reported as reasoned, not demonstrated — see [`gotchas.md`](gotchas.md).

## What actually runs today

Only `DrowDetector` — the published DROW cutout network — is wired into any ROS node.
None of this project's newer work (`SpaceTimeCNNDetector`, `TAKHeLiPeD`, the real-odometry pipeline, `SimpleTracker`) has ever been integrated into a ROS node; reaching the robot with any of them needs real node-integration work, not just training-side work.
Checking TAKHeLiPeD in ROS, or at least inside the image, is an open row in [`../TODO.md`](../TODO.md).
Node enable/disable, topic names, and every tuning constant go through `deploy/conf.env` — see the file itself for the full variable list, and `dos-and-donts.md` for why it shouldn't be tuned against the live robot.

```mermaid
---
title: lidar-vision pipeline
---

stateDiagram-v2
    live_source: Live data source
    file_source: File data source
    detection_output: "Follow me behavior" pipeline
    annotation_file: Annotations *.csv file(s)

    live_source --> live_loader
    file_source --> file_loader

    tracker --> detection_output
    data_annotator --> annotation_file

    state takheliped {
        state raw_data <<choice>>
        live_loader --> raw_data
        file_loader --> raw_data
        file_loader --> visualizer
        raw_data --> algorithmic_detector
        raw_data --> DROW_detector
        raw_data --> data_annotator
        algorithmic_detector --> tracker
        algorithmic_detector --> visualizer
        DROW_detector --> tracker
        DROW_detector --> visualizer
        tracker --> visualizer
    }
```

| Node | Role | Silent-failure note |
| --- | --- | --- |
| `live_loader` | Ingests `scan`/`scan2`/`odom` topics, aggregates top+bottom lidar, publishes `raw_data`. | Disabled by default (`LIVE_LOADER=false`) — a robot session with it off silently has no live sensor input, only file replay. |
| `file_loader` | Replays a DROW-format split (default `test`) as `raw_data` + annotations every 5th scan. | — |
| `visualizer` | Publishes everything to RVIZ; `flatten` zeroes the z-coordinate. | — |
| `algorithmic_detector` | Runs the C++ `AlgorithmicDetector` from `library/cpp_core/`: **prof. O. Aycard's algorithm and implementation**, a two-tier leg+chest clustering-and-tracking detector (`sources/detector.cpp`, "Written by O. Aycard"), credited as his wherever it is reported. It returns positions with no confidence, so it scores as one F1 point, not AP. It was never published and so cannot be cited; it left the research comparison on 2026-12-14 and lives on the robot only. 13 tunable constructor params in `conf.env`. | Not duplicated: `deploy/takheliped/src/algorithmic_detector.cpp` is a ROS wrapper around the shared library — see `dos-and-donts.md`. |
| `DROW_detector` | Runs the published DROW network. `threshold` (default 0.80) + `persons_only`. | No GPU on the laptop or RobAIR -> runs at ~1 Hz, not the paper's real-time rate. |
| `data_annotator` | RVIZ-driven manual re-annotation. | Must run exclusive of every other node. |
| `tracker` (`PersonTracker`) | Tracks one person from one detector's output; policies `first`/`closest`/`tracked`/`none`. | Always publishes a position — falls back to robot-local `(0,0)` when nothing is tracked, which looks like a valid detection if not checked. |

Debug builds default to `RelWithDebInfo` with GDB available (`deploy/takheliped/CMakeLists.txt`); attach with `launch-prefix="gdb -batch -ex run -ex bt --args"`.

## Notes specific to RobAIR

- RobAIR's own LiDAR: 725 rays, ~255 deg FoV.
  Camera FoV is narrower (rays 315-430).
- DROW's paper used 12.5 Hz; this deployment runs the node at 10 Hz for compatibility.
