"""`utils/odometry_alignment.py`: a static world seen from two poses lines up under the right conventions only.

The scans are rendered from known poses with the inverse of `sensor_to_world`, so the test pins that the script's
world points are the memory's own, and that each alternative it compares really breaks the alignment.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "library"))
sys.path.insert(0, str(Path(__file__).parent.parent / "utils"))

from odometry_alignment import CONVENTIONS, residual, world_points  # noqa: E402
from takheliped.detectors.takheliped import sensor_to_world, world_to_sensor  # noqa: E402


def _world():
    """Static points on the walls of a 12 x 8 m room, densely sampled."""
    t = np.linspace(0, 1, 400)
    walls = [np.stack([-6 + 12 * t, np.full_like(t, -4)], 1), np.stack([-6 + 12 * t, np.full_like(t, 4)], 1),
             np.stack([np.full_like(t, -6), -4 + 8 * t], 1), np.stack([np.full_like(t, 6), -4 + 8 * t], 1)]
    return np.concatenate(walls)


def _scan(world, pose):
    """The world as the laser at `pose` sees it, as (ranges, bearings): `world_to_sensor`, then the detection frame's
    polar form -- x right = -r sin(phi), y forward = r cos(phi)."""
    xy = world_to_sensor(torch.tensor(world)[None].float(), torch.tensor(pose)[None].float())[0].double().numpy()
    return np.hypot(*xy.T), np.arctan2(-xy[:, 0], xy[:, 1]), np.asarray(pose, np.float64)


def test_its_world_points_are_the_memory_s():
    ranges, bearings, pose = _scan(_world(), (1.0, -0.5, 0.7))
    mine = world_points(ranges, bearings, pose)
    sensor = np.stack([-ranges * np.sin(bearings), ranges * np.cos(bearings)], 1)
    memory = sensor_to_world(torch.tensor(sensor)[None], torch.tensor(pose)[None])[0].numpy()
    np.testing.assert_allclose(mine, memory, atol=1e-6)


def test_the_conventions_in_use_line_a_static_world_up():
    world = _world()
    a, b = _scan(world, (0.0, 0.0, 0.0)), _scan(world, (1.5, 0.8, 0.6))
    assert residual(a, b, CONVENTIONS["as used"]) < 1e-4


@pytest.mark.parametrize("name", [n for n in CONVENTIONS if n != "as used"])
def test_every_alternative_breaks_it(name):
    world = _world()
    a, b = _scan(world, (0.0, 0.0, 0.0)), _scan(world, (1.5, 0.8, 0.6))
    assert residual(a, b, CONVENTIONS[name]) > 0.05
