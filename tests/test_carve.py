import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "splat"))
from carve import depth_stack, floaters, free_space_votes  # noqa: E402


def test_carves_only_splats_in_measured_free_space():
    # four cameras at the origin looking down +z at a wall 2 m away (camera frame = world frame)
    K = torch.tensor([[50.0, 0, 32], [0, 50.0, 24], [0, 0, 1]])
    V = torch.eye(4)
    depth = torch.full((48, 64), 2.0)
    depth[20:28, 28:36] = 1.0                                  # a box the LiDAR measured at 1 m
    near, valid = depth_stack([depth] * 4, "cpu")
    means = torch.tensor([[0.3, 0.0, 1.0],     # floater: wall measured at 2 m behind it
                          [0.0, 0.0, 1.0],     # on the measured box
                          [0.3, 0.0, 2.0],     # on the wall
                          [0.3, 0.0, 3.0]])    # behind the wall: occluded, no evidence
    empty, seen = free_space_votes(means, [V] * 4, [K] * 4, [(64, 48)] * 4, near, valid)
    assert floaters(empty, seen).tolist() == [True, False, False, False]
    # a thin object caught by the LiDAR in a neighbouring pixel is protected by the 3x3 minimum
    depth2 = torch.full((48, 64), 2.0)
    depth2[24, 39] = 1.0
    near2, valid2 = depth_stack([depth2] * 4, "cpu")
    e2, s2 = free_space_votes(torch.tensor([[0.15, 0.0, 1.0]]), [V] * 4, [K] * 4, [(64, 48)] * 4, near2, valid2)
    assert not floaters(e2, s2).any()
