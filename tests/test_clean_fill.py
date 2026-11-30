import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("plyfile")
pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "splat"))
from clean_fill import disc_rotations, look  # noqa: E402


def test_fill_discs_lie_flat_on_the_surface():
    N = np.array([[0, 1.0, 0], [1.0, 0, 0], [0, 0, -1.0], [0.6, 0.8, 0]])
    w, x, y, z = disc_rotations(N).T
    third = np.column_stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])  # R[:, 2]
    assert np.allclose(third, N, atol=1e-6)


def test_walking_view_looks_where_asked():
    V = look(np.array([1.0, 1.6, 2.0]), yaw=0.0, pitch=0.0)
    p = V @ np.array([1.0, 1.6, 5.0, 1.0])                   # 3 m ahead along +z
    assert np.allclose(p[:3], [0, 0, 3.0])
