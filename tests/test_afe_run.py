import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "splat"))
afe = pytest.importorskip("afe_run")


def test_regions_group_neighbours_and_tile_large_clusters():
    cells = {(0, 0, 0), (1, 0, 0), (2, 0, 0)} | {(40, 0, 0), (41, 0, 0)} | {(i, 10, 0) for i in range(20)} | {(90, 0, 0)}
    weight = {c: 1 for c in cells}
    found = afe.regions(cells, weight, max_side=2.0)
    assert all(np.max(np.subtract(r["upper"], r["lower"])) <= 2.0 + 1e-6 for r in found)
    assert sum(r["cells"] for r in found) == len(cells) - 1                    # the lone cell is no region
    assert found[0]["score"] >= found[-1]["score"]


def test_outside_unchanged_detects_any_edit_outside_the_box(tmp_path):
    plyfile = pytest.importorskip("plyfile")
    names = ["x", "y", "z", "opacity"]

    def write(path, rows):
        arr = np.array([tuple(r) for r in rows], dtype=[(n, "f4") for n in names])
        plyfile.PlyData([plyfile.PlyElement.describe(arr, "vertex")]).write(str(path))
    base = [(0, 0, 0, 1), (5, 5, 5, 2), (0.5, 0.5, 0.5, 3)]
    write(tmp_path / "a.ply", base)
    box = [-1, -1, -1, 1, 1, 1]
    write(tmp_path / "good.ply", [base[1], (0.2, 0.2, 0.2, 9), (0.3, 0.3, 0.3, 9)])
    write(tmp_path / "bad.ply", [(5, 5, 5.01, 2), (0.2, 0.2, 0.2, 9)])
    assert afe.outside_unchanged(tmp_path / "a.ply", tmp_path / "good.ply", box)
    assert not afe.outside_unchanged(tmp_path / "a.ply", tmp_path / "bad.ply", box)
