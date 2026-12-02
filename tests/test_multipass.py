"""namma.capture.multipass: pass alignment, held-out placement and graph connectivity on synthetic data."""
import sqlite3

import numpy as np
import pytest

pytest.importorskip("scipy")
from namma.capture import multipass as mp  # noqa: E402


def _room(rng):
    """Floor, ceiling and walls of a 7 x 5 m room with an off-centre partition (so no symmetric answer fits)."""
    def plane(n, lo, hi):
        return rng.uniform(lo, hi, (n, 3))
    return np.concatenate([
        plane(6000, (0, 0, 0), (7, 0, 5)), plane(3000, (0, 2.8, 0), (7, 2.8, 5)),
        plane(2500, (0, 0, 0), (7, 2.8, 0)), plane(2500, (0, 0, 5), (7, 2.8, 5)),
        plane(2000, (0, 0, 0), (0, 2.8, 5)), plane(2000, (7, 0, 0), (7, 2.8, 5)),
        plane(1500, (2, 0, 0), (2, 2.8, 3))])


def test_align_clouds_finds_yaw_and_translation():
    rng = np.random.default_rng(0)
    target = _room(rng)
    a = np.radians(137.0)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    shift = np.array([3.0, -0.4, 8.0])
    source = (_room(rng) - shift) @ R                      # source = R^T (target - shift)
    T, fit = mp.align_clouds(target, source, step_deg=2.0)
    assert fit > 0.9
    assert np.allclose(T[:3, :3], R, atol=0.02) and np.allclose(T[:3, 3], shift, atol=0.08)


def test_place_applies_the_neighbours_correction():
    class Fake:
        views = {f"s1/{i * 1000000}.jpg": {"pass": 1, "id": str(i * 1000000), "T": np.eye(4)} for i in range(1, 6)}
    for i, v in enumerate(Fake.views.values()):
        v["T"] = np.eye(4)
        v["T"][0, 3] = i
    names = list(Fake.views)
    solved = {}
    for n in (names[0], names[1], names[3], names[4]):
        T = Fake.views[n]["T"].copy()
        T[2, 3] += 0.2 if n in (names[0], names[1]) else 0.4          # drift correction grows along the walk
        solved[n] = T
    out = mp.place(Fake, solved, [names[2]])
    assert np.allclose(out[names[2]][:3, 3], [2, 0, 0.3])               # halfway between the neighbours


def test_graph_components_counts_only_verified_pairs(tmp_path):
    db = tmp_path / "database.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE images (image_id INTEGER, name TEXT)")
    con.execute("CREATE TABLE two_view_geometries (pair_id INTEGER, rows INTEGER)")
    con.executemany("INSERT INTO images VALUES (?, ?)", [(i, f"{i}.jpg") for i in range(1, 6)])
    pair = lambda a, b: a * 2147483647 + b
    con.executemany("INSERT INTO two_view_geometries VALUES (?, ?)",
                    [(pair(1, 2), 100), (pair(2, 3), 40), (pair(3, 4), 3)])
    con.commit()
    con.close()
    assert mp.graph_components(db) == [3, 1, 1]


def test_colmap_finds_a_newer_cuda_runtime_before_torchs(tmp_path, monkeypatch):
    """COLMAP 4.2's ONNX Runtime needs a CUDA >= 12.5 cudart (torch 2.4 ships 12.4: Windows error 127). A runtime
    unpacked in tools/cuda-runtime-<version>/bin must come before torch/lib on PATH, newest version first."""
    import os

    from namma.capture import multipass as mp
    torch_lib = tmp_path / "tools" / "splat-env" / "Lib" / "site-packages" / "torch" / "lib"
    old, new = tmp_path / "tools" / "cuda-runtime-12.8" / "bin", tmp_path / "tools" / "cuda-runtime-12.9" / "bin"
    for d in (torch_lib, old, new):
        d.mkdir(parents=True)
    monkeypatch.delenv("NAMMA_CUDA_DLL_DIRS", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setenv("PATH", "SYSTEM")
    mp._colmap_env(root=tmp_path)
    assert os.environ["PATH"].split(os.pathsep) == [str(new), str(old), str(torch_lib), "SYSTEM"]
