import numpy as np
import pytest


def test_spz_keeps_view_dependent_colour_to_one_byte(tmp_path):
    plyfile = pytest.importorskip("plyfile")
    from namma.studio.splat_spz import ply_to_spz, read_spz
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(45)] + \
        ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    rng = np.random.default_rng(0)
    arr = np.zeros(200, dtype=[(n, "f4") for n in names])
    for n in names:
        arr[n] = rng.uniform(-0.9, 0.9, 200)
    arr["rot_0"] = 1
    plyfile.PlyData([plyfile.PlyElement.describe(arr, "vertex")]).write(str(tmp_path / "a.ply"))
    ply_to_spz(tmp_path / "a.ply", tmp_path / "a.spz")
    back = read_spz(tmp_path / "a.spz")
    err = max(np.abs(back[f"f_rest_{i}"] - arr[f"f_rest_{i}"]).max() for i in range(45))
    assert err <= 0.5 / 128 + 1e-6                     # one byte step; 4-bit rounding would be 8 / 128
