import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

from namma.studio.room_completion import SplatError, verified_recipe


def test_gaussian_append_preserves_parent_geometry_and_pads_directional_colour(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/splat'))
    from complete_room import encode_surface, read_model, write_combined

    parent = tmp_path / 'parent.spz'
    header = struct.pack('<IIIBBBB', 0x5053474E, 2, 1, 1, 12, 1, 0)
    body = bytes(9) + bytes([228]) + bytes([131, 128, 125]) + bytes([107] * 3) + bytes([128] * 3) + bytes(range(119, 128))
    parent.write_bytes(gzip.compress(header + body, mtime=0))
    head, _, original, _ = read_model(parent)
    xyz = np.array([[1., 2., -.5], [1., 2.1, -.5]])
    normals = np.array([[0., 0., -1.], [0., 1., 0.]])
    layer = encode_surface(xyz, normals, np.full((2, 3), .47), .8, .03, .004, 12)
    output = tmp_path / 'result.spz'
    assert write_combined(output, head, original, [layer]) == 3
    h, _, fields, positions = read_model(output)
    assert h[12:] == head[12:]
    for key, field in fields.items():
        np.testing.assert_array_equal(field[:1], original[key])
    np.testing.assert_allclose(positions[1:], xyz, atol=1/4096)
    assert np.all(fields['sh'][1:] == 128)
    assert np.all(fields['scale'][1:, 2] < fields['scale'][1:, 0])


def test_door_and_window_keep_their_opening_in_transformed_frame(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/splat'))
    from complete_room import opening_mask

    window = np.eye(4)
    window[0, 3] = 4
    fixture = lambda transform: {'dimensions': [1, 2, 0], 'transform': transform.T.ravel().tolist()}
    plan = {'doors': [fixture(np.eye(4))], 'windows': [fixture(window)]}
    transform = np.eye(4)
    transform[2, 3] = 3
    points = np.array([[0, 0, 3], [4, 0, 3], [.8, 0, 3], [0, 0, 2], [0, .9, 3]], float)
    normals = np.tile([0., 0., 1.], (5, 1))
    normals[-1] = [0, 1, 0]
    assert opening_mask(points, normals, plan, transform).tolist() == [True, True, False, False, False]


def test_replay_requires_an_intact_run_recipe(tmp_path):
    with pytest.raises(SplatError, match='identifier'):
        verified_recipe(tmp_path, '../project.json')
    with pytest.raises(SplatError, match='missing'):
        verified_recipe(tmp_path, '0' * 64)
