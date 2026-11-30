import gzip
from pathlib import Path
import struct

import numpy as np
import pytest

from namma.core.jsonio import sha256_file


@pytest.fixture
def cleanup(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/splat'))
    import clean_floaters
    return clean_floaters


def test_evidence_protects_nearby_returns_surfaces_and_photo_edges(cleanup):
    votes = dict(free=np.array([5, 5, 5, 0, 0, 0]), surface=np.array([0, 4, 0, 0, 0, 0]),
                 edge=np.zeros(6), directions=np.full(6, 2), blocks=np.full(6, 2),
                 distance=np.array([.4, .4, .04, .4, .4, .4]), mesh_free=np.full(6, 8),
                 mesh_edges=np.array([0, 0, 0, 0, 8, 0]), mesh_directions=np.array([2, 2, 2, 2, 2, 1]))
    assert cleanup.classify_air(votes, include_distant=False).tolist() == [True, False, False, False, False, False]
    assert cleanup.classify_air(votes, include_distant=True).tolist() == [True, False, False, True, False, False]


@pytest.mark.parametrize('degree, stride', [(0, 19), (1, 28)])
def test_spz_edit_replays_only_the_selected_rows_and_axes(tmp_path, cleanup, degree, stride):
    header = struct.pack('<IIIBBBB', 0x5053474E, 2, 3, degree, 12, 1, 0)
    source = tmp_path/'source.spz'
    source.write_bytes(gzip.compress(header + bytes(range(3 * stride)), mtime=0))
    path = tmp_path/'edits.npz'
    changes = dict(parent=sha256_file(source), remove=np.array([1]), rows=np.array([2]),
                   axes=np.array([1]), values=np.array([20]))
    np.savez(path, **changes)
    result = tmp_path/'result.spz'
    with pytest.raises(ValueError, match='separate output'):
        cleanup.replay(source, path, source)
    stats = cleanup.replay(source, path, result)
    _, _, before, _ = cleanup.read_model(source)
    _, _, after, _ = cleanup.read_model(result)
    assert (stats['gaussians'], stats['removed'], stats['shortened_gaussians']) == (2, 1, 1)
    for key, field in before.items():
        expected = field[[0, 2]].copy()
        if key == 'scale':
            expected[1, 1] = 20
        np.testing.assert_array_equal(after[key], expected)
    unchanged = result.read_bytes()
    for invalid in (dict(parent='0'*64), dict(rows=np.array([1])), dict(values=np.array([254]))):
        np.savez(path, **(changes | invalid))
        with pytest.raises(ValueError):
            cleanup.replay(source, path, result)
        assert result.read_bytes() == unchanged
