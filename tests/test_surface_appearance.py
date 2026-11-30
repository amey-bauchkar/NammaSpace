import gzip
from pathlib import Path
import struct

import numpy as np
import pytest

from namma.core.jsonio import sha256_file, write_json
from namma.studio.room_completion import SplatError, verified_recipe


@pytest.mark.parametrize('degree, stride', [(0, 19), (1, 28)])
def test_surface_patch_moves_only_selected_rows_and_replays_exactly(tmp_path, monkeypatch, degree, stride):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/splat'))
    from surface_appearance import read_model, rebuild

    header = struct.pack('<IIIBBBB', 0x5053474E, 2, 3, degree, 12, 1, 0)
    parent, patch, out = [tmp_path / name for name in ('parent.spz', 'surface.npz', 'out.spz')]
    parent.write_bytes(gzip.compress(header + bytes(range(3 * stride)), mtime=0))
    _, _, before, _ = read_model(parent)
    data = dict(parent=sha256_file(parent), parent_alpha=before['alpha'][:, 0].copy(),
                atlas_count=1, depth_count=0, moved_rows=np.array([2]))
    data['parent_alpha'][1] = 0
    for key, values in before.items():
        if key != 'alpha':
            data['moved_' + key] = np.full_like(values[:1], 71)
        if key != 'sh':
            data[key] = np.full_like(values[:1], 90)
    np.savez(patch, **data)
    assert rebuild(parent, patch, out) == dict(gaussians=3, retained=2, atlas_samples=1, depth_samples=0)
    expected = out.read_bytes()
    assert rebuild(parent, patch, out)['gaussians'] == 3 and out.read_bytes() == expected
    h, _, after, _ = read_model(out)
    assert h == header
    for key, fields in after.items():
        np.testing.assert_array_equal(fields[0], before[key][0])
        np.testing.assert_array_equal(fields[1], before[key][2] if key == 'alpha' else data['moved_' + key][0])
        assert np.all(fields[2] == (128 if key == 'sh' else 90))
    for bad in (dict(parent='0' * 64), dict(moved_rows=np.array([1])), dict(moved_rows=np.array([3])),
                dict(parent_alpha=np.full(3, 255, np.uint8)), dict(depth_count=-1)):
        np.savez(patch, **(data | bad))
        with pytest.raises(ValueError):
            rebuild(parent, patch, out)
        assert out.read_bytes() == expected
    replacement = {key: value for key, value in data.items() if not key.startswith('moved_')}
    replacement['parent_alpha'] = np.zeros(3, np.uint8)
    np.savez(patch, **replacement)
    assert rebuild(parent, patch, out)['retained'] == 0
    assert len(read_model(out)[-1]) == 1


def test_version_three_verifies_both_evidence_files(tmp_path):
    staging = tmp_path / 'appearance_versions/evidence/room-completion/new'
    staging.mkdir(parents=True)
    files = {}
    for name in ('parent.spz', 'surface.npz'):
        (staging / name).write_bytes(name.encode())
        files[name] = sha256_file(staging / name)
    transform = np.eye(4).tolist()
    recipe = dict(version=3, run_id=tmp_path.name, camera_to_splat=transform, placement=transform, files=files)
    write_json(staging / 'recipe.json', recipe)
    digest = sha256_file(staging / 'recipe.json')
    bundle = staging.rename(staging.with_name(digest))
    assert verified_recipe(tmp_path, digest) == (bundle / 'recipe.json', recipe)
    (bundle / 'surface.npz').write_bytes(b'changed')
    with pytest.raises(SplatError, match='surface.npz'):
        verified_recipe(tmp_path, digest)
