"""A published photo detail layer must rebuild in the original coordinate frame."""
import gzip
import struct
from pathlib import Path

import numpy as np
import pytest

from namma.studio.splat_spz import read_spz
from namma.studio import photo_detail_splat as worker


@pytest.mark.parametrize('radiance', [False, True])
def test_detail_rebuild_preserves_parent_and_places_new_samples(tmp_path, monkeypatch, radiance):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/splat'))
    from refine_photo_detail import refine

    parent = tmp_path / 'parent.spz'
    # A single isotropic, opaque, neutral Gaussian at the origin, with zero SH1.
    header = struct.pack('<IIIBBBB', 0x5053474e, 2, 1, 1, 12, 1, 0)
    encoded = gzip.compress(header + bytes(9) + bytes([230, 128, 128, 128, 105, 105, 105]) + bytes([128] * 12), mtime=0)
    parent.write_bytes(encoded)
    xyz = np.array([[1, 0, 0], [1.01, 0, 0]], dtype=np.float32)
    samples = tmp_path / 'samples.npz'
    np.savez(samples, xyz=xyz, rgb=np.ones((2, 3), np.float32) * .9, texture=np.array([[.3] * 3, [.8] * 3]),
             scales=np.full((2, 3), .01), quat=np.tile([1, 0, 0, 0], (2, 1)), supported=np.ones(2, bool),
             saliency=np.full(2, 20), support=np.full(2, 5), observed_surface=np.ones(2, bool))
    transform = np.eye(4)
    transform[0, 3] = 1
    for name in ('one', 'two'):
        stats = refine(parent, samples, transform, tmp_path / f'{name}.ply', strength=.9, radiance=radiance, edge_support=radiance)
        assert stats['splats_out'] == 3
    assert (tmp_path / 'one.spz').read_bytes() == (tmp_path / 'two.spz').read_bytes()
    assert parent.read_bytes() == encoded
    splats = read_spz(tmp_path / 'one.spz')
    assert splats['x'] == pytest.approx([0, 0, .01], abs=1/4096)
    assert splats['sh_degree'] == 1 and splats['opacity'][0] < read_spz(parent)['opacity'][0]


def test_replay_refuses_missing_evidence_before_writing(tmp_path):
    with pytest.raises(worker.SplatError, match='missing'):
        worker.run_detail(tmp_path, 'run', 'd' * 64, timeout_s=60, progress=lambda *_: None)
    assert not (tmp_path / 'runs/run/65_splat').exists()
