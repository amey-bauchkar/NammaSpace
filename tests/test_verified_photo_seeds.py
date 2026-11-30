import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "splat"))
from verified_photo_seeds import calibrate, multiview_samples


def test_estimate_must_agree_on_tracks_outside_the_scale_fit():
    row = np.arange(48)
    uv = np.column_stack([row, np.zeros_like(row)])
    depth = np.full((1, len(row)), 2.0)
    target = np.full(len(row), 2.2)
    assert np.allclose(calibrate(depth, target, uv), (1.1, 1))
    target[1::2] = 4
    assert calibrate(depth, target, uv) is None


def test_range_samples_require_two_consistent_neighboring_photos():
    depth = np.full((16, 20), 2, np.float32)
    view = dict(depth=depth, image=np.full((16, 20, 3), 70, np.uint8),
                center=np.zeros(3), focal=np.array([14., 14.]), principal=np.array([9., 8.]),
                R=np.eye(3), t=np.zeros(3))
    left = dict(view, t=np.array([-.2, 0., 0.]))
    right = dict(view, t=np.array([.2, 0., 0.]))
    def collect(peers):
        return multiview_samples(view, peers, np.random.default_rng(0))[0]
    assert not len(collect([left]))
    assert not len(collect([left, dict(right, depth=depth+1)]))
    assert not len(collect([left, dict(right, image=255-view["image"])]))
    samples = collect([left, right])
    assert len(samples) > 20
    assert np.allclose(samples[:, 2], 2)
