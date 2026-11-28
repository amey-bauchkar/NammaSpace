"""namma.capture.loop_closure on a synthetic drifting walk with look-alike false matches (no capture needed)."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from namma.capture import loop_closure as lc  # noqa: E402


def _yaw(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _pose(a, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _yaw(a), p
    return T


def _relative(Ti, Tj):
    Z = np.linalg.inv(Ti) @ Tj
    return Z[:3, :3], Z[:3, 3]


def test_rigid_ransac_recovers_motion_despite_outliers():
    rng = np.random.default_rng(1)
    src = rng.uniform(-1, 1, (80, 3))
    R, t = _yaw(0.4), np.array([0.3, -0.1, 0.5])
    dst = src @ R.T + t + rng.normal(0, 0.005, src.shape)
    dst[:30] = rng.uniform(-3, 3, (30, 3))
    got = lc.rigid_ransac(src, dst)
    assert got is not None
    assert np.allclose(got[0], R, atol=0.02) and np.allclose(got[1], t, atol=0.02)
    assert got[2][30:].mean() > 0.9 and got[2][:30].mean() < 0.1
    assert lc.rigid_ransac(src, rng.uniform(-3, 3, src.shape)) is None


def test_pose_graph_closes_a_drifted_loop_and_ignores_false_closures():
    n = 120
    angles = np.linspace(0, 4 * np.pi, n)                       # two laps of a 3 m circle
    truth = [_pose(a, [3 * np.cos(a), 0, 3 * np.sin(a)]) for a in angles]
    drifted = [T.copy() for T in truth]
    for k, T in enumerate(drifted):
        T[:3, 3] += np.array([0.5, 0, -0.3]) * k / n             # slow drift, 58 cm by the end
    rng = np.random.default_rng(0)
    i, j, R, t, sr, st, robust = [], [], [], [], [], [], []

    def add(a, b, Z, rob, s_t):
        i.append(a)
        j.append(b)
        R.append(Z[0])
        t.append(Z[1] + rng.normal(0, 0.003, 3))
        sr.append(np.radians(0.5))
        st.append(s_t)
        robust.append(rob)

    for k in range(n - 1):                                       # odometry from the drifted track
        add(k, k + 1, _relative(drifted[k], drifted[k + 1]), False, 0.02)
    half = 59.5
    for k in range(0, 55, 2):                                    # true revisits one lap later
        m = int(round(k + half))
        add(k, m, _relative(truth[k], truth[m]), True, 0.02)
    for k in range(0, 40, 5):                                    # look-alikes: claim two far places are the same
        add(k, k + 25, (np.eye(3), np.zeros(3)), True, 0.02)
    edges = dict(i=i, j=j, R=R, t=t, sigma_r=sr, sigma_t=st, robust=robust)
    out, residual = lc.optimise(np.array(drifted), edges)
    error = lambda P: np.array([np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(P, truth)])
    offset = (out[:, :3, 3] - np.array([T[:3, 3] for T in truth])).mean(0)   # gauge: priors pick the global shift
    fixed = out.copy()
    fixed[:, :3, 3] -= offset
    assert np.percentile(error(fixed), 90) < 0.4 * np.percentile(error(drifted), 90)
    # the second lap agrees with the first
    gap = lambda P: np.median([np.linalg.norm(_relative(P[k], P[int(round(k + half))])[1]
                                              - _relative(truth[k], truth[int(round(k + half))])[1])
                               for k in range(1, 55, 2)])
    assert gap(out) < 0.05 < gap(drifted)
    false = np.arange(len(i))[-8:]
    assert np.median(residual[false]) > 20 * np.median(residual[:-8])   # outliers were down-weighted, not fitted
