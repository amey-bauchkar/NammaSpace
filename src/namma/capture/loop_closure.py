"""Metric loop closure for LiDAR captures: relative poses from matched features + depth, then pose-graph optimisation.

ARKit drifts by decimetres over a large space and between sessions, while its rotations (about a degree) and gravity
(IMU) stay good. Photo-only global SfM can fold a room with repeated furniture onto itself. Here every verified feature
match with measured depth on both sides gives a METRIC relative pose (rigid RANSAC on 3D-3D pairs); pairs that disagree
with the prior by more than drift can explain (look-alike desks) are rejected; the rest correct the trajectory:

    R, t, inliers = rigid_ransac(points_j, points_i)                      # X_i = R X_j + t
    poses = optimise(prior_poses, edges, up=(0, 1, 0))                    # camera->world, 4x4

Poses are camera->world; any camera axis convention works as long as points, poses and edges share it.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def _kabsch(A, B):
    """Rigid (R, t) minimising |R A + t - B|, batched over the first axis."""
    ma, mb = A.mean(-2, keepdims=True), B.mean(-2, keepdims=True)
    H = np.swapaxes(A - ma, -1, -2) @ (B - mb)
    U, _, Vt = np.linalg.svd(H)
    V = np.swapaxes(Vt, -1, -2)
    d = np.sign(np.linalg.det(V @ np.swapaxes(U, -1, -2)))
    V[..., :, 2] *= d[..., None]
    R = V @ np.swapaxes(U, -1, -2)
    t = mb[..., 0, :] - np.einsum("...ij,...j->...i", R, ma[..., 0, :])
    return R, t


def rigid_ransac(src, dst, *, threshold=0.04, iterations=200, min_inliers=12, seed=0):
    """3D-3D correspondences -> (R, t, inlier mask) with dst ~ R src + t, or None when too few agree."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    n = len(src)
    if n < max(3, min_inliers):
        return None
    pick = np.random.default_rng(seed).integers(0, n, (iterations, 3))
    R, t = _kabsch(src[pick], dst[pick])
    res = np.linalg.norm(np.einsum("hij,nj->hni", R, src) + t[:, None] - dst[None], axis=2)
    best = int((res < threshold).sum(1).argmax())
    inliers = res[best] < threshold
    for _ in range(3):                                          # refit on the inliers
        if inliers.sum() < max(3, min_inliers):
            return None
        R1, t1 = _kabsch(src[inliers], dst[inliers])
        inliers = np.linalg.norm(src @ R1.T + t1 - dst, axis=1) < threshold
    if inliers.sum() < min_inliers:
        return None
    return R1, t1, inliers


def _skew(v):
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2], out[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    out[..., 1, 0], out[..., 2, 0], out[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return out


def rotation_log(R):
    """Batched rotation matrices -> axis-angle vectors (angles below pi)."""
    cos = np.clip((np.trace(R, axis1=-1, axis2=-2) - 1) / 2, -1, 1)
    theta = np.arccos(cos)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(theta)
    scale = np.where(np.abs(s) > 1e-6, theta / np.where(np.abs(s) > 1e-6, 2 * s, 1), 0.5)
    return v * scale[..., None]


def rotation_exp(w):
    theta = np.linalg.norm(w, axis=-1)[..., None, None]
    K = _skew(w / np.maximum(theta[..., 0], 1e-12))
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def optimise(prior, edges, *, up=(0.0, 1.0, 0.0), gravity_sigma=np.radians(0.5), prior_sigma_m=1.0,
             prior_sigma_rad=np.radians(5.0), iterations=30, robust_scale=2.0, verbose=False):
    """Pose graph. prior: (N,4,4) camera->world. edges: dict of arrays i, j (M,), R (M,3,3), t (M,3) measuring
    X_i = R X_j + t, sigma_r (M,) radians, sigma_t (M,) metres, robust (M,) bool (False = trusted odometry).
    Soft priors keep gravity (strongly), position and heading (weakly) at the prior, which fixes the gauge.
    -> (N,4,4) optimised poses and a per-edge normalised residual."""
    prior = np.asarray(prior, float)
    N = len(prior)
    i, j = np.asarray(edges["i"]), np.asarray(edges["j"])
    Rm, tm = np.asarray(edges["R"], float), np.asarray(edges["t"], float)
    sr, st = np.asarray(edges["sigma_r"], float), np.asarray(edges["sigma_t"], float)
    robust = np.asarray(edges.get("robust", np.ones(len(i), bool)), bool)
    R, t = prior[:, :3, :3].copy(), prior[:, :3, 3].copy()
    up = np.asarray(up, float)
    g_prior = np.einsum("nji,j->ni", prior[:, :3, :3], up)          # world up in each camera's frame (IMU gravity)
    M = len(i)
    eye = np.eye(3)
    history = []
    for it in range(iterations):
        Ri, Rj = R[i], R[j]
        Rij = np.swapaxes(Ri, 1, 2) @ Rj
        r_rot = rotation_log(np.swapaxes(Rm, 1, 2) @ Rij) / sr[:, None]
        local = np.einsum("mji,mj->mi", Ri, t[j] - t[i])
        r_pos = (local - tm) / st[:, None]
        r_edge = np.concatenate([r_rot, r_pos], 1)                   # (M, 6)
        norm = np.linalg.norm(r_edge, axis=1)
        c = robust_scale * np.sqrt(6)
        # graduated Cauchy: wide basin first, then tighten so outliers lose their pull
        widen = max(1.0, 8.0 * 0.7 ** it)
        w = np.where(robust, 1.0 / (1.0 + (norm / (c * widen)) ** 2), 1.0)
        sw = np.sqrt(w)[:, None]
        # Jacobians (right perturbation R <- R Exp(w), t <- t + v); unknown order per pose: w, v
        Ji, Jj = np.zeros((M, 6, 6)), np.zeros((M, 6, 6))
        Ji[:, :3, :3] = -np.swapaxes(Rj, 1, 2) @ Ri / sr[:, None, None]
        Jj[:, :3, :3] = eye / sr[:, None, None]
        Ji[:, 3:, :3] = _skew(local) / st[:, None, None]
        Ji[:, 3:, 3:] = -np.swapaxes(Ri, 1, 2) / st[:, None, None]
        Jj[:, 3:, 3:] = np.swapaxes(Ri, 1, 2) / st[:, None, None]
        Ji *= sw[:, :, None]
        Jj *= sw[:, :, None]
        r_edge = r_edge * sw
        rows = np.arange(M * 6).reshape(M, 6)
        data, row, col = [], [], []
        for J, idx in ((Ji, i), (Jj, j)):
            data.append(J.ravel())
            row.append(np.repeat(rows, 6, axis=1).ravel())
            col.append((idx[:, None, None] * 6 + np.arange(6)[None, None, :]).repeat(6, axis=1).ravel())
        offset = M * 6
        # gravity: R^T up must stay what the IMU said
        g = np.einsum("nji,j->ni", R, up)
        r_grav = (g - g_prior) / gravity_sigma
        Jg = _skew(g) / gravity_sigma                                # d(Exp(-w) g)/dw = [g]x
        # position and heading priors
        r_p = (t - prior[:, :3, 3]) / prior_sigma_m
        r_h = rotation_log(np.swapaxes(prior[:, :3, :3], 1, 2) @ R) / prior_sigma_rad
        for block, J, shift in ((r_grav, Jg, 0), (r_p, np.broadcast_to(eye / prior_sigma_m, (N, 3, 3)), 3),
                                (r_h, np.broadcast_to(eye / prior_sigma_rad, (N, 3, 3)), 0)):
            rr = offset + np.arange(N * 3).reshape(N, 3)
            data.append(np.asarray(J).ravel())
            row.append(np.repeat(rr, 3, axis=1).ravel())
            col.append((np.arange(N)[:, None, None] * 6 + shift + np.arange(3)[None, None, :]).repeat(3, axis=1).ravel())
            offset += N * 3
        res = np.concatenate([r_edge.ravel(), r_grav.ravel(), r_p.ravel(), r_h.ravel()])
        J = coo_matrix((np.concatenate(data), (np.concatenate(row), np.concatenate(col))),
                       shape=(offset, N * 6)).tocsr()
        H = (J.T @ J).tocsc()
        H.setdiag(H.diagonal() + 1e-6)
        step = spsolve(H, -(J.T @ res)).reshape(N, 6)
        R = R @ rotation_exp(step[:, :3])
        t = t + step[:, 3:]
        biggest = float(np.abs(step).max())
        history.append(biggest)
        if verbose:
            print(f"pose graph iteration {it + 1}: max step {biggest:.4f}, median edge residual {np.median(norm):.2f}",
                  flush=True)
        if biggest < 1e-4 and widen == 1.0:
            break
    U, _, Vt = np.linalg.svd(R)                                      # keep rotations orthonormal
    out = np.tile(np.eye(4), (N, 1, 1))
    out[:, :3, :3], out[:, :3, 3] = U @ Vt, t
    Rij = np.swapaxes(out[i, :3, :3], 1, 2) @ out[j, :3, :3]
    final = np.concatenate([rotation_log(np.swapaxes(Rm, 1, 2) @ Rij) / sr[:, None],
                            (np.einsum("mji,mj->mi", out[i, :3, :3], out[j, :3, 3] - out[i, :3, 3]) - tm) / st[:, None]], 1)
    return out, np.linalg.norm(final, axis=1)
