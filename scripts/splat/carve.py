"""Free-space carving from measured LiDAR depth (no gsplat import, so it can be tested anywhere).

A splat is a floater when, in several training photos, the phone's LiDAR measured a surface clearly BEHIND it along the
same ray: that space was seen to be empty. Splats on or behind the measured surface are never carved. The measured depth
is min-filtered (3x3) so a thin object or an edge that the LiDAR caught in any neighbouring pixel protects the splat.
"""
import torch
import torch.nn.functional as Fn


def depth_stack(views, device):
    """[(name, depth HxW metres, 0 = none)] -> (D (n,H,W) min-filtered, valid mask)."""
    D = torch.stack([torch.as_tensor(d, dtype=torch.float32) for d in views]).to(device)
    big = torch.where(D > 0, D, torch.full_like(D, 1e4))
    near = -Fn.max_pool2d(-big[:, None], 3, stride=1, padding=1)[:, 0]          # nearest measured surface around
    return near, D > 0


def free_space_votes(means, viewmats, Ks, sizes, near, valid, *, margin_m=0.05, margin_rel=0.03, chunk=1 << 21):
    """-> (empty, seen) vote counts per splat. empty: the LiDAR saw a surface at least margin behind the splat (and no
    nearer surface in the 3x3 window); seen: the splat projects onto a measured pixel and is not behind its surface."""
    n = len(means)
    empty = torch.zeros(n, dtype=torch.int32, device=means.device)
    seen = torch.zeros_like(empty)
    h, w = near.shape[1:]
    for i in range(len(viewmats)):
        V, K, (W, H) = viewmats[i], Ks[i], sizes[i]
        for s in range(0, n, chunk):
            p = means[s:s + chunk] @ V[:3, :3].T + V[:3, 3]
            z = p[:, 2]
            ok = z > 0.1
            u = (K[0, 0] * p[:, 0] / z.clamp_min(1e-6) + K[0, 2]) * (w / W)
            v = (K[1, 1] * p[:, 1] / z.clamp_min(1e-6) + K[1, 2]) * (h / H)
            ui, vi = u.long(), v.long()
            ok &= (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            ui, vi = ui.clamp(0, w - 1), vi.clamp(0, h - 1)
            ok &= valid[i, vi, ui]
            d = near[i, vi, ui]
            tol = margin_m + margin_rel * d
            seen[s:s + chunk] += (ok & (z <= d + tol)).int()
            empty[s:s + chunk] += (ok & (z < d - tol)).int()
    return empty, seen


def floaters(empty, seen, *, min_votes=3, min_share=0.7):
    """Boolean mask of splats that measured free space contradicts."""
    return (empty >= min_votes) & (empty.float() >= min_share * seen.float().clamp_min(1))
