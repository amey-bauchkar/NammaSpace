"""Train a 3D Gaussian splat of a room from COLMAP cameras + undistorted photos (photoreal view).

Runs in the SEPARATE Python 3.10 environment (requirements-splat.txt), not the Studio's:

    tools/splat-env/Scripts/python.exe scripts/splat/train_splat.py --model <sparse_txt dir> --images <dir> --out room.ply

Inputs: a COLMAP text model with PINHOLE cameras (the reconstruction's 30_undistorted model converted to text) and the
undistorted images. Output: a standard 3DGS .ply (positions, scales, rotations, opacity, spherical harmonics up to
degree 3) in the COLMAP frame, readable by the viewer's splat renderer (Spark) and other 3DGS tools.

gsplat 1.5.3 with the MCMC strategy: the number of splats is capped (--cap), which bounds GPU memory on a 6 GB laptop
GPU; photos are scaled to --max-side px. Progress lines "step N/M loss L psnr P splats K" go to stdout (Studio log).
"""
import argparse
import io
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image
from plyfile import PlyData, PlyElement

from gsplat import rasterization
from gsplat.strategy import MCMCStrategy

import splat_crops                          # scripts/splat/splat_crops.py (full-resolution crop training)

C0 = 0.28209479177387814                     # SH band-0 constant


class JpegPhoto:
    """A training photo kept as its JPEG file's bytes (--photos-as-jpeg) and decoded when a step uses it: ~150 KB of RAM
    instead of 2.4 MB per 1024 px photo, ~5 ms per decode. Stands in for the (H, W, 3) uint8 tensor: .shape and .to()."""

    def __init__(self, data, shape):
        self.data, self.shape = data, tuple(shape)

    def to(self, device, non_blocking=False):
        with Image.open(io.BytesIO(self.data)) as pic:
            return torch.from_numpy(np.array(pic.convert("RGB"))).to(device, non_blocking=non_blocking)


# --------------------------------------------------------------------------------------------- COLMAP text model
def read_model(d, seed_points=None):
    d = Path(d)
    cams = {}
    for ln in (d / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#"):
            continue
        p = ln.split()
        if p[1] not in ("PINHOLE", "SIMPLE_PINHOLE"):
            raise SystemExit(f"camera model {p[1]}: use the undistorted (PINHOLE) model")
        w, h = int(p[2]), int(p[3])
        v = [float(x) for x in p[4:]]
        fx, fy, cx, cy = (v[0], v[0], v[1], v[2]) if p[1] == "SIMPLE_PINHOLE" else v[:4]
        cams[int(p[0])] = (w, h, fx, fy, cx, cy)
    imgs = []
    # pose line + 2D-points line per image; the points line may be EMPTY (keep blank lines, or every other pose is lost)
    lines = [ln for ln in (d / "images.txt").read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    for ln in lines[0::2]:
        if not ln.strip():
            continue
        p = ln.split()
        qw, qx, qy, qz, tx, ty, tz = map(float, p[1:8])
        R = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
                      [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
                      [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]])
        imgs.append({"name": " ".join(p[9:]), "cam": int(p[8]), "R": R, "t": np.array([tx, ty, tz])})
    xyz, rgb = [], []
    for ln in Path(seed_points or d / "points3D.txt").read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#"):
            continue
        p = ln.split()
        xyz.append([float(p[1]), float(p[2]), float(p[3])])
        rgb.append([int(p[4]), int(p[5]), int(p[6])])
    return cams, imgs, np.array(xyz, np.float32), np.array(rgb, np.float32) / 255.0


# --------------------------------------------------------------------------------------------- loss
def ssim(a, b, win=11):
    """SSIM of two (1,3,H,W) images in [0,1] (Gaussian window, as in 3DGS).
    (A separable / batched version gave the same numbers on contiguous test images but made training diverge and run
    3x slower on the permuted (channels-last) renders - 2026-10-26; keep this form.)"""
    # grouped convolutions on a permuted view are ~3x slower; the copy changes no value or gradient (checked bit for bit)
    a, b = a.contiguous(), b.contiguous()
    g = torch.exp(-((torch.arange(win, device=a.device) - win // 2) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())[None, :] * (g / g.sum())[:, None]
    w = g.expand(3, 1, win, win)
    mu_a, mu_b = Fn.conv2d(a, w, padding=win // 2, groups=3), Fn.conv2d(b, w, padding=win // 2, groups=3)
    s_a = Fn.conv2d(a * a, w, padding=win // 2, groups=3) - mu_a ** 2
    s_b = Fn.conv2d(b * b, w, padding=win // 2, groups=3) - mu_b ** 2
    s_ab = Fn.conv2d(a * b, w, padding=win // 2, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_a + s_b + c2))).mean()


# --------------------------------------------------------------------------------------------- output
def save_ply(path, p, *, stable_ids=False):
    means = p["means"].detach().cpu().numpy()
    n = len(means)
    sh0 = p["sh0"].detach().cpu().numpy().reshape(n, -1)                       # (n, 3)
    shn = p["shN"].detach().cpu().numpy().transpose(0, 2, 1).reshape(n, -1)    # (n, 45) channel-major (3DGS order)
    fields = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + \
        [f"f_rest_{i}" for i in range(shn.shape[1])] + ["opacity"] + [f"scale_{i}" for i in range(3)] + \
        [f"rot_{i}" for i in range(4)]
    data = np.concatenate([means, np.zeros_like(means), sh0, shn, p["opacities"].detach().cpu().numpy()[:, None],
                           p["scales"].detach().cpu().numpy(), p["quats"].detach().cpu().numpy()], axis=1)
    if stable_ids and n > 2**24:
        raise ValueError("row_id exceeds the exact integer range of the float32 PLY reader")
    props = fields + (["row_id"] if stable_ids else [])
    arr = np.empty(n, dtype=[(f, "f4") for f in props])
    for i, f in enumerate(fields):
        arr[f] = data[:, i]
    if stable_ids:
        arr["row_id"] = np.arange(n, dtype=np.uint32)
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))


# --------------------------------------------------------------------------------------------- camera / colour fixes
def se3_exp(d):
    """(n,6) [rotation axis-angle, translation] -> (n,4,4). Small corrections of world->camera poses."""
    w, t = d[:, :3], d[:, 3:]
    th = w.norm(dim=1, keepdim=True).clamp_min(1e-12)
    k = w / th
    K = torch.zeros(len(d), 3, 3, device=d.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    R = torch.eye(3, device=d.device)[None] + s * K + (1 - c) * K @ K
    T = torch.eye(4, device=d.device).repeat(len(d), 1, 1)
    T[:, :3, :3], T[:, :3, 3] = R, t
    return T


def render(params, viewmat, K, W, H, sh_degree, mode="RGB", *, absgrad=False):
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    return rasterization(params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
                         colors, viewmat[None], K[None], W, H, sh_degree=sh_degree, packed=False,
                         rasterize_mode="antialiased", render_mode=mode, **({"absgrad": True} if absgrad else {}))


def log_l1(rd, md, valid):
    """DN-Splatter's LogL1 depth term: mean log(1 + |rendered - LiDAR|) in metres."""
    return torch.log1p((rd[valid] - md[valid]).abs()).mean()


def edge_aware_log_l1(rd, md, photo, valid):
    """DN-Splatter's EdgeAwareLogL1 (Turkulainen et al., WACV 2025), as in its code: log(1 + |rendered - LiDAR|) in
    metres, weighted by exp(-|photo gradient|) along x and along y (the two means added), so depth counts less at photo
    edges, where a 256x192 LiDAR map blurs thin things and depth steps. Its paper's weight is 0.2.
    rd, md: (h, w) rendered / measured depth on the LiDAR grid; photo: (1, H, W, 3) in [0, 1]; valid: (h, w)."""
    g = Fn.interpolate(photo.permute(0, 3, 1, 2), size=md.shape, mode="area")[0]       # the photo on the LiDAR grid
    err = torch.log1p((rd - md).abs())
    wx = torch.exp(-(g[:, :, :-1] - g[:, :, 1:]).abs().mean(0))
    wy = torch.exp(-(g[:, :-1, :] - g[:, 1:, :]).abs().mean(0))
    vx, vy = valid[:, :-1], valid[:-1, :]
    loss = err.sum() * 0
    if vx.any():
        loss = loss + (wx * err[:, :-1])[vx].mean()
    if vy.any():
        loss = loss + (wy * err[:-1, :])[vy].mean()
    return loss


def erank_penalty(log_scales):
    """Effective-rank regulariser (Hyung et al., NeurIPS 2024): 0 for discs and blobs (effective rank >= 2), steep for
    needles and thin ribbons (rank -> 1), which smear into streaks when seen from the side."""
    var = torch.exp(2 * log_scales)
    q = var / var.sum(1, keepdim=True)
    erank = torch.exp(-(q * torch.log(q.clamp_min(1e-12))).sum(1))
    return torch.relu(-torch.log(erank - 1 + 1e-5)).mean()


def vignette_gain(vig, K, W, H):
    """Radial chromatic vignetting shared by every photo of one camera: per channel 1 + a r^2 + b r^4 + c r^6, r in
    normalised camera coordinates (independent of the photo's size or crop). vig: (3, 3) [channel, power]."""
    u = (torch.arange(W, device=vig.device) + 0.5 - K[0, 2]) / K[0, 0]
    v = (torch.arange(H, device=vig.device) + 0.5 - K[1, 2]) / K[1, 1]
    r2 = (v[:, None] ** 2 + u[None, :] ** 2)[..., None]
    return 1 + vig[:, 0] * r2 + vig[:, 1] * r2 ** 2 + vig[:, 2] * r2 ** 3


def psnr_of(a, b):
    return -10 * math.log10(max(1e-10, float(((a - b) ** 2).mean())))


def colour_fit(out, gt):
    """Per-channel least-squares gain + offset of a render to the photo (a phone's exposure differences)."""
    o, g = out.reshape(-1, 3), gt.reshape(-1, 3)
    A = torch.stack([o, torch.ones_like(o)], -1).permute(1, 0, 2)                    # (3,N,2)
    sol = torch.linalg.lstsq(A, g.T[..., None]).solution[..., 0]                     # (3,2)
    return (out * sol[:, 0] + sol[:, 1]).clamp(0, 1)


def evaluate(params, views, dev, sh_degree, pose_steps):
    """Held-out photos: raw; after a per-photo colour fit; after a short pose fit (splat frozen) + colour fit."""
    res = []
    for v in views:
        gt = v["img"].to(dev).float()[None] / 255.0
        H, W = gt.shape[1:3]
        K, V = v["K"].to(dev), v["viewmat"].to(dev)
        with torch.no_grad():
            out = render(params, V, K, W, H, sh_degree)[0]
            r = {"name": v["name"], "raw": psnr_of(out, gt), "colour": psnr_of(colour_fit(out, gt), gt)}
        if pose_steps:
            d = torch.zeros(1, 6, device=dev, requires_grad=True)
            opt = torch.optim.Adam([d], lr=1e-3)
            for _ in range(pose_steps):
                o = render(params, se3_exp(d)[0] @ V, K, W, H, sh_degree)[0]
                loss = (o - gt).abs().mean()
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                o = colour_fit(render(params, se3_exp(d)[0] @ V, K, W, H, sh_degree)[0], gt)
                r["pose_colour"] = psnr_of(o, gt)
                r["ssim"] = float(ssim(o.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)))
        res.append(r)
    agg = {k: round(float(np.mean([r[k] for r in res])), 3) for k in res[0] if k != "name"}
    return agg, res


# --------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="COLMAP text model (PINHOLE cameras)")
    ap.add_argument("--seed-points", help="private alternate seed table in COLMAP points3D format")
    ap.add_argument("--training-checkpoint", help="private atomic fixed-camera MCMC checkpoint")
    ap.add_argument("--checkpoint-key", help="input, code and profile fingerprint for resume")
    ap.add_argument("--decode-crops-on-demand", action="store_true", help="decode full-resolution crops from source JPEGs without a disk cache")
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera-table", help="private per-view training calibration output")
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--cap", type=int, default=500_000, help="maximum number of splats (GPU memory)")
    ap.add_argument("--max-splat-scale", type=float, default=0.20,
                    help="clamp each Gaussian axis to this many metres (0 = no limit)")
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--max-aniso", type=float, default=0.0,
                    help="cap each splat's longest axis at this many times its middle axis (needles read as streaks "
                         "from other angles); 0 = no cap")
    ap.add_argument("--carve-every", type=int, default=0,
                    help="every N steps remove splats that the LiDAR depth (--depth-dir) saw as empty space from "
                         "several photos (scripts/splat/carve.py); 0 = off")
    ap.add_argument("--carve-until", type=float, default=0.9, help="fraction of steps during which to carve")
    ap.add_argument("--normal-reg", type=float, default=0.0,
                    help="turn each splat's thinnest axis toward the LiDAR surface normal of the start points (splats "
                         "within 3 cm of the measured surface); use with --flat-reg")
    ap.add_argument("--flat-reg", type=float, default=0.0,
                    help="penalty on each splat's thinnest axis (metres): flat discs on the surfaces instead of blobs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--absgrad", action="store_true")
    ap.add_argument("--grow-grad2d", type=float, default=None)
    ap.add_argument("--prune-opa", type=float, default=None,
                    help="default/budgeted growth: prune splats fainter than this while growing (gsplat: 0.005). With "
                         "the opacity penalty, half the splats fade below 0.02 and add nothing (Home 2026-12-02: "
                         "1.46 M -> 0.70 M at 0.02, same scores); pruned there, budgeted growth reuses the room")
    ap.add_argument("--late-prune-opa", type=float, default=0.0,
                    help="after growth stops, remove splats fainter than this every 1000 steps (time and memory)")
    ap.add_argument("--revised-opacity", action="store_true",
                    help="default/budgeted growth: a splat split in two gives each child opacity 1 - sqrt(1 - o), so "
                         "the pair covers what the parent did (Revising Densification, gsplat's revised_opacity)")
    ap.add_argument("--depth-edge-mask", action="store_true")
    ap.add_argument("--bilateral-appearance", action="store_true")
    ap.add_argument("--blur-motion", help="JSON per image SE3 displacement over exposure, in camera coordinates")
    ap.add_argument("--blur-samples", type=int, default=3)
    ap.add_argument("--seed-radius-multiplier", type=float, default=10,
                    help="maximum seed distance as a multiple of camera spread; 0 uses the prepared seed inventory")
    ap.add_argument("--pose-opt", action="store_true", help="correct each camera's pose while training")
    ap.add_argument("--appearance", action="store_true", help="per-photo colour gain + offset (auto exposure)")
    ap.add_argument("--exposure-model", action="store_true",
                    help="with --appearance: instead of 6 free numbers per photo, a camera model in the style of PPISP "
                         "(NVIDIA, CVPR 2026): per-photo exposure and white balance (3 numbers) and one radial chromatic "
                         "vignetting shared by all photos. Free per-photo corrections overfit and cannot be set for views "
                         "nobody photographed")
    ap.add_argument("--depth-loss", choices=["rel", "logl1", "edge-logl1"], default="rel",
                    help="rel: |rendered - LiDAR| / LiDAR; logl1: DN-Splatter's log(1 + |rendered - LiDAR|) in metres; "
                         "edge-logl1: the same, weaker at photo edges (DN-Splatter on iPhone LiDAR: --depth-weight 0.2)")
    ap.add_argument("--erank-reg", type=float, default=0.0,
                    help="effective-rank penalty against needle and ribbon splats (paper: 0.01, from 7k of 40k steps)")
    ap.add_argument("--erank-from", type=float, default=0.175, help="fraction of the steps before --erank-reg starts")
    ap.add_argument("--sh-decay", type=float, default=0.0,
                    help="per-step decay of the view-dependent colour (SH bands 1-3): what the photos do not keep "
                         "asking for fades, so colours seen from untrained angles stay plausible (e.g. 5e-5)")
    ap.add_argument("--holdout", type=int, default=0, help="hold out every N-th photo and score the splat on them")
    ap.add_argument("--eval-pose-steps", type=int, default=150)
    ap.add_argument("--holdout-names", help="text file: exactly these photos are held out (same test set across runs)")
    ap.add_argument("--exclude", help="text file: photo names not to use")
    ap.add_argument("--depth-dir", help="per-photo mesh depth maps (scripts/splat/mesh_depth.py): geometry guide")
    ap.add_argument("--depth-weight", type=float, default=0.1)
    ap.add_argument("--half-res-until", type=float, default=0.0,
                    help="train on half-size photos for this fraction of the steps first (faster; detail comes after)")
    ap.add_argument("--eval-every", type=int, default=0, help="quick held-out score (colour fit) every N steps")
    ap.add_argument("--walls", help="walls.json (flat room walls in this frame): splats near a wall are kept flat on it")
    ap.add_argument("--wall-weight", type=float, default=0.05)
    ap.add_argument("--full-res-crops", action="store_true",
                    help="after --coarse-until, train on random --crop-size windows of the FULL-resolution photos "
                         "(read from a disk cache; no full photo on the GPU). Before that: whole photos at --max-side")
    ap.add_argument("--opacity-reg", type=float, default=0.01, help="penalty that fades splats the photos do not need")
    ap.add_argument("--reg-until", type=float, default=1.0,
                    help="fraction of steps with the opacity penalty (splats are only recycled until 0.8)")
    ap.add_argument("--scale-reg", type=float, default=0.01, help="penalty on splat size")
    ap.add_argument("--strategy", choices=["mcmc", "default", "budgeted", "none"], default="mcmc",
                    help="default: original 3DGS adaptive density; budgeted: keep the highest-gradient splits within --cap; "
                         "none: keep the start set")
    ap.add_argument("--sparse-cams", action="store_true",
                    help="update only the current photo's camera / colour correction (plain Adam also keeps moving "
                         "every other camera from its momentum, ~0.2 deg per visit: blur)")
    ap.add_argument("--reset-every", type=int, default=3000,
                    help="--strategy default: opacity reset interval (large scans see each photo rarely: reset less)")
    ap.add_argument("--app-reg", type=float, default=0.0,
                    help="pull the per-photo colour correction towards none, so the splats keep the true colours")
    ap.add_argument("--pose-lr", type=float, default=1e-4)
    ap.add_argument("--means-lr-mult", type=float, default=1.0, help="position step size (a dense start needs less)")
    ap.add_argument("--reg-visible", action="store_true",
                    help="opacity / size penalties only on the splats each photo sees (large scans)")
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="save the whole optimiser state to <out>.ckpt every N steps and resume from it when the same "
                         "command is run again (a crash then costs at most N steps; 0 = off). With "
                         "--training-checkpoint it sets that file's interval instead (0 = 4000)")
    ap.add_argument("--photos-on-cpu", action="store_true",
                    help="keep the --max-side photos in system RAM (one goes to the GPU per step): ~0.9 MB of "
                         "GPU memory per 640 px photo freed for splats on small cards")
    ap.add_argument("--photos-as-jpeg", action="store_true",
                    help="photos used at their own size (--max-side at least the photo's longer side) stay in RAM as "
                         "their JPEG bytes and are decoded per step: 1024 px training on a laptop with little RAM")
    ap.add_argument("--crop-size", type=int, default=1024)
    ap.add_argument("--coarse-until", type=float, default=0.3, help="fraction of steps on whole photos at --max-side")
    ap.add_argument("--photo-cache", help="folder for the decoded full-resolution photos (uncompressed; ~36 MB each "
                                         "for 4032x3024). Default: <out>.photo_cache")
    a = ap.parse_args(argv)
    if a.training_checkpoint and (not a.checkpoint_key or a.checkpoint_every < 0 or not a.full_res_crops
                                 or a.strategy != "mcmc" or a.pose_opt or a.appearance or a.bilateral_appearance):
        ap.error("training checkpoints require a fingerprint and fixed-camera MCMC crop training")
    own_ckpt = bool(a.checkpoint_every) and not a.training_checkpoint      # <out>.ckpt, any strategy
    if a.absgrad and a.strategy not in ("default", "budgeted"):
        ap.error("--absgrad requires --strategy default or budgeted")
    if a.exposure_model and not a.appearance:
        ap.error("--exposure-model is a form of --appearance: use both")
    if a.bilateral_appearance and a.appearance:
        ap.error("evaluate bilateral appearance separately from --appearance")
    if a.blur_motion and (a.strategy != "none" or a.blur_samples < 2 or a.full_res_crops):
        ap.error("blur experiment currently requires --strategy none, at least 2 samples, whole images")
    if a.grow_grad2d is not None and (not math.isfinite(a.grow_grad2d) or a.grow_grad2d <= 0):
        ap.error("--grow-grad2d must be positive and finite")
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = os.environ.get("NAMMA_SPLAT_DEVICE", "cuda")      # "cpu" only for the smoke test without a GPU
    t0 = time.time()
    cams, imgs, xyz, rgb = read_model(a.model, a.seed_points) if a.seed_points else read_model(a.model)
    skip = set(Path(a.exclude).read_text(encoding="utf-8").split()) if a.exclude else set()
    # photos (uint8). Default: all on the GPU at --max-side. --full-res-crops: the --max-side copy stays on the CPU
    # (one goes to the GPU per step) and the full-resolution photo goes to a disk cache read window by window.
    full_res = a.full_res_crops
    cache_dir = Path(a.photo_cache) if a.photo_cache else Path(a.out).with_suffix(".photo_cache")
    # a big scan (1,500 photos at 1024 px = 3.5 GB) would leave a 6 GB card no room for the splats
    photos_on_cpu = full_res or a.photos_on_cpu or len(imgs) * a.max_side ** 2 * 0.75 * 3 > 1.2e9
    pin = (dev == "cuda" and not a.photos_on_cpu                            # asked for: RAM is short too, do not pin
           and len(imgs) * a.max_side ** 2 * 0.75 * 3 <= 4e9)               # page-locking more starves the system
    views = []
    for im in imgs:
        f = Path(a.images) / im["name"]
        if not f.exists() or im["name"] in skip:
            continue
        w, h, fx, fy, cx, cy = cams[im["cam"]]
        pic = Image.open(f).convert("RGB")
        full = None
        if full_res:
            fx_full = fx * pic.size[0] / w; fy_full = fy * pic.size[1] / h
            Kf = np.array([[fx_full, 0, cx * pic.size[0] / w], [0, fy_full, cy * pic.size[1] / h], [0, 0, 1]], np.float32)
            photo_path = f if a.decode_crops_on_demand else splat_crops.cache_photo(cache_dir, im["name"], np.asarray(pic))
            full = {"path": photo_path, "W": pic.size[0],
                    "H": pic.size[1], "K": torch.from_numpy(Kf)}
        k = min(1.0, a.max_side / max(pic.size))
        if k < 1:
            pic = pic.resize((round(pic.size[0] * k), round(pic.size[1] * k)), Image.LANCZOS)
        kx, ky = pic.size[0] / w, pic.size[1] / h
        K = np.array([[fx * kx, 0, cx * kx], [0, fy * ky, cy * ky], [0, 0, 1]], np.float32)
        V = np.eye(4, dtype=np.float32); V[:3, :3] = im["R"]; V[:3, 3] = im["t"]
        dep = None
        if a.depth_dir and (Path(a.depth_dir) / f"{Path(im['name']).stem}.npy").exists():
            dep = torch.from_numpy(np.load(Path(a.depth_dir) / f"{Path(im['name']).stem}.npy").astype(np.float32))
        if a.photos_as_jpeg and k >= 1 and f.suffix.lower() in (".jpg", ".jpeg"):
            img = JpegPhoto(f.read_bytes(), (pic.size[1], pic.size[0], 3))
        else:
            img = torch.from_numpy(np.asarray(pic))
            img = (img.pin_memory() if pin else img) if photos_on_cpu else img.to(dev)
        views.append({"img": img, "K": torch.from_numpy(K),
                      "viewmat": torch.from_numpy(V), "name": im["name"], "depth": dep, "full": full})
    if len(views) < 3:
        raise SystemExit("fewer than 3 photos with cameras")
    views.sort(key=lambda v: v["name"])
    centres = np.array([-(v["viewmat"][:3, :3].numpy().T @ v["viewmat"][:3, 3].numpy()) for v in views])
    # a few cameras placed absurdly far away (a weak reconstruction: 1,800 units for a 20-unit room) must neither
    # train the splat nor set the scale: drop them, and take the scale from the 90th percentile, not the maximum
    dist = np.linalg.norm(centres - np.median(centres, axis=0), axis=1)
    keep = dist <= 5 * max(np.median(dist), 1e-9)
    dropped = [v["name"] for v, k in zip(views, keep) if not k]
    views = [v for v, k in zip(views, keep) if k]
    scene_scale = max(float(np.percentile(dist[keep], 90)) * 1.1, 0.01)
    # start points far outside the cameras' reach are the same kind of outlier
    if not math.isfinite(a.seed_radius_multiplier) or a.seed_radius_multiplier < 0:
        ap.error("--seed-radius-multiplier must be finite and nonnegative")
    if a.seed_radius_multiplier and len(xyz):
        near = np.linalg.norm(xyz - np.median(centres[keep], axis=0), axis=1) <= a.seed_radius_multiplier * scene_scale
        xyz, rgb = xyz[near], rgb[near]
    if len(xyz) < 4:
        raise SystemExit("fewer than four usable seed points")
    if a.strategy == "budgeted" and len(xyz) > a.cap:
        ap.error("the usable seed points exceed the Gaussian count budget (--cap)")
    if a.holdout_names:
        hn = set(Path(a.holdout_names).read_text(encoding="utf-8").split())
        test = [v for v in views if v["name"] in hn]
    else:
        test = [v for i, v in enumerate(views) if a.holdout and i % a.holdout == a.holdout // 2]
    tnames = {v["name"] for v in test}
    views = [v for v in views if v["name"] not in tnames]
    print(f"{len(views)} training photos{f' + {len(test)} held out' if test else ''} "
          f"{views[0]['img'].shape[1]}x{views[0]['img'].shape[0]} ({len(dropped)} outlying cameras dropped), "
          f"{len(xyz)} start points, scene scale {scene_scale:.2f}", flush=True)
    if full_res:
        fw, fh = views[0]["full"]["W"], views[0]["full"]["H"]
        crop_steps = a.iters - int(a.coarse_until * a.iters)
        source = ("on-demand JPEG decode" if a.decode_crops_on_demand else
                  f"{splat_crops.gb(splat_crops.cache_bytes(len(views), fw, fh)):.1f} GB cache in {cache_dir}")
        print(f"full-resolution crops: {fw}x{fh} photos, {a.crop_size}px windows from step "
              f"{int(a.coarse_until * a.iters)}, each full-res pixel supervised ~"
              f"{splat_crops.coverage_estimate(len(views), fw, fh, crop_steps, a.crop_size):.1f}x, {source}", flush=True)
        rng_crop = np.random.default_rng(a.seed)
        if not a.decode_crops_on_demand:
            for v in views:
                v["mm"] = splat_crops.open_cached(v["full"]["path"])

    ckpt_path = Path(a.out).with_suffix(".ckpt")
    ck = None
    if own_ckpt and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev, weights_only=True)
        ran = {k: v for k, v in vars(a).items() if k != "checkpoint_every"}
        if ck["args"] != ran or ck["names"] != [v["name"] for v in views]:
            raise SystemExit(f"{ckpt_path} was written by a different run (settings or photos); move it away first")

    # start: one splat per SfM point, size from the distance to its 3 nearest neighbours
    pts = torch.from_numpy(xyz).to(dev) if ck is None else ck["params"]["means"][:4]      # resuming: shapes only
    # mean distance to the 3 nearest neighbours, in chunks on the GPU (150 k points: 150 k x 150 k at once won't fit)
    if ck is not None:
        knn = torch.ones(len(pts), device=dev)
    elif len(pts) > 300_000:                              # a dense start (millions): brute force would not finish
        from scipy.spatial import cKDTree
        dk = cKDTree(xyz).query(xyz, k=4, workers=-1)[0][:, 1:].mean(1)
        knn = torch.from_numpy(dk.astype(np.float32)).to(dev)
    else:
        ch = max(256, min(2048, int(3e8 // max(1, len(pts)))))
        knn = torch.cat([torch.cdist(pts[i:i + ch], pts).topk(4, largest=False).values[:, 1:].mean(1)
                         for i in range(0, len(pts), ch)])
    n = len(pts)
    if ck is not None:
        rgb = rgb[:n]
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(pts.clone()),
        "scales": torch.nn.Parameter(torch.log(knn.clamp_min(1e-7))[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=dev).repeat(n, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), 0.5, device=dev))),
        "sh0": torch.nn.Parameter(((torch.from_numpy(rgb).to(dev) - 0.5) / C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(n, (a.sh_degree + 1) ** 2 - 1, 3, device=dev)),
    })
    if ck is not None:
        params = torch.nn.ParameterDict({k: torch.nn.Parameter(ck["params"][k].clone()) for k in params})
    lrs = {"means": 1.6e-4 * scene_scale * a.means_lr_mult, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3,
           "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / a.iters))
    if a.strategy == "mcmc":
        strategy = MCMCStrategy(cap_max=a.cap, refine_stop_iter=int(a.iters * 0.8))
        strategy.check_sanity(params, opts)
        state = strategy.initialize_state()
    elif a.strategy in ("default", "budgeted"):
        from gsplat.strategy import DefaultStrategy
        strategy_class = DefaultStrategy
        options = {}
        if a.strategy == "budgeted":
            from budgeted_strategy import BudgetedStrategy
            strategy_class = BudgetedStrategy
            options["cap"] = a.cap
        if a.absgrad:
            options.update(absgrad=True, grow_grad2d=a.grow_grad2d or .0008)
        elif a.grow_grad2d is not None:
            options["grow_grad2d"] = a.grow_grad2d
        if a.prune_opa is not None:
            options["prune_opa"] = a.prune_opa
        if a.revised_opacity:
            options["revised_opacity"] = True
        strategy = strategy_class(refine_stop_iter=int(a.iters * 0.5), reset_every=a.reset_every, refine_every=200, **options)
        strategy.check_sanity(params, opts)
        state = strategy.initialize_state(scene_scale=scene_scale)
    else:
        strategy, state = None, None
    extra = []
    pose_d = torch.zeros(len(views), 6, device=dev, requires_grad=True)
    pose_opt = None
    if a.pose_opt:                                       # small, regularised corrections (gsplat's pose_opt recipe)
        pose_opt = (torch.optim.SparseAdam([pose_d], lr=a.pose_lr) if a.sparse_cams
                    else torch.optim.Adam([pose_d], lr=a.pose_lr, weight_decay=1e-6))
        extra.append(pose_opt)
    app = torch.zeros(len(views), 6, device=dev, requires_grad=True)          # log-gain (3) + offset (3)
    if a.appearance:
        extra.append(torch.optim.SparseAdam([app], lr=1e-3) if a.sparse_cams else torch.optim.Adam([app], lr=1e-3))
    # --exposure-model: app[:, 0] log exposure, app[:, 1:3] log white balance of red / blue (green fixed); the shared
    # vignetting below. The splats keep the colours of an average exposure without vignetting (what the viewer shows)
    vig = torch.zeros(3, 3, device=dev, requires_grad=True)
    if a.exposure_model:
        extra.append(torch.optim.Adam([vig], lr=1e-3))

    def cam_row(table, i):
        """Row i of a per-photo parameter table (a sparse gradient with --sparse-cams)."""
        return Fn.embedding(torch.tensor([i], device=dev), table, sparse=True) if a.sparse_cams else table[i:i + 1]

    grids = None
    if a.bilateral_appearance:
        grids = torch.nn.Parameter(torch.zeros(len(views),12,4,8,8,device=dev))
        extra.append(torch.optim.Adam([grids], lr=1e-3))
    blur_motion = {}
    if a.blur_motion:
        blur_motion = json.loads(Path(a.blur_motion).read_text(encoding="utf-8"))
        if set(blur_motion) - {v["name"] for v in views}:
            ap.error("blur motion includes observations outside training")
        for name, displacement in blur_motion.items():
            if np.asarray(displacement).shape != (6,) or not np.isfinite(displacement).all():
                ap.error("blur motion must contain finite 6-vector exposure displacements")
    walls = json.loads(Path(a.walls).read_text(encoding="utf-8"))["walls"] if a.walls else []
    for w in walls:
        for k in ("u", "side", "up"):
            w[k] = torch.tensor(w[k], dtype=torch.float32, device=dev)

    def wall_loss():
        """Thickness along the wall normal + distance to the wall, for splats within 15 cm of a known flat wall."""
        mu, qn = params["means"], Fn.normalize(params["quats"], dim=1)
        w_, x_, y_, z_ = qn.unbind(1)
        R = torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_),
                         2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_),
                         2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)], 1).view(-1, 3, 3)
        sc, op = torch.exp(params["scales"]), torch.sigmoid(params["opacities"])
        tot = 0.0
        for w in walls:
            d = mu @ w["u"] - w["s"]
            t, h = mu @ w["side"], mu @ w["up"]
            m = (d.abs() < 0.15) & (t > w["t0"]) & (t < w["t1"]) & (h > w["h0"]) & (h < w["h1"])
            if m.sum() < 10:
                continue
            along = ((w["u"] @ R[m]) ** 2 * sc[m] ** 2).sum(1).clamp_min(1e-12).sqrt()   # sqrt(n^T Sigma n)
            tot = tot + along.mean() + (op[m].detach() * d[m].abs()).mean()
        return tot

    surf = None
    if a.normal_reg:                          # surface normals of the LiDAR start points (plane fit, 16 neighbours)
        from scipy.spatial import cKDTree
        tree = cKDTree(xyz)
        _, nb = tree.query(xyz, k=16, workers=-1)
        normals = np.empty_like(xyz)
        for s0 in range(0, len(xyz), 500_000):
            P = xyz[nb[s0:s0 + 500_000]]
            P = P - P.mean(1, keepdims=True)
            normals[s0:s0 + 500_000] = np.linalg.eigh(np.einsum("nki,nkj->nij", P, P))[1][:, :, 0]
        surf = {"tree": tree, "normals": torch.from_numpy(normals).to(dev), "idx": None, "near": None}
        del nb
    carve, carved_total = None, 0
    if a.carve_every:                         # free-space carving from the measured LiDAR depth (carve.py)
        import carve as carve_mod
        index = [i for i, v in enumerate(views) if v["depth"] is not None]
        if not index:
            ap.error("--carve-every needs --depth-dir")
        near, valid = carve_mod.depth_stack([views[i]["depth"] for i in index], dev)
        carve = {"index": index, "near": near, "valid": valid, "K": [views[i]["K"].to(dev) for i in index],
                 "size": [(views[i]["img"].shape[1], views[i]["img"].shape[0]) for i in index]}
    order, first_step = [], 0
    if a.training_checkpoint:                            # fixed-camera MCMC crop runs (training_checkpoint.py)
        import training_checkpoint
        if Path(a.training_checkpoint).exists():
            first_step, order, state = training_checkpoint.restore(a.training_checkpoint, a.checkpoint_key,
                                                                    params, opts, sched, rng_crop)
            print(f"Resuming after step {first_step}", flush=True)
    every_opt = lambda: list(opts.values()) + extra
    if ck is not None:
        for opt, saved in zip(every_opt(), ck["optimisers"]):
            opt.load_state_dict(saved)
        sched.load_state_dict(ck["scheduler"])
        state = ck["strategy_state"]
        with torch.no_grad():
            pose_d.copy_(ck["pose_d"])
            app.copy_(ck["app"])
            if ck.get("vig") is not None:
                vig.copy_(ck["vig"])
            if grids is not None:
                grids.copy_(ck["grids"])
        order, first_step, t0 = ck["order"], ck["step"], time.time() - ck["elapsed"]
        random.setstate(ck["python_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if dev == "cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        print(f"resumed from step {first_step} ({len(params['means'])} splats)", flush=True)
        del ck
    for step in range(first_step, a.iters):
        if not order:
            order = random.sample(range(len(views)), len(views))
        vi = order.pop()
        v = views[vi]
        fine = full_res and step >= a.coarse_until * a.iters
        dwin = None
        if fine:                                         # a full-resolution window of this photo
            dshape = tuple(v["depth"].shape) if (a.depth_dir and v["depth"] is not None) else None
            x0, y0, cw, chh, dwin = splat_crops.crop_box(v["full"]["W"], v["full"]["H"], a.crop_size, rng_crop, dshape)
            if a.decode_crops_on_demand:
                with Image.open(v["full"]["path"]) as pic:
                    window = np.array(pic.convert("RGB").crop((x0, y0, x0+cw, y0+chh)))
            else:
                window = splat_crops.read_window(v["mm"], x0, y0, cw, chh)
            gt = torch.from_numpy(window).to(dev, non_blocking=True).float()[None] / 255.0
            K = splat_crops.crop_K(v["full"]["K"], x0, y0).to(dev)
        else:
            gt = v["img"].to(dev, non_blocking=True).float()[None] / 255.0
            K = v["K"].to(dev)
        if not fine and step < a.half_res_until * a.iters:                    # early steps: coarse shape at a quarter of the pixels
            gt = Fn.avg_pool2d(gt.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
            K = K * torch.tensor([[0.5], [0.5], [1.0]], device=dev)
        H, W = gt.shape[1:3]
        V = v["viewmat"].to(dev)
        if a.pose_opt:
            V = se3_exp(cam_row(pose_d, vi))[0] @ V
        use_depth = a.depth_dir is not None and v["depth"] is not None
        out, alpha, info = render(params, V, K, W, H, min(step // 1000, a.sh_degree),
                                  "RGB+ED" if use_depth else "RGB", **({"absgrad": True} if a.absgrad else {}))
        if use_depth:
            out, rd = out[..., :3], out[..., 3]
        if v["name"] in blur_motion:
            displacement = torch.tensor(blur_motion[v["name"]], device=dev, dtype=V.dtype)
            colours = []
            for fraction in torch.linspace(-.5, .5, a.blur_samples, device=dev):
                blurred = render(params, se3_exp((fraction*displacement)[None])[0] @ V,
                                 K, W, H, min(step//1000, a.sh_degree))[0]
                colours.append(blurred)
            out = torch.stack(colours).mean(0)
        if grids is not None:
            from bilateral import apply_grid, regularisation
            box = (x0/v["full"]["W"], y0/v["full"]["H"],
                   (x0+cw-1)/v["full"]["W"], (y0+chh-1)/v["full"]["H"]) if fine else (0,0,1,1)
            out = apply_grid(out, grids[vi], box)
        if a.appearance and a.exposure_model:
            av = cam_row(app, vi)[0]
            log_gain = torch.stack([av[0] + av[1], av[0], av[0] + av[2]])
            out = out * torch.exp(log_gain) * vignette_gain(vig, K, W, H)
            app_penalty = a.app_reg * (av[:3] ** 2).sum()
        elif a.appearance:
            av = cam_row(app, vi)[0]
            out = out * torch.exp(av[:3]) + av[3:]
            app_penalty = a.app_reg * (av ** 2).sum()
        if strategy is not None:
            strategy.step_pre_backward(params, opts, state, step, info)
        l1 = (out - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(out.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)))
        if grids is not None:
            loss = loss + 1e-4*regularisation(grids[vi])
        if a.appearance and a.app_reg > 0:
            loss = loss + app_penalty
        o_reg = a.opacity_reg if step < a.reg_until * a.iters else 0.0
        if fine or a.reg_visible:
            # a full-resolution window sees ~1/12 of the photo: penalising EVERY splat's opacity / size each step while
            # only the visible ones get pulled back by the photo made almost all splats transparent and tiny (Namma
            # Capture kitchen 2026-11-24: 1,452 of 600,000 splats opaque, median size 0, 10 % within 5 cm of the model).
            # In windows the penalties apply to the splats this window can see.
            vis = (info["radii"] > 0).reshape(len(params["means"]), -1).any(dim=1) if info["radii"].numel() else None
            if vis is not None and vis.any():
                loss = loss + o_reg * torch.sigmoid(params["opacities"][vis]).mean() \
                    + a.scale_reg * torch.exp(params["scales"][vis]).mean()
        else:
            loss = loss + o_reg * torch.sigmoid(params["opacities"]).mean() + a.scale_reg * torch.exp(params["scales"]).mean()
        if a.flat_reg:                        # flat discs on the surfaces: a blob's thickness smears close / oblique views
            loss = loss + a.flat_reg * torch.exp(params["scales"]).min(dim=1).values.mean()
        if a.erank_reg and step >= int(a.erank_from * a.iters):
            seen = (info["radii"] > 0).reshape(len(params["means"]), -1).any(dim=1) if info["radii"].numel() else None
            sc = params["scales"][seen] if seen is not None and seen.any() else params["scales"]
            loss = loss + a.erank_reg * erank_penalty(sc)
        if surf is not None:                  # ... lying along the measured surface: thin axis = LiDAR normal
            if surf["idx"] is None or len(surf["idx"]) != len(params["means"]) or step % 500 == 0:
                dist, nearest = surf["tree"].query(params["means"].detach().cpu().numpy(), workers=-1)
                surf["idx"] = torch.from_numpy(nearest).to(dev)
                surf["near"] = torch.from_numpy(dist < 0.03).to(dev)
            m = surf["near"].nonzero()[:, 0]
            if len(m) > 400_000:              # a random 400 k per step: same pull, a fraction of the GPU memory
                m = m[torch.randint(len(m), (400_000,), device=dev)]
            if len(m):
                qn = Fn.normalize(params["quats"][m], dim=1)
                w_, x_, y_, z_ = qn.unbind(1)
                R = torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_),
                                 2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_),
                                 2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)],
                                1).view(-1, 3, 3)
                thin = params["scales"][m].detach().argmin(dim=1)
                axis = R.gather(2, thin[:, None, None].expand(-1, 3, 1))[..., 0]
                loss = loss + a.normal_reg * (1 - (axis * surf["normals"][surf["idx"][m]]).sum(1).abs()).mean()
        if use_depth:                                    # relative depth error where the mesh is seen
            md = v["depth"].to(dev)
            depth_valid = None
            if a.depth_edge_mask:
                from depth_edges import reliable_depth
                depth_valid = reliable_depth(md)
            if dwin is not None:                         # the depth pixels under this window (aligned by crop_box)
                dx0, dy0, dnw, dnh = dwin
                md = md[dy0:dy0 + dnh, dx0:dx0 + dnw]
                if depth_valid is not None:
                    depth_valid = depth_valid[dy0:dy0 + dnh, dx0:dx0 + dnw]
            rdd = Fn.interpolate(rd[:, None], size=md.shape, mode="area")[0, 0]
            m = md > 0.1
            if depth_valid is not None:
                m = m & depth_valid
            if m.any() and a.depth_loss == "edge-logl1":
                loss = loss + a.depth_weight * edge_aware_log_l1(rdd, md, gt, m)
            elif m.any() and a.depth_loss == "logl1":
                loss = loss + a.depth_weight * log_l1(rdd, md, m)
            elif m.any():
                loss = loss + a.depth_weight * ((rdd[m] - md[m]).abs() / md[m]).mean()
        if walls and step >= 3000:
            loss = loss + a.wall_weight * wall_loss()
        loss.backward()
        for o in list(opts.values()) + extra:
            # full-resolution windows (a quarter of the photo's width, often a plain wall) do not pin a camera: poses
            # corrected on whole photos are frozen there. Measured on the Namma Capture kitchen (2026-11-24): with the
            # correction running on windows the cameras drifted 2.2 deg / 5 cm (median), max 5.8 deg / 19 cm, and the
            # splat no longer lined up with the model (14 % within 5 cm)
            if o is pose_opt and fine:
                o.zero_grad(set_to_none=True)
                continue
            o.step(); o.zero_grad(set_to_none=True)
        if pose_opt is not None and full_res and step + 1 == int(a.coarse_until * a.iters):
            dd = pose_d.detach()
            print(f"pose correction after whole photos: rot median {float(torch.rad2deg(dd[:, :3].norm(dim=1)).median()):.3f}"
                  f" deg, shift median {float(dd[:, 3:].norm(dim=1).median()):.4f}; frozen for the full-resolution windows",
                  flush=True)
        sched.step()
        if a.sh_decay > 0 and step >= 1000:   # decoupled decay: only view-dependent colour the photos keep asking for stays
            with torch.no_grad():
                params["shN"].mul_(1 - a.sh_decay)
        if a.strategy == "mcmc":
            strategy.step_post_backward(params, opts, state, step, info, lr=sched.get_last_lr()[0])
        elif a.strategy in ("default", "budgeted"):
            if a.strategy == "default" and len(params["means"]) >= a.cap:
                strategy.grow_grad2d = float("inf")
            if a.revised_opacity:
                # gsplat's revised split gives each child logit(1 - sqrt(1 - sigmoid(o))): from o = 16.7 the sigmoid
                # rounds to 1.0 in float32 and the children's opacity to +inf (D ended with 785 splats above 17). gsplat
                # caps alpha at 0.999 = sigmoid(6.9) when rendering, so holding o at or below 15 changes no pixel.
                with torch.no_grad():
                    params["opacities"].data.clamp_(max=15.0)
            strategy.step_post_backward(params, opts, state, step, info, packed=False)
        if a.max_splat_scale > 0:
            with torch.no_grad():
                params["scales"].data.clamp_(max=math.log(a.max_splat_scale))
        if a.max_aniso > 0:                   # needles: longest axis at most max_aniso x the middle one
            with torch.no_grad():
                s = params["scales"].data
                s.clamp_(max=(s.median(dim=1).values + math.log(a.max_aniso))[:, None])
        if (carve is not None and step >= 1000 and (step + 1) % a.carve_every == 0
                and step < a.carve_until * a.iters):
            from gsplat.strategy.ops import remove
            with torch.no_grad():
                cams = [se3_exp(pose_d[i:i + 1].detach())[0] @ views[i]["viewmat"].to(dev) if a.pose_opt
                        else views[i]["viewmat"].to(dev) for i in carve["index"]]
                empty, seen = carve_mod.free_space_votes(params["means"], cams, carve["K"], carve["size"],
                                                         carve["near"], carve["valid"])
                gone = carve_mod.floaters(empty, seen)
            if gone.any():
                remove(params, opts, state, gone)
                carved_total += int(gone.sum())
                print(f"carved {int(gone.sum())} splats in LiDAR-measured free space (total {carved_total})", flush=True)
        if (a.late_prune_opa > 0 and strategy is not None and step >= int(a.iters * 0.5)
                and (step + 1) % 1000 == 0):
            from gsplat.strategy.ops import remove
            with torch.no_grad():
                faint = torch.sigmoid(params["opacities"].flatten()) < a.late_prune_opa
            if faint.any():
                remove(params, opts, state, faint)
                print(f"pruned {int(faint.sum())} faint splats (opacity < {a.late_prune_opa})", flush=True)
        if own_ckpt and (step + 1) % a.checkpoint_every == 0 and step + 1 < a.iters:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            # Saving GPU tensors directly raised the allocator peak by 1.2 GB (3.9 -> 5.1 GB, 2.6 M splats, 2026-11-30)
            # and the card to 7.0-7.45 GB: copy to CPU first, one tensor at a time.
            def cpu(x):
                if torch.is_tensor(x):
                    return x.detach().cpu()
                if isinstance(x, dict):
                    return {k: cpu(v) for k, v in x.items()}
                if isinstance(x, (list, tuple)):
                    return type(x)(cpu(v) for v in x)
                return x
            tmp = ckpt_path.with_suffix(".ckpt.tmp")
            with open(tmp, "wb") as stream:
                torch.save(cpu({"step": step + 1, "args": {k: v for k, v in vars(a).items() if k != "checkpoint_every"},
                            "names": [v["name"] for v in views], "params": {k: v.detach() for k, v in params.items()},
                            "optimisers": [o.state_dict() for o in every_opt()], "scheduler": sched.state_dict(),
                            "strategy_state": state, "pose_d": pose_d.detach(), "app": app.detach(), "vig": vig.detach(),
                            "grids": None if grids is None else grids.detach(), "order": order,
                            "elapsed": time.time() - t0, "python_rng": random.getstate(),
                            "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state() if dev == "cuda" else None}), stream)
                stream.flush()
                os.fsync(stream.fileno())                     # a power cut must not leave an empty file
            os.replace(tmp, ckpt_path)                        # the previous checkpoint stays until this one is whole
            if dev == "cuda":
                torch.cuda.empty_cache()
        if test and a.eval_every and (step + 1) % a.eval_every == 0 and step + 1 < a.iters:
            agg, _ = evaluate(params, test, dev, min(step // 1000, a.sh_degree), 0)
            print(f"eval step {step + 1} heldout colour PSNR {agg['colour']:.3f} {time.time() - t0:.0f}s", flush=True)
        if dev == "cuda" and step % 500 == 0:          # keep the card's reserved memory near what is in use
            torch.cuda.empty_cache()
        if step % 250 == 0 or step == a.iters - 1:
            sz = torch.exp(params["scales"]).max(1).values
            print(f"step {step + 1}/{a.iters} loss {float(loss):.4f} psnr {psnr_of(out, gt):.2f} splats "
                  f"{len(params['means'])} size p50/p99/max {float(sz.median()):.3f}/{float(sz.quantile(0.99)):.3f}/"
                  f"{float(sz.max()):.2f} gpu {(torch.cuda.max_memory_allocated() if dev == 'cuda' else 0) / 2**30:.2f} GB "
                  f"(reserved {(torch.cuda.memory_reserved() if dev == 'cuda' else 0) / 2**30:.2f}) {time.time() - t0:.0f}s",
                  flush=True)
        if a.training_checkpoint and (step+1) % (a.checkpoint_every or 4000) == 0:
            training_checkpoint.save(a.training_checkpoint, a.checkpoint_key, step+1, params, opts, sched,
                                     state, order, rng_crop)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_ply(out_path, params, stable_ids=bool(a.camera_table))
    if grids is not None:
        np.save(out_path.with_suffix(".bilateral.npy"), grids.detach().cpu().numpy())
    if a.blur_motion:
        out_path.with_suffix(".blur.json").write_text(json.dumps(blur_motion), encoding="utf-8")
    if a.camera_table:
        import platform
        from importlib.metadata import version
        checkpoint_dir = Path(a.camera_table).parent
        for filename, payload in [
            ("config.json", vars(a)),
            ("provenance.json", {"torch": str(torch.__version__), "gsplat": version("gsplat"),
                                 "cuda": torch.version.cuda, "python": platform.python_version(),
                                 "gpu": torch.cuda.get_device_name() if dev == "cuda" else None})]:
            with (checkpoint_dir / filename).open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, allow_nan=False)
        rows = []
        for i, view in enumerate(views):
            colour = app[i].detach()
            rows.append({"name": view["name"], "width": view["img"].shape[1],
                         "height": view["img"].shape[0], "K": view["K"].tolist(),
                         "T_camera_from_world": view["viewmat"].tolist(),
                         "train_delta_se3": pose_d[i].detach().tolist(),
                         "colour_gain": colour[:3].exp().tolist(),
                         "colour_offset": colour[3:].tolist()})
        with Path(a.camera_table).open("x", encoding="utf-8") as stream:
            json.dump(rows, stream, allow_nan=False)
    if full_res and not a.decode_crops_on_demand:
        import shutil
        for v in views:
            v.pop("mm", None)
        shutil.rmtree(cache_dir, ignore_errors=True)
    summary = {"photos": len(views), "iters": a.iters, "splats": len(params["means"]), "seconds": round(time.time() - t0, 1),
               "gpu_peak_gb": round((torch.cuda.max_memory_allocated() if dev == "cuda" else 0) / 2**30, 2), "max_side": a.max_side,
               "bytes": out_path.stat().st_size, "frame": "input cameras", "pose_opt": a.pose_opt,
               "appearance": a.appearance, "depth_weight": a.depth_weight if a.depth_dir else 0,
               "max_splat_scale": a.max_splat_scale,
               "full_res_crops": ({"crop_size": a.crop_size, "coarse_until": a.coarse_until,
                                   "photo_size": [views[0]["full"]["W"], views[0]["full"]["H"]]} if full_res else None)}
    if a.pose_opt:
        dd = pose_d.detach()
        rot = torch.rad2deg(dd[:, :3].norm(dim=1))
        shift = dd[:, 3:].norm(dim=1)
        summary["pose_correction"] = {"rot_deg_median": round(float(rot.median()), 3), "rot_deg_max": round(float(rot.max()), 3),
                                      "shift_median": round(float(shift.median()), 4), "shift_max": round(float(shift.max()), 4)}
    if a.exposure_model:
        ex = app.detach()[:, :3]
        summary["exposure_model"] = {"exposure_log_sd": round(float(ex[:, 0].std()), 4),
                                     "white_balance_log_sd": [round(float(ex[:, 1].std()), 4), round(float(ex[:, 2].std()), 4)],
                                     "vignetting_rgb_r2_r4_r6": [[round(float(x), 5) for x in row] for row in vig.detach().tolist()]}
    if a.depth_loss != "rel":
        summary["depth_loss"] = a.depth_loss
    if a.erank_reg:
        summary["erank_reg"] = a.erank_reg
    if a.sh_decay:
        summary["sh_decay"] = a.sh_decay
    if a.revised_opacity:
        summary["revised_opacity"] = True
    if test:
        agg, per = evaluate(params, test, dev, a.sh_degree, a.eval_pose_steps)
        summary["heldout"] = {"photos": len(test), **agg}
        summary["heldout_per_photo"] = per
        print("heldout", json.dumps(summary["heldout"]), flush=True)
    (out_path.with_suffix(".json")).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    ckpt_path.unlink(missing_ok=True)
    print("done", json.dumps({k: v for k, v in summary.items() if k != "heldout_per_photo"}), flush=True)


if __name__ == "__main__":
    main()
