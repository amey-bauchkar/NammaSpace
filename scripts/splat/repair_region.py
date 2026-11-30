"""Retrain one box of a trained splat from the real photos, everything else frozen; keep it only if held-out photos agree.

    tools/splat-env/Scripts/python.exe scripts/splat/repair_region.py room.ply --train DIR --check DIR \
        --box x0 y0 z0 x1 y1 z1 --out DIR

--train / --check: folders with model/ (COLMAP text), images/ and, for --train, depth/ (as multipass.write_inputs makes
them). --check photos must never have been trained on. The box is in the splat's frame, in metres. Each photo's camera
and exposure are first fitted to the frozen input splat (the trainer does not save its corrections), then only the
splats inside the box are optimised and densified, looking only at the image window the box covers.
Writes DIR/report.json and DIR/compare.jpg (photo | before | after); DIR/repaired.ply only if the gate accepts.
The input file is never changed. DIR holds personal capture data: keep it out of version control.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from eval_cameras import exposure  # noqa: E402
from namma.afe.repair_gate import decide  # noqa: E402
from render_development import load_parameters  # noqa: E402
from train_splat import C0, psnr_of, read_model, render, save_ply, se3_exp, ssim  # noqa: E402

DEV = "cuda"


def visible_views(folder, points, max_dist, min_share=0.15):
    """Photos that see the box, best first (large share, close). LiDAR depth removes photos where it is hidden."""
    cams, imgs, _, _ = read_model(folder / "model")
    found = []
    for im in imgs:
        w, h, fx, fy, cx, cy = cams[im["cam"]]
        p = points @ im["R"].T + im["t"]
        z = p[:, 2]
        u = fx * p[:, 0] / np.maximum(z, 1e-6) + cx
        v = fy * p[:, 1] / np.maximum(z, 1e-6) + cy
        ok = (z > 0.2) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        path = folder / "depth" / (Path(im["name"]).stem + ".npy")
        depth = np.load(path) if path.exists() else None
        if depth is not None:
            du = np.clip((u * depth.shape[1] / w).astype(int), 0, depth.shape[1] - 1)
            dv = np.clip((v * depth.shape[0] / h).astype(int), 0, depth.shape[0] - 1)
            ok &= (depth[dv, du] <= 0) | (z < depth[dv, du] + 0.15)
        share, distance = ok.mean(), float(np.median(z[ok])) if ok.any() else 1e9
        if share < min_share or distance > max_dist:
            continue
        x0, x1 = np.percentile(u[ok], [1, 99])
        y0, y1 = np.percentile(v[ok], [1, 99])
        x0, y0 = max(0, int(x0) - 16), max(0, int(y0) - 16)
        x1, y1 = min(w, int(x1) + 17), min(h, int(y1) + 17)
        if x1 - x0 < 96 or y1 - y0 < 96:                       # LPIPS / SSIM need a real window
            continue
        V = np.eye(4, dtype=np.float32)
        V[:3, :3], V[:3, 3] = im["R"], im["t"]
        found.append({"name": im["name"], "score": distance / share, "photo": folder / "images" / im["name"],
                      "depth": depth, "window": (x0, y0, x1, y1), "size": (w, h),
                      "K": torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=DEV),
                      "V": torch.from_numpy(V).to(DEV)})
    return sorted(found, key=lambda r: r["score"])


def fit_camera(params, view, degree, steps):
    """Pose + per-channel exposure of one photo against the frozen input splat; then keep only the window."""
    gt = torch.from_numpy(np.asarray(Image.open(view["photo"]).convert("RGB")).copy())
    full = gt.to(DEV).float()[None] / 255.0
    w, h = view["size"]
    d = torch.zeros(1, 6, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([d], lr=1e-3)
    for _ in range(steps):
        out = render(params, se3_exp(d)[0] @ view["V"], view["K"], w, h, degree)[0][..., :3]
        with torch.no_grad():                                   # as eval_cameras: no gradient through the exposure fit
            gain, offset = exposure(out, full)
        opt.zero_grad()
        (out * gain + offset - full).abs().mean().backward()
        opt.step()
    with torch.no_grad():
        V = se3_exp(d)[0] @ view["V"]
        view["gain"], view["offset"] = exposure(render(params, V, view["K"], w, h, degree)[0][..., :3], full)
    x0, y0, x1, y1 = view["window"]
    view["V"] = V.detach()
    view["K"] = view["K"].clone()
    view["K"][0, 2] -= x0
    view["K"][1, 2] -= y0
    view["gt"] = gt[y0:y1, x0:x1].clone()
    if view["depth"] is not None:
        depth = torch.from_numpy(view["depth"].astype(np.float32))[None, None]
        view["depth"] = Fn.interpolate(depth, size=(h, w), mode="nearest")[0, 0, y0:y1, x0:x1].clone()


def draw(params, view, degree, mode="RGB"):
    h, w = view["gt"].shape[:2]
    out, alpha, info = render(params, view["V"], view["K"], w, h, degree, mode)
    rgb = out[..., :3] * view["gain"] + view["offset"]
    return rgb, (out[..., 3] if mode != "RGB" else None), info


def box_mask(params, inside, view):
    """Pixels the box owns: at least half their colour comes from splats inside it (occlusion included)."""
    h, w = view["gt"].shape[:2]
    marked = {**params, "sh0": ((inside.float()[:, None].expand(-1, 3) - 0.5) / C0)[:, None, :], "shN": params["shN"][:, :0]}
    with torch.no_grad():
        return render(marked, view["V"], view["K"], w, h, 0)[0][0, ..., 0] > 0.5


def score(params, views, degree, perceptual):
    """LPIPS and PSNR over the box's own pixels (view["mask"], fixed from the input splat for before and after)."""
    rows, images = [], []
    for v in views:
        with torch.no_grad():
            out = draw(params, v, degree)[0].clamp(0, 1)
            gt = v["gt"].to(DEV).float()[None] / 255.0
            x, y = out.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)
            m = v["mask"]
            rows.append({"name": v["name"], "lpips": float(perceptual(x * 2 - 1, y * 2 - 1)[0, 0][m].mean()),
                         "psnr": psnr_of(out[0][m], gt[0][m]), "share": float(m.float().mean())})
            images.append((out[0].cpu().numpy() * 255 + .5).astype(np.uint8))
    return rows, images


def lidar_seeds(views, lo, hi, voxel, rest):
    """New splats on the LiDAR surfaces inside the box, one per voxel, coloured from the photo that sees it."""
    xyz, rgb = [], []
    for v in views:
        if v["depth"] is None:
            continue
        depth = v["depth"].to(DEV)[::3, ::3]
        gt = v["gt"].to(DEV)[::3, ::3].float() / 255.0
        ys, xs = torch.meshgrid(torch.arange(depth.shape[0], device=DEV) * 3,
                                torch.arange(depth.shape[1], device=DEV) * 3, indexing="ij")
        K, V = v["K"], v["V"]
        cam = torch.stack([(xs - K[0, 2]) / K[0, 0] * depth, (ys - K[1, 2]) / K[1, 1] * depth, depth], -1)
        world = (cam - V[:3, 3]) @ V[:3, :3]
        keep = (depth > 0.1) & (world >= lo).all(-1) & (world <= hi).all(-1)
        xyz.append(world[keep])
        rgb.append(((gt[keep] - v["offset"]) / v["gain"].clamp_min(0.2)).clamp(0, 1))   # undo that photo's exposure
    if not xyz:
        return None
    xyz, rgb = torch.cat(xyz), torch.cat(rgb)
    if not len(xyz):
        return None
    _, first = np.unique(np.floor(xyz.cpu().numpy() / voxel).astype(np.int64), axis=0, return_index=True)
    first = torch.from_numpy(first).to(DEV)
    n = len(first)
    return {"means": xyz[first], "quats": torch.tensor([1.0, 0, 0, 0], device=DEV).repeat(n, 1),
            "scales": torch.full((n, 3), math.log(voxel * 0.7), device=DEV),
            "opacities": torch.full((n,), math.log(0.1 / 0.9), device=DEV),
            "sh0": ((rgb[first] - 0.5) / C0)[:, None, :], "shN": torch.zeros(n, rest, 3, device=DEV)}


def region_info(info, frozen):
    """The rasterizer's record restricted to the trainable rows, which follow the frozen ones."""
    means2d = info["means2d"]
    local = means2d.detach()[:, frozen:]
    local.grad = means2d.grad[:, frozen:]
    return {**info, "means2d": local, "radii": info["radii"][:, frozen:]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splat", type=Path)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--check", type=Path, required=True)
    ap.add_argument("--box", type=float, nargs=6, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--cap", type=int, default=120_000, help="maximum splats inside the box")
    ap.add_argument("--max-views", type=int, default=200)
    ap.add_argument("--max-dist", type=float, default=4.0, help="train only on photos this close to the box (m)")
    ap.add_argument("--grow-grad2d", type=float, default=2e-4)
    ap.add_argument("--depth-weight", type=float, default=0.2)
    ap.add_argument("--pose-steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-share", type=float, default=0.10, help="least share of a photo's window the box must own")
    ap.add_argument("--check-from-train", type=int, default=0, help="also judge with every N-th training photo of the "
                    "box, left out of the repair (0 = only --check photos)")
    ap.add_argument("--seed-voxel", type=float, default=0.012, help="add LiDAR start points at this spacing (m); 0 = none")
    ap.add_argument("--pose-lr", type=float, default=0.0, help="keep refining each training camera; 0 = off")
    a = ap.parse_args(argv)
    lo, hi = np.array(a.box[:3]), np.array(a.box[3:])
    if not ((hi > lo).all() and (hi - lo).max() <= 2.5):
        raise SystemExit("the box needs min < max and at most 2.5 m per side")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    import lpips
    from gsplat.strategy import DefaultStrategy
    perceptual = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(DEV).eval()
    for p in perceptual.parameters():
        p.requires_grad_(False)
    started = time.time()
    base = load_parameters(a.splat, DEV)
    degree = int(round((base["shN"].shape[1] + 1) ** 0.5)) - 1
    box_lo = torch.tensor(lo, dtype=torch.float32, device=DEV)
    box_hi = torch.tensor(hi, dtype=torch.float32, device=DEV)
    inside = ((base["means"] >= box_lo) & (base["means"] <= box_hi)).all(1)
    if inside.sum() < 100:
        raise SystemExit("the box holds almost no splats")
    points = base["means"][inside].cpu().numpy()
    points = points[np.random.default_rng(a.seed).choice(len(points), min(2000, len(points)), replace=False)]
    train = visible_views(a.train, points, a.max_dist)[:a.max_views]
    check = visible_views(a.check, points, 2 * a.max_dist)
    if {v["name"] for v in train} & {v["name"] for v in check}:
        raise SystemExit("check photos must not be training photos")
    print(f"{int(inside.sum())} splats in the box, {len(train)} training and {len(check)} check photos", flush=True)
    lent = len(train) // a.check_from_train if a.check_from_train else 0
    if len(train) - lent < 20 or len(check) + lent < 8:
        raise SystemExit("not enough photos of this box: rescan it rather than repair it")
    for v in train + check:
        fit_camera(base, v, degree, a.pose_steps)
        v["mask"] = box_mask(base, inside, v)
    print(f"cameras fitted {time.time() - started:.0f}s", flush=True)
    # only photos where the box owns a real part of the picture can train it or judge it
    train, check = ([v for v in views if v["mask"].float().mean() >= a.min_share] for views in (train, check))
    if a.check_from_train:
        # Every N-th training photo of the box is left out of the repair and judges it too. The input splat trained on
        # these photos, so they favour it: a repair must beat a model that memorised them (biased toward rejection).
        borrowed = train[a.check_from_train // 2::a.check_from_train]
        taken = {id(v) for v in borrowed}
        train = [v for v in train if id(v) not in taken]
        check = check + borrowed
        print(f"{len(borrowed)} training photos left out of the repair to judge it", flush=True)
    print(f"box fills at least {a.min_share:.0%} of the window in {len(train)} training and {len(check)} check photos",
          flush=True)
    if len(train) < 20 or len(check) < 8:
        raise SystemExit("the box is hardly visible in the photos: rescan it rather than repair it")
    before, before_images = score(base, check, degree, perceptual)
    probe = train[:: max(1, len(train) // 12)]                  # training photos, to tell "cannot fit" from "overfits"
    probe_before = score(base, probe, degree, perceptual)[0]

    frozen = {k: v[~inside] for k, v in base.items()}
    nf = len(frozen["means"])
    start = {k: v[inside].clone() for k, v in base.items()}
    if a.seed_voxel:
        seeds = lidar_seeds(train, box_lo, box_hi, a.seed_voxel, start["shN"].shape[1])
        if seeds:
            start = {k: torch.cat([start[k], seeds[k]]) for k in start}
            print(f"{len(seeds['means'])} LiDAR start points added", flush=True)
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in start.items()})
    poses = torch.zeros(len(train), 6, device=DEV, requires_grad=True)
    pose_opt = torch.optim.SparseAdam([poses], lr=a.pose_lr) if a.pose_lr else None
    lrs = {"means": 3e-4, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15) for k, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.03 ** (1.0 / a.steps))
    strategy = DefaultStrategy(refine_start_iter=300, refine_stop_iter=int(a.steps * 0.6), refine_every=100,
                               reset_every=10 ** 9, grow_grad2d=a.grow_grad2d)
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=1.0)           # split splats over 1 cm, clone smaller ones
    order = []
    for step in range(a.steps):
        if not order:
            order = random.sample(range(len(train)), len(train))
        index = order.pop()
        v = train[index]
        if pose_opt:
            delta = Fn.embedding(torch.tensor([index], device=DEV), poses, sparse=True)
            v = {**v, "V": se3_exp(delta)[0] @ v["V"]}
        joined = {k: torch.cat([frozen[k], params[k]]) for k in params}
        use_depth = v["depth"] is not None
        out, depth, info = draw(joined, v, degree, "RGB+ED" if use_depth else "RGB")
        gt = v["gt"].to(DEV).float()[None] / 255.0
        strategy.step_pre_backward(params, opts, state, step, info)
        loss = 0.8 * (out - gt).abs().mean() + 0.2 * (1 - ssim(out.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)))
        if use_depth:
            md = v["depth"].to(DEV)
            m = md > 0.1
            if m.any():
                loss = loss + a.depth_weight * ((depth[0][m] - md[m]).abs() / md[m]).mean()
        loss.backward()
        for o in [*opts.values(), *([pose_opt] if pose_opt else [])]:
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        if len(params["means"]) >= a.cap:
            strategy.grow_grad2d = float("inf")
        strategy.step_post_backward(params, opts, state, step, region_info(info, nf), packed=False)
        with torch.no_grad():
            params["means"].data.clamp_(min=box_lo, max=box_hi)
            params["scales"].data.clamp_(max=math.log(0.2))
        if step % 250 == 0 or step == a.steps - 1:
            print(f"step {step + 1}/{a.steps} loss {float(loss):.4f} splats in box {len(params['means'])} "
                  f"gpu {torch.cuda.max_memory_allocated() / 2**30:.2f} GB {time.time() - started:.0f}s", flush=True)

    result = {k: torch.cat([frozen[k], params[k].detach()]) for k in params}
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise SystemExit("optimisation diverged; nothing written")
    after, after_images = score(result, check, degree, perceptual)
    if pose_opt:
        with torch.no_grad():
            for i, v in enumerate(train):
                v["V"] = se3_exp(poses[i:i + 1])[0] @ v["V"]
    probe_after = score(result, probe, degree, perceptual)[0]
    verdict = decide(before, after)
    mean = lambda rows: {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("lpips", "psnr", "share")}
    report = {"splat": str(a.splat), "box": a.box, "train_photos": len(train), "check_photos": len(check),
              "splats_in_box": [int(inside.sum()), len(params["means"])], "steps": a.steps,
              "seconds": round(time.time() - started, 1), "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
              "before": mean(before), "after": mean(after), "verdict": verdict,
              "train_probe": {"before": mean(probe_before), "after": mean(probe_after)},
              "settings": {k: str(v) for k, v in vars(a).items()},
              "per_view": [{"name": b["name"], "before": b, "after": x} for b, x in zip(before, after)]}
    (a.out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    tiles = []
    for v, b, x in list(zip(check, before_images, after_images))[:6]:        # closest check photos first
        row = Image.fromarray(np.concatenate([v["gt"].numpy(), b, x], 1))
        tiles.append(row.resize((1500, max(1, round(row.height * 1500 / row.width)))))
    sheet = Image.new("RGB", (1500, sum(t.height for t in tiles)))
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y))
        y += t.height
    sheet.save(a.out / "compare.jpg", quality=92)
    if verdict["accept"]:
        save_ply(a.out / "repaired.ply", result)
    print(json.dumps({k: report[k] for k in ("splats_in_box", "before", "after", "train_probe", "verdict", "seconds")}),
          flush=True)


if __name__ == "__main__":
    main()
