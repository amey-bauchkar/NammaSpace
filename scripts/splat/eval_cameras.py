"""Render held-out cameras from a splat (.ply or .spz) and score them against their photos (splat env).

    tools/splat-env/Scripts/python.exe scripts/splat/eval_cameras.py SPLAT --model <colmap text> --images <dir> --out <dir>
        [--pose-steps 100] [--transform T.json] [--save-every 1]

--model: cameras.txt / images.txt of the views to score (points3D.txt may be empty), in the splat's frame.
--transform: 4x4 JSON "splat point -> camera frame", for splats stored in another frame (e.g. an older model).
Scores per view, as rendered and after a per-photo colour gain/offset fit: PSNR, SSIM, LPIPS (AlexNet). sharpness is the
render's mean gradient over the photo's, both at half size (so sensor noise does not count as detail): below 1 = blurrier.
holes is the share of pixels the splat does not cover. --pose-steps also scores after fitting only that camera's pose
(splat frozen): it removes registration error, so report it beside the unfitted numbers, never instead of them.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from render_development import load_parameters, parameters_from_fields  # noqa: E402
from train_splat import colour_fit, psnr_of, read_model, render, se3_exp, ssim  # noqa: E402


def load_splat(path, device):
    if str(path).endswith(".spz"):
        from namma.studio.splat_spz import read_spz
        fields = read_spz(path)
        return parameters_from_fields(fields, fields.keys(), device)
    return load_parameters(path, device)


def exposure(out, gt):
    """Per-channel least-squares gain and offset from a render to a photo (the fit train_splat.colour_fit applies)."""
    o, g = out.reshape(-1, 3), gt.reshape(-1, 3)
    mo, mg = o.mean(0), g.mean(0)
    gain = ((o - mo) * (g - mg)).mean(0) / (o - mo).pow(2).mean(0).clamp_min(1e-8)
    return gain, mg - gain * mo


def sharpness(img):
    g = Fn.avg_pool2d(img.mean(-1, keepdim=True).permute(0, 3, 1, 2), 2)
    return float((g[..., 1:, :] - g[..., :-1, :]).abs().mean() + (g[..., :, 1:] - g[..., :, :-1]).abs().mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splat")
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pose-steps", type=int, default=0)
    ap.add_argument("--transform", type=Path)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--sh-degree", type=int, default=3)
    a = ap.parse_args(argv)
    import lpips
    dev = "cuda"
    perceptual = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    for p in perceptual.parameters():
        p.requires_grad_(False)
    params = load_splat(a.splat, dev)
    degree = min(a.sh_degree, int(round((params["shN"].shape[1] + 1) ** 0.5)) - 1)
    params["shN"] = params["shN"][:, : (degree + 1) ** 2 - 1]
    cams, imgs, _, _ = read_model(a.model)
    S = np.array(json.loads(a.transform.read_text()), np.float64) if a.transform else np.eye(4)
    scale = float(np.cbrt(np.linalg.det(S[:3, :3])))
    a.out.mkdir(parents=True, exist_ok=True)

    def score(out, gt):
        o = out.clamp(0, 1)
        x, y = o.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)
        return {"psnr": psnr_of(o, gt), "ssim": float(ssim(x, y)),
                "lpips": float(perceptual(x * 2 - 1, y * 2 - 1))}

    rows = []
    for index, im in enumerate(sorted(imgs, key=lambda r: r["name"])):
        photo = Path(a.images) / im["name"]
        if not photo.exists():
            continue
        w, h, fx, fy, cx, cy = cams[im["cam"]]
        gt = torch.from_numpy(np.asarray(Image.open(photo).convert("RGB"))).to(dev).float()[None] / 255.0
        H, W = gt.shape[1:3]
        K = torch.tensor([[fx * W / w, 0, cx * W / w], [0, fy * H / h, cy * H / h], [0, 0, 1]], dtype=torch.float32,
                         device=dev)
        V = np.eye(4)
        V[:3, :3], V[:3, 3] = im["R"], im["t"]
        V = V @ S                                  # splat frame -> camera
        V[:3] /= scale                             # X/s projects like X: a rigid view of the unscaled splat
        V = torch.tensor(V, dtype=torch.float32, device=dev)
        with torch.no_grad():
            out, alpha, _ = render(params, V, K, W, H, degree)
            out = out[..., :3].clamp(0, 1)
        row = {"name": im["name"], **score(out, gt)}
        with torch.no_grad():
            row.update({f"{k}_cf": v for k, v in score(colour_fit(out, gt), gt).items()})
            row["sharpness"] = sharpness(out) / max(sharpness(gt), 1e-9)
            row["holes"] = float((alpha < 0.5).float().mean())
        if a.pose_steps:
            d = torch.zeros(1, 6, device=dev, requires_grad=True)
            opt = torch.optim.Adam([d], lr=1e-3)
            for _ in range(a.pose_steps):
                o = render(params, se3_exp(d)[0] @ V, K, W, H, degree)[0][..., :3]
                with torch.no_grad():                   # gradients through lstsq can be NaN: fit exposure outside
                    gain, offset = exposure(o, gt)
                loss = (o * gain + offset - gt).abs().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                fitted = render(params, se3_exp(d)[0] @ V, K, W, H, degree)[0][..., :3].clamp(0, 1)
                row.update({f"{k}_pose": v for k, v in score(colour_fit(fitted, gt), gt).items()})
        rows.append(row)
        if a.save_every and index % a.save_every == 0:
            pair = torch.cat([gt[0], out[0]], 1)
            Image.fromarray((pair.cpu().numpy() * 255 + .5).astype(np.uint8)).save(
                a.out / f"{Path(im['name']).stem}.jpg", quality=92)
    if not rows:
        raise SystemExit("no views scored")
    mean = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0] if k != "name"}
    result = {"splat": str(a.splat), "splats": int(len(params["means"])), "views": len(rows), "mean": mean,
              "per_view": rows}
    (a.out / "metrics.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({"splats": result["splats"], "views": len(rows), **mean}))


if __name__ == "__main__":
    main()
