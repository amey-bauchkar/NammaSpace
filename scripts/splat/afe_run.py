"""Adaptive Fidelity Engine, end to end: find defective regions of a trained splat, repair each one from the real photos,
keep a repair only if held-out photos agree, otherwise roll it back.

    tools/splat-env/Scripts/python.exe scripts/splat/afe_run.py room.ply --train DIR --check DIR --out DIR

  detect     render a spread of TRAINING photos (camera + exposure fitted to the splat), perceptual error (LPIPS,
             half resolution so sensor noise does not count) where the splat is opaque, back-projected through the
             rendered depth into 25 cm cells
  localise   a cell is defective only if at least --min-views photos flag it and at least half of the photos that see
             it do (false alarms cost a repair run each); neighbouring cells -> regions, tiled to at most 2 m
  observe    repair_region.py declines a region with fewer than 20 training or 8 check photos that show it
  repair     repair_region.py: only the region's splats are retrained (frozen context, LiDAR start points)
  verify     its gate on --check photos (never trained on, not used for detection) + here: every splat outside
             the region byte-identical to the input
  accept / roll back, one region at a time on the current best model; ledger.json records every decision

--check photos must be held out from training. Detection never reads them, so they also judge the repairs fairly.
DIR holds personal capture data: keep it out of version control.
"""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

CELL = 0.25


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def detect(splat, train, *, every, min_views, threshold, pose_steps, log):
    """Cells (25 cm) where the splat is consistently unlike the photos, with per-cell view counts."""
    import torch
    import torch.nn.functional as Fn
    import lpips
    import repair_region as rr
    from train_splat import read_model
    dev = rr.DEV
    perceptual = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(dev).eval()
    params = rr.load_parameters(splat, dev)
    degree = int(round((params["shN"].shape[1] + 1) ** 0.5)) - 1
    cams, imgs, _, _ = read_model(train / "model")
    imgs = sorted(imgs, key=lambda im: im["name"])[::every]
    maps = []
    for im in imgs:
        w, h, fx, fy, cx, cy = cams[im["cam"]]
        V = np.eye(4, dtype=np.float32)
        V[:3, :3], V[:3, 3] = im["R"], im["t"]
        view = {"name": im["name"], "photo": train / "images" / im["name"], "depth": None, "window": (0, 0, w, h),
                "size": (w, h), "K": torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=dev),
                "V": torch.from_numpy(V).to(dev)}
        rr.fit_camera(params, view, degree, pose_steps)
        with torch.no_grad():
            out, alpha, _ = rr.render(params, view["V"], view["K"], w, h, degree, "RGB+ED")
            rgb = (out[..., :3] * view["gain"] + view["offset"]).clamp(0, 1)
            gt = view["gt"].to(dev).float()[None] / 255.0
            half = lambda x: Fn.avg_pool2d(x.permute(0, 3, 1, 2), 2)
            m = perceptual(half(rgb) * 2 - 1, half(gt) * 2 - 1)[0, 0]
            depth = out[0, ::2, ::2, 3]
            opaque = alpha[0, ::2, ::2, 0] > 0.9
        maps.append((view, m.cpu().numpy(), depth.cpu().numpy(), opaque.cpu().numpy()))
    values = np.concatenate([m[o].ravel() for _, m, _, o in maps])
    cut = max(threshold, float(np.percentile(values, 85)))
    log(f"detection: {len(maps)} training photos, LPIPS cell threshold {cut:.3f}")
    seen, flagged, weight = {}, {}, {}
    for view, m, depth, opaque in maps:
        K = view["K"].cpu().numpy() / np.array([[2], [2], [1]])
        T = np.linalg.inv(view["V"].cpu().numpy())                       # camera -> world
        ys, xs = np.nonzero(opaque & (depth > 0.1))
        z = depth[ys, xs]
        cam = np.c_[(xs + 0.5 - K[0, 2]) / K[0, 0] * z, (ys + 0.5 - K[1, 2]) / K[1, 1] * z, z]
        cells = np.floor((cam @ T[:3, :3].T + T[:3, 3]) / CELL).astype(np.int64)
        bad = m[ys, xs] > cut
        keys, counts = np.unique(cells, axis=0, return_counts=True)
        for k, c in zip(map(tuple, keys), counts):
            if c >= 30:
                seen[k] = seen.get(k, 0) + 1
        keys, counts = np.unique(cells[bad], axis=0, return_counts=True)
        for k, c in zip(map(tuple, keys), counts):
            if c >= 30:
                flagged[k] = flagged.get(k, 0) + 1
                weight[k] = weight.get(k, 0) + int(c)
    photos = len(maps)
    del params, maps, perceptual
    torch.cuda.empty_cache()              # each repair loads its own copy of the splat on the same 8 GB card
    good = {k for k, n in flagged.items() if n >= min_views and n >= 0.5 * seen.get(k, n)}
    log(f"{len(seen)} cells seen, {len(flagged)} flagged at least once, {len(good)} consistently defective")
    return good, weight, {"photos": photos, "threshold": cut, "cells_seen": len(seen), "cells_defective": len(good)}


def regions(cells, weight, max_side=2.0, margin=0.1):
    """Connected defective cells -> boxes of at most max_side metres, heaviest first."""
    todo, out = set(cells), []
    while todo:
        stack, group = [todo.pop()], []
        while stack:
            c = stack.pop()
            group.append(c)
            for d in np.ndindex(3, 3, 3):
                n = (c[0] + d[0] - 1, c[1] + d[1] - 1, c[2] + d[2] - 1)
                if n in todo:
                    todo.remove(n)
                    stack.append(n)
        g = np.array(group)
        lo, hi = g.min(0) * CELL - margin, (g.max(0) + 1) * CELL + margin
        steps = np.maximum(1, np.ceil((hi - lo) / max_side).astype(int))
        for idx in np.ndindex(*steps):
            a = lo + np.array(idx) * (hi - lo) / steps
            b = a + (hi - lo) / steps
            inside = [tuple(c) for c in g if ((np.array(c) + 0.5) * CELL >= a).all() and ((np.array(c) + 0.5) * CELL <= b).all()]
            if len(inside) >= 2:
                out.append({"lower": a.round(3).tolist(), "upper": b.round(3).tolist(), "cells": len(inside),
                            "score": int(sum(weight[c] for c in inside))})
    return sorted(out, key=lambda r: -r["score"])


def outside_unchanged(before, after, box):
    """Every splat whose centre is outside the box must reappear unchanged, in order, at the start of the candidate."""
    from plyfile import PlyData
    a = PlyData.read(str(before))["vertex"].data
    b = PlyData.read(str(after))["vertex"].data
    xyz = np.c_[a["x"], a["y"], a["z"]]
    inside = ((xyz >= np.array(box[:3], np.float32)) & (xyz <= np.array(box[3:], np.float32))).all(1)
    names = [n for n in a.dtype.names if n in b.dtype.names]
    keep = a[~inside][names]
    return len(b) >= len(keep) and bool((b[:len(keep)][names] == keep).all())


def overlaps(a, b):
    return all(a["lower"][i] < b["upper"][i] and b["lower"][i] < a["upper"][i] for i in range(3))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splat", type=Path)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--check", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-regions", type=int, default=6)
    ap.add_argument("--detect-every", type=int, default=8, help="use every N-th training photo for detection")
    ap.add_argument("--min-views", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=0.30, help="lowest LPIPS that can count as defective")
    ap.add_argument("--pose-steps", type=int, default=30)
    ap.add_argument("--repair-args", default="--check-from-train 4", help="extra repair_region.py arguments, space "
                    "separated (default: also judge with every 4th training photo of a region, left out of its repair)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=False)
    log_file = open(a.out / "afe.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()
    started = time.time()
    cells, weight, stats = detect(a.splat, a.train, every=a.detect_every, min_views=a.min_views,
                                  threshold=a.threshold, pose_steps=a.pose_steps, log=log)
    found = regions(cells, weight)
    chosen = []
    for r in found:
        if len(chosen) < a.max_regions and not any(overlaps(r, c) for c in chosen):
            chosen.append(r)
    log(f"{len(found)} regions found, {len(chosen)} non-overlapping selected")
    ledger = {"input": str(a.splat), "input_sha256": sha(a.splat), "detection": stats, "regions": []}
    current = a.splat
    for i, r in enumerate(chosen):
        box = r["lower"] + r["upper"]
        trial = a.out / f"region{i:02d}"
        cmd = [sys.executable, "-u", "-W", "ignore", str(HERE / "repair_region.py"), str(current), "--train", str(a.train),
               "--check", str(a.check), "--box", *map(str, box), "--out", str(trial), *a.repair_args.split()]
        log(f"region {i}: box {box} ({r['cells']} cells)")
        p = subprocess.run(cmd, capture_output=True, text=True)
        (a.out / f"region{i:02d}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        entry = {**r, "box": box, "trial": trial.name}
        report = trial / "report.json"
        if p.returncode or not report.exists():
            reason = (p.stdout + p.stderr).strip().splitlines()[-1:] or ["failed"]
            entry.update(outcome="insufficient evidence" if "rescan" in reason[0] or "almost no" in reason[0]
                         else "method failure", reason=reason[0])
        else:
            rep = json.loads(report.read_text())
            entry.update(before=rep["before"], after=rep["after"], verdict=rep["verdict"],
                         splats_in_box=rep["splats_in_box"])
            candidate = trial / "repaired.ply"
            if rep["verdict"]["accept"] and candidate.exists():
                if outside_unchanged(current, candidate, box):
                    entry.update(outcome="accepted", candidate_sha256=sha(candidate))
                    current = candidate
                else:
                    entry.update(outcome="rolled back", reason="splats outside the region changed")
            else:
                entry.update(outcome="rolled back", reason="; ".join(rep["verdict"]["reasons"]))
        log(f"region {i}: {entry['outcome']}" + (f" ({entry.get('reason')})" if entry.get("reason") else ""))
        ledger["regions"].append(entry)
        (a.out / "ledger.json").write_text(json.dumps(ledger, indent=1), encoding="utf-8")
    shutil.copyfile(current, a.out / "afe.ply")
    ledger.update(output="afe.ply", output_sha256=sha(a.out / "afe.ply"), seconds=round(time.time() - started, 1),
                  accepted=sum(e["outcome"] == "accepted" for e in ledger["regions"]))
    (a.out / "ledger.json").write_text(json.dumps(ledger, indent=1), encoding="utf-8")
    log(f"done: {ledger['accepted']} of {len(chosen)} regions accepted, {ledger['seconds']:.0f}s")


if __name__ == "__main__":
    main()
