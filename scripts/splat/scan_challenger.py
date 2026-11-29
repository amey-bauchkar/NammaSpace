"""Private, development-only LiDAR appearance trial on an existing Studio SPZ.

Run with the existing splat Python environment. The only writable destination
is a fresh evidence directory outside the project. The shipped model remains
the comparator, including when its training used the development photos.
"""
import argparse
import gzip
import hashlib
import json
import struct
import subprocess
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from namma.capture import polycam_raw as pr
from namma.capture.polycam_report import find_raw_zip
from namma.core.jsonio import load_strict, sha256_file, write_json
from namma.evaluation.baseline import snapshot
from namma.evidence.splits import time_blocks
from namma.studio.splat_spz import MAGIC, SH_DIM


def read_model(path):
    with gzip.open(path, "rb") as f:
        header = f.read(16)
        magic, version, count, degree, bits, flags, reserved = struct.unpack("<IIIBBBB", header)
        if (magic, version, reserved) != (MAGIC, 2, 0) or degree not in SH_DIM or not 0 < count <= 5_000_000:
            raise ValueError("Unsupported SPZ header or development budget exceeded")
        stride = 19 + SH_DIM[degree] * 3
        body = bytearray(f.read(count * stride + 1))
        if len(body) != count * stride:
            raise ValueError("SPZ payload size mismatch")
    fields = {}
    offset = 0
    for key, width in (("position", 9), ("alpha", 1), ("color", 3), ("scale", 3),
                       ("rotation", 3), ("sh", SH_DIM[degree] * 3)):
        size = count * width
        fields[key] = np.frombuffer(body, np.uint8, size, offset).reshape(count, width)
        offset += size
    raw = fields["position"].reshape(count, 3, 3)
    pos = raw[:, :, 2].view(np.int8).astype(np.int32) << 16
    pos |= raw[:, :, 1].astype(np.int32) << 8
    pos |= raw[:, :, 0]
    return header, body, fields, pos.astype(np.float32) * (2.0 ** -bits)


def sample_blocks(ids, stride=24):
    # Interleaved contiguous development blocks cover the trajectory. The
    # final time block is excluded before either set reaches this function.
    fit, dev = [], []
    for start in range(0, len(ids), stride):
        block = ids[start:start + stride]
        if len(block) < 8:
            continue
        if start // stride % 4 == 2:
            dev.append(block[len(block) // 2])
        else:
            fit.extend(block[3:-3:4])
    if len(dev) < 3 or not fit:
        raise ValueError("Insufficient trajectory coverage for a development trial")
    return fit, dev


def neighbour_check(ex, fit):
    """Measure training-view depth consistency on neighbouring sampled poses."""
    total = agreeing = usable = 0
    for left, right in zip(fit, fit[1:]):
        d, c = ex.raw_depth(left)
        p, _ = pr.backproject(d, pr.scaled_K(ex.raw_intrinsics(left), d.shape), ex.raw_pose(left),
                              mask=(c == 2) & (d < 4), stride=6)
        depth, confidence = ex.raw_depth(right)
        uv, z = pr.project(p, pr.scaled_K(ex.raw_intrinsics(right), depth.shape), ex.raw_pose(right))
        h, w = depth.shape
        valid = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w-1) & (uv[:, 1] >= 0) & (uv[:, 1] < h-1)
        u, v = np.rint(uv[valid]).astype(int).T
        target = depth[v, u]
        use = np.isfinite(target) & (confidence[v, u] == 2) & (target < 4)
        if use.sum() >= 32:
            usable += 1
            total += int(use.sum())
            agreeing += int((np.abs(target[use] - z[valid][use]) <= .05 * target[use]).sum())
    return {"pairs": usable, "pixels": total, "within_5pct": agreeing / total if total else None}


def revisit_groups(poses):
    """Group overlapping development viewpoints transitively for paired uncertainty."""
    groups = list(range(len(poses)))
    for i, a in enumerate(poses):
        for j, b in enumerate(poses[:i]):
            if np.linalg.norm(a[:3, 3]-b[:3, 3]) <= 1.0 and np.dot(a[:3, 2], b[:3, 2]) >= .7:
                old, new = groups[i], groups[j]
                groups = [new if g == old else g for g in groups]
    return groups


def development_gate(baseline, candidate, coverage, groups=None):
    if len(baseline) != len(candidate):
        raise ValueError("Unpaired development scores")
    delta = np.subtract(candidate, baseline)
    if not len(delta) or len(coverage) != len(delta) or not np.isfinite(delta).all():
        raise ValueError("Missing paired development evidence")
    if not np.isfinite(coverage).all() or min(coverage) < .25:
        return "reject: insufficient coverage"
    groups = np.asarray(groups if groups is not None else np.arange(len(delta)))
    if groups.shape != delta.shape:
        raise ValueError("Development group count mismatch")
    group_means = np.array([delta[groups == g].mean() for g in np.unique(groups)])
    if len(group_means) < 3:
        return "reject: insufficient distinct viewpoint groups"
    rng = np.random.default_rng(0)
    lower = np.quantile(rng.choice(group_means, (2000, len(group_means))).mean(axis=1), .05)
    if lower < .10 or delta.min() < -.25 or np.count_nonzero(delta > 0) <= len(delta)/2:
        return "reject: development improvement gate failed"
    return "retain privately for independent validation"


def propose(ex, ids, positions, fields, camera_to_splat):
    broad = np.flatnonzero((fields["scale"].max(axis=1) >= 142) & (fields["alpha"][:, 0] >= 32))
    points = positions[broad]
    hit = np.zeros(len(points), np.int32)
    free = np.zeros_like(hit)
    blocks = np.zeros_like(hit)
    last = np.full_like(hit, -1)
    coverage = []
    for i, k in enumerate(ids):
        depth, confidence = ex.raw_depth(k)
        reliable = (confidence == 2) & np.isfinite(depth) & (depth > 0)
        coverage.append(float(reliable.mean()))
        intr = ex.raw_intrinsics(k)
        if ex.raw_photo(k).shape[:2] != (intr["height"], intr["width"]):
            raise ValueError("Photo orientation or calibration dimensions disagree")
        uv, z = pr.project(points, pr.scaled_K(intr, depth.shape), camera_to_splat @ ex.raw_pose(k))
        h, w = depth.shape
        j = np.flatnonzero((z > .25) & (z < 4) & (uv[:, 0] >= 0) & (uv[:, 0] < w-1)
                           & (uv[:, 1] >= 0) & (uv[:, 1] < h-1))
        u, v = np.rint(uv[j]).astype(int).T
        good = reliable[v, u]
        gap = depth[v[good], u[good]] - z[j[good]]
        j = j[good]
        hit[j[np.abs(gap) < .12]] += 1
        unsupported = j[gap > .35]
        free[unsupported] += 1
        block = i // 6
        fresh = unsupported[last[unsupported] != block]
        blocks[fresh] += 1
        last[fresh] = block
    eligible = np.flatnonzero((free >= 5) & (blocks >= 3) & (hit == 0))
    rank = np.argsort(-free[eligible], kind="stable")
    return broad[eligible[rank[:128]]], {"broad_splats": len(broad), "eligible": len(eligible),
        "fit_views": len(ids), "median_high_confidence_depth_fraction": float(np.median(coverage))}


def render_scores(ex, ids, fields, positions, transform, header, collect=None, coverage=None, metrics=None):
    import torch
    from gsplat import rasterization
    from PIL import Image

    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda")

    degree, _, flags = header[12:15]
    xyz = gpu(fields["rotation"]) / 127.5 - 1
    quat = torch.cat([(1 - xyz.square().sum(1, keepdim=True)).clamp_min(0).sqrt(), xyz], dim=1)
    means = gpu(positions)
    scale = (gpu(fields["scale"]) / 16 - 10).exp()
    alpha = gpu(fields["alpha"][:, 0]) / 255
    colors = torch.empty((len(positions), (degree+1)**2, 3), device="cuda")
    colors[:, 0] = (gpu(fields["color"]) / 255 - .5) / .15
    if degree:
        colors[:, 1:] = (gpu(fields["sh"].reshape(len(positions), -1, 3)) - 128) / 128
    scores = []
    for k in ids:
        intr = ex.raw_intrinsics(k)
        w, h = intr["width"] // 2, intr["height"] // 2
        gt = np.asarray(Image.fromarray(ex.raw_photo(k)).resize((w, h), Image.Resampling.BOX))
        view = np.linalg.inv(pr.opencv_c2w(transform @ ex.raw_pose(k)))
        image, opacity, _ = rasterization(means, quat, scale, alpha, colors, gpu(view)[None],
            gpu(pr.scaled_K(intr, (h, w)))[None], w, h, sh_degree=degree, packed=True,
            rasterize_mode="antialiased" if flags & 1 else "classic", render_mode="RGB+ED" if metrics is not None else "RGB")
        rgb = image[0, :, :, :3].clamp(0, 1)
        residual = gpu(gt.copy()) / 255 - rgb
        mse = residual.square().mean().item()
        fraction = float(opacity.mean().item())
        if not np.isfinite([mse, fraction]).all():
            raise ValueError("Nonfinite render")
        if coverage is not None:
            coverage.append(fraction)
        elif fraction < .25:
            raise ValueError(f"Shipped splat mean opacity {fraction:.3f} below 0.25 at frame {k}. Verify camera alignment and capture coverage.")
        scores.append(float(-10*np.log10(max(mse, 1e-10))))
        if collect:
            collect(k, residual.cpu().numpy())
        if metrics is not None:
            depth, confidence = ex.raw_depth(k)
            measured = (confidence == 2) & np.isfinite(depth) & (depth > .25) & (depth < 4)
            reduced = torch.nn.functional.interpolate(image[..., 3].unsqueeze(1), size=depth.shape, mode="area")
            observed = reduced[0,0].cpu().numpy()
            # Every model is judged on the same sensor pixels, including holes.
            gaps = depth[measured] - observed[measured]
            if len(gaps) < 32 or not np.isfinite(gaps).all():
                raise ValueError("Insufficient comparable measured surface depth")
            tiles = [float(-10*np.log10(max(1e-10, tile.square().mean().item())))
                     for row in torch.tensor_split(residual, 4, dim=0) for tile in torch.tensor_split(row, 4, dim=1)]
            metrics.append({"tile_psnr_db": tiles, "sensor_pixels": len(gaps),
                            "within_5pct": float(np.mean(np.abs(gaps) <= .05*depth[measured])),
                            "foreground_disagreement": float(np.mean(gaps > .35))})
    return scores


def surface_gate(baseline, candidate):
    if not baseline or len(baseline) != len(candidate):
        return "reject: incomplete surface comparison"
    for a, b in zip(baseline, candidate):
        if a["sensor_pixels"] != b["sensor_pixels"] or a["sensor_pixels"] < 32:
            return "reject: inconsistent sensor mask"
        if np.min(np.subtract(b["tile_psnr_db"], a["tile_psnr_db"])) < -.75:
            return "reject: local image regression"
        if a["within_5pct"] - b["within_5pct"] > .03 or b["foreground_disagreement"] - a["foreground_disagreement"] > .02:
            return "reject: measured-depth regression"
    return "pass"


def fit_detail(ex, fit, fields, pos, transform, header):
    """Locate a recurrent RGB residual on measured surfaces and fit bounded SH0 corrections."""
    from collections import defaultdict
    cells = defaultdict(list)
    views = []

    def collect(k, residual):
        depth, confidence = ex.raw_depth(k)
        pose = transform @ ex.raw_pose(k)
        intr = ex.raw_intrinsics(k)
        reliable = (confidence == 2) & (depth < 4)
        points, uv = pr.backproject(depth, pr.scaled_K(intr, depth.shape), pose, mask=reliable, stride=3)
        h, w = residual.shape[:2]
        u, v = (uv * [w/depth.shape[1], h/depth.shape[0]]).astype(int).T
        errors = np.abs(residual[v, u]).mean(axis=1)
        bins, group = np.unique(np.floor(points).astype(int), axis=0, return_inverse=True)
        for j, cell in enumerate(bins):
            local = errors[group == j]
            if len(local) >= 12:
                cells[tuple(cell)].append(float(local.mean()))
        views.append((pose, intr, depth, reliable, residual))

    render_scores(ex, fit, fields, pos, transform, header, collect)
    eligible = [c for c in cells if len(cells[c]) >= 4]
    if not eligible:
        return {"detail_rows": 0, "supported_cells": 0}
    cell = np.array(max(eligible, key=lambda c: np.median(cells[c])))
    rows = np.flatnonzero(np.all((pos >= cell) & (pos < cell+1), axis=1))
    pts = pos[rows]
    sums = np.zeros((len(rows), 3))
    votes = np.zeros((len(rows), 3))
    counts = np.zeros(len(rows), int)
    for pose, intr, depth, reliable, residual in views:
        h, w = depth.shape
        uv, z = pr.project(pts, pr.scaled_K(intr, depth.shape), pose)
        j = np.flatnonzero((z > .25) & (uv[:, 0] >= 0) & (uv[:, 0] < w-1) &
                           (uv[:, 1] >= 0) & (uv[:, 1] < h-1))
        u, v = np.rint(uv[j]).astype(int).T
        j = j[reliable[v, u] & (np.abs(depth[v, u]-z[j]) < .05)]
        u, v = (uv[j] * [residual.shape[1]/w, residual.shape[0]/h]).astype(int).T
        error = residual[v, u]
        sums[j] += error
        votes[j] += np.sign(error)
        counts[j] += 1
    support = counts[:, None]
    # Convert bounded RGB correction into quantized SH0. Require consistent
    # signs in multiple training observations independently on each channel.
    correction = .5 * sums / np.maximum(1, support)
    steps = np.rint(np.clip(correction, -.04, .04) * (.15*255/.28209479))
    steps[(support < 3) | (np.abs(votes) < .75*support)] = 0
    old = fields["color"][rows]
    updated = np.clip(old.astype(int)+steps, 0, 255).astype(np.uint8)
    fields["color"][rows] = updated
    return {"detail_rows": int(np.any(old != updated, axis=1).sum()), "supported_cells": len(eligible),
            "cell_minimum": cell.tolist(), "cell_fit_views": len(cells[tuple(cell)])}


def train_pilot(ex, fit, out, high_quality, key, checkpoint_dir):
    from namma.studio.splat_lidar import _write_cameras_images, _write_points, lidar_cloud, write_depth_maps
    from namma.studio.splat_spz import ply_to_spz
    images, model, depth = (out/name for name in ("images", "model", "depth"))
    images.mkdir()
    poses, cameras, names = {}, {}, {}
    for i, k in enumerate(fit, 1):
        name = f"{k}.jpg"
        (images/name).write_bytes(ex.raw_photo_bytes(k))
        intr = ex.raw_intrinsics(k)
        cameras[i] = tuple(intr[x] for x in ("width", "height", "fx", "fy", "cx", "cy"))
        poses[k] = ex.raw_pose(k)
        names[name] = (i, poses[k])
    _write_cameras_images(model, cameras, names, list(names))
    seed_ids = fit[::max(1, int(np.ceil(len(fit)/210)))]
    points, colors = lidar_cloud(ex, poses, seed_ids, raw=True, max_points=350_000 if high_quality else 120_000)
    _write_points(model, points, colors)
    write_depth_maps(ex, fit, depth, raw=True)
    ply = out/"pilot.ply"
    args = [sys.executable, "-u", str(ROOT/"scripts/splat/train_splat.py"), "--model", str(model),
            "--images", str(images), "--depth-dir", str(depth), "--out", str(ply),
            "--iters", "24000" if high_quality else "1200", "--seed", "0",
            "--cap", "800000" if high_quality else "200000", "--depth-weight", "1",
            "--reg-visible", "--full-res-crops", "--max-side", "768" if high_quality else "640",
            "--crop-size", "640" if high_quality else "512"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    first = ex.raw_intrinsics(fit[0])
    cache_bytes = len(fit) * first["width"] * first["height"] * 3
    if shutil.disk_usage(out).free < cache_bytes + 3 * 1024**3:
        args.append("--decode-crops-on-demand")
    args.extend(["--training-checkpoint", str(checkpoint_dir/(key+".pt")), "--checkpoint-key", key])
    write_json(out/"pilot_config.json", {"args": args[2:], "depth_source": "measured high-confidence LiDAR"})
    for attempt, log_name in enumerate(("training.log", "training-low-memory.log")):
        with (out/log_name).open("w", encoding="utf-8") as log:
            completed = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=10800 if high_quality else 1800)
        if completed.returncode == 0:
            break
        if attempt or "out of memory" not in (out/log_name).read_text(encoding="utf-8", errors="replace").lower():
            completed.check_returncode()
        for key, value in (("--cap", "400000" if high_quality else "125000"), ("--max-side", "448"), ("--crop-size", "320")):
            args[args.index(key) + 1] = value
        fallback = args[args.index("--checkpoint-key")+1] + "-low-memory"
        args[args.index("--training-checkpoint")+1] = str(checkpoint_dir/(fallback+".pt"))
        args[args.index("--checkpoint-key")+1] = fallback
        write_json(out/"pilot_retry_config.json", {"args": args[2:], "reason": "GPU out of memory"})
    spz = out/"pilot.spz"
    ply_to_spz(ply, spz)
    return spz


def pilot_key(report, training_ids, high_quality):
    files = [Path(__file__), ROOT/"scripts/splat/train_splat.py", ROOT/"scripts/splat/splat_crops.py",
             ROOT/"src/namma/studio/splat_spz.py", ROOT/"src/namma/studio/splat_lidar.py",
             ROOT/"src/namma/capture/polycam_raw.py", ROOT/"src/namma/capture/polycam_poses.py",
             ROOT/"scripts/splat/training_checkpoint.py"]
    import torch
    from importlib.metadata import version
    payload = [report["capture_sha256"], report["baseline"]["package_sha256"], training_ids, high_quality,
               torch.__version__, version("gsplat"), torch.cuda.get_device_name(), [sha256_file(p) for p in files]]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def run(project, run_id, out, train=False, resume_from=None, high_quality=False, checkpoint_dir=None, audit_only=False):
    run_dir = project / "runs" / run_id
    baseline = snapshot(run_dir)
    if baseline["integrity_problems"]:
        raise ValueError(str(baseline["integrity_problems"]))
    archive = find_raw_zip(project)
    scene = run_dir / "90_package"
    pkg = load_strict(scene / "scene_package.json")
    splat = pkg["appearance"]["splat"]
    source = (scene / splat["path"]).resolve()
    if not source.is_relative_to(scene.resolve()) or sha256_file(source) != splat["sha256"]:
        raise ValueError("Unexpected packaged splat")
    meta = load_strict(run_dir / "60_texture/splat.json")
    if meta.get("poses") != "Polycam LiDAR scan, arkit poses":
        raise ValueError("Camera source has no verified mapping for this trial")
    header, body, fields, pos = read_model(source)
    if len(pos) != splat["splats"]:
        raise ValueError("SPZ count disagrees with the active manifest")
    originals = project/"capture"/"originals"
    inputs = {p.name: sha256_file(p) for p in originals.iterdir() if p.is_file()}
    with pr.PolycamExport(archive) as ex:
        if ex.corrected:
            raise ValueError("Raw-to-corrected camera registration is required for this archive")
        split = time_blocks(ex.ids, ex.incomplete)
        fit, dev = sample_blocks(split["train"])
        dev.extend(split["dev"][12::24])
        groups = revisit_groups([ex.raw_pose(k) for k in dev])
        mesh_from_camera = pr.glb_from_camera(pr.load_sidecars(project / "capture/originals").get("mesh_info"))
        model_from_mesh = np.array(pkg["appearance"]["to_model"]["matrix_row_major"]).reshape(4, 4)
        model_from_splat = np.array(splat["to_model"]["matrix_row_major"]).reshape(4, 4)
        transform = np.linalg.solve(model_from_splat, model_from_mesh @ mesh_from_camera)
        if not (np.allclose(transform[:3,:3].T @ transform[:3,:3], np.eye(3), atol=.001)
                and np.isclose(np.linalg.det(transform[:3,:3]), 1, atol=.001)
                and np.isfinite(transform).all() and np.allclose(transform[3], [0,0,0,1])):
            raise ValueError("Unsupported nonrigid camera mapping")
        report = {"baseline": baseline, "capture_sha256": inputs[archive.name], "input_hashes": inputs,
                  "code_sha256": sha256_file(Path(__file__)), "neighbour_depth": neighbour_check(ex, fit),
                  "development_gate": {"lower_95pct_group_bootstrap_gain_db": .10, "maximum_single_view_loss_db": .25,
                                       "minimum_opacity": .25, "require_majority_improved": True},
                  "development_groups": groups,
                  "surface_thresholds": {"maximum_tile_loss_db": .75, "maximum_depth_agreement_loss": .03,
                                         "maximum_foreground_disagreement_increase": .02},
                  "complete_frames": len(ex.ids), "incomplete_frames": len(ex.incomplete),
                  "withheld_frames_unopened": len(split["final_test"]), "development_ids": dev,
                  "fit_ids": fit, "camera_to_splat": transform.tolist(), "candidate_limit": 1,
                  "promotion": "disabled; source observations already informed the shipped model"}
        write_json(out/"inventory.json", report)
        if report["neighbour_depth"]["within_5pct"] is None:
            raise ValueError("No comparable high-confidence neighbouring depth measurements")
        if audit_only:
            return
        selected, stats = propose(ex, fit, pos, fields, transform)
        report["proposal"] = stats
        base_metrics = []
        report["baseline_psnr_db"] = render_scores(ex, dev, fields, pos, transform, header, metrics=base_metrics)
        report["baseline_surface_metrics"] = base_metrics
        report["detail"] = fit_detail(ex, fit, fields, pos, transform, header)
        if len(selected) or report["detail"]["detail_rows"]:
            fields["scale"][selected] = np.maximum(fields["scale"][selected].astype(int)-4, 0)
            candidate = out/"development.spz"
            with gzip.GzipFile(str(candidate), "wb", compresslevel=4, mtime=0) as f:
                f.write(header)
                f.write(body)
            repacked, _, cand_fields, cand_pos = read_model(candidate)
            report["candidate_sha256"] = sha256_file(candidate)
            coverage, metrics = [], []
            report["candidate_psnr_db"] = render_scores(ex, dev, cand_fields, cand_pos, transform, repacked, coverage=coverage, metrics=metrics)
            report["regional_decision"] = development_gate(report["baseline_psnr_db"], report["candidate_psnr_db"], coverage, groups)
            report["regional_surface_decision"] = surface_gate(base_metrics, metrics)
            report["regional_surface_metrics"] = metrics
            delta = np.subtract(report["candidate_psnr_db"], report["baseline_psnr_db"])
            report["mean_delta_db"] = float(delta.mean())
            report["worst_delta_db"] = float(delta.min())
        report["narrowed_rows"] = len(selected)
        if train:
            pool = split["train"]
            training_ids = [k for i,k in enumerate(pool) if i//24 % 4 != 2 and 3 <= i%24 < 21] if high_quality else fit
            key = pilot_key(report, training_ids, high_quality)
            report["training_profile"] = "24000-step full-resolution crops" if high_quality else "1200-step pilot"
            report["training_views"] = len(training_ids)
            write_json(out/"regional_result.json", report)
            if resume_from is None:
                pilot = train_pilot(ex, training_ids, out, high_quality, key, checkpoint_dir or out/"checkpoints")
            else:
                receipt = load_strict(resume_from/"pilot_receipt.json")
                previous = resume_from/"pilot.spz"
                if receipt != {"key": key, "sha256": sha256_file(previous)}:
                    raise ValueError("Training checkpoint or input fingerprint mismatch")
                pilot = out/"pilot.spz"
                shutil.copyfile(previous, pilot)
            write_json(out/"pilot_receipt.json", {"key": key, "sha256": sha256_file(pilot)})
            pilot_header, _, pilot_fields, pilot_pos = read_model(pilot)
            coverage, metrics = [], []
            scores = render_scores(ex, dev, pilot_fields, pilot_pos, np.eye(4), pilot_header, coverage=coverage, metrics=metrics)
            report["pilot"] = {"sha256": sha256_file(pilot), "splats": len(pilot_pos), "psnr_db": scores,
                               "surface_decision": surface_gate(base_metrics, metrics), "surface_metrics": metrics,
                               "development_decision": development_gate(report["baseline_psnr_db"], scores, coverage, groups),
                               "views_below_minimum_coverage": sum(x < .25 for x in coverage),
                               "mean_delta_db": float(np.mean(np.subtract(scores, report["baseline_psnr_db"])))}
        report["decision"] = "retain existing walkthrough"
        if snapshot(run_dir) != baseline or inputs != {p.name: sha256_file(p) for p in originals.iterdir() if p.is_file()}:
            raise RuntimeError("Source run changed during evaluation")
        write_json(out/"result.json", report)
        print(json.dumps({k: report[k] for k in ("complete_frames", "proposal", "narrowed_rows", "decision")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("run_id")
    parser.add_argument("out", type=Path)
    parser.add_argument("--train", action="store_true", help="also train and score a fresh bounded GPU challenger")
    parser.add_argument("--high-quality", action="store_true", help="use the 24000-step reconstruction profile")
    parser.add_argument("--resume-from", type=Path, help="private pilot checkpoint from a compatible earlier attempt")
    parser.add_argument("--checkpoint-dir", type=Path, help="private reusable training checkpoints")
    parser.add_argument("--audit-only", action="store_true", help="stop after the private read-only eligibility audit")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.out.resolve().is_relative_to(args.project.resolve()):
        parser.error("Expected a run ID and a private output outside the project")
    if args.checkpoint_dir and args.checkpoint_dir.resolve().is_relative_to(args.project.resolve()):
        parser.error("Choose a private checkpoint directory outside the project")
    if args.audit_only and (args.train or args.high_quality or args.resume_from):
        parser.error("Choose an audit or a training run")
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        run(args.project, args.run_id, args.out, args.train or args.high_quality or bool(args.resume_from),
            args.resume_from, args.high_quality, args.checkpoint_dir, args.audit_only)
    except Exception as exc:
        write_json(args.out/"failure.json", {"error": str(exc), "decision": "retain existing walkthrough"})
        raise
