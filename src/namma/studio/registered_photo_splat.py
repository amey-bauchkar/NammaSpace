"""Replay an opted-in, registered Polycam RGB reconstruction from private, verified inputs."""
import hashlib
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from namma.capture import polycam_raw as pr
from namma.capture.polycam_report import find_raw_zip
from namma.core import timefmt
from namma.core.jsonio import load_strict, sha256_file, write_json
from namma.recon.colmap import read_images_txt
from namma.recon.runner import run_step
from namma.studio import mesh_import
from namma.studio.package import install_splat
from namma.studio.pipeline import RunContext
from namma.studio.splat_align import regional_discrepancy
from namma.studio.splat_baseline import MIN_WITHIN_5CM, SPLAT_PYTHON, TRAINER, SplatError
from namma.studio.splat_spz import ply_to_spz, read_spz


PROFILE = "polycam_registered_photos"
FILES = ("cameras.txt", "images.txt", "points3D.txt")
STEPS = 20_000
FLAGS = ["--iters", str(STEPS), "--checkpoint-every", "6000", "--max-side", "1024", "--cap", "760000",
         "--strategy", "budgeted", "--absgrad", "--grow-grad2d", ".0006", "--sh-degree", "2",
         "--means-lr-mult", ".45", "--max-splat-scale", ".14", "--app-reg", ".01", "--opacity-reg", "0",
         "--scale-reg", "0", "--appearance", "--sparse-cams", "--pose-opt", "--pose-lr", ".00005",
         "--reset-every", "6000", "--seed", "37"]


def _mesh(run):
    texture = run / "60_texture"
    original = texture / "lod0_unrepaired.glb"
    return original if original.is_file() else texture / "lod0.glb"


def _library(run):
    return run / "appearance_versions" / "evidence" / "registered-photo"


def _check_transform(value):
    transform = np.asarray(value, dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-5)):
        raise SplatError("The registered photo model requires a rigid transform into the mesh frame.")
    return transform


def _names(model):
    names = sorted(read_images_txt(model / "images.txt"))
    if len(names) < 3 or any(not re.fullmatch(r"[0-9]{1,20}\.jpg", n) for n in names):
        raise SplatError("The registered camera table must reference at least three Polycam keyframe JPEGs.")
    return names


def _check_files(bundle, manifest):
    for filename in FILES:
        if sha256_file(bundle / filename) != manifest["files"][filename]:
            raise SplatError(f"The private registered photo input changed: {filename}")


def create_bundle(project_dir, run_id, *, model, seeds, transform, seed_sources, photo_dir):
    """Seal inputs for a validated recipe and return its digest. The caller selects the digest per run."""
    project = Path(project_dir)
    run = project / "runs" / run_id
    archive = find_raw_zip(project)
    if archive is None:
        raise SplatError("The original Polycam photo archive is missing.")
    transform = _check_transform(transform)
    library = _library(run)
    library.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=library) as temporary:
        directory = Path(temporary) / "bundle"
        directory.mkdir()
        for filename in FILES:
            source = Path(seeds) if filename == "points3D.txt" else Path(model) / filename
            shutil.copyfile(source, directory / filename)
        hashes = {}
        with pr.PolycamExport(archive) as capture:
            for name in _names(directory):
                digest = sha256_file(Path(photo_dir) / name)
                if hashlib.sha256(capture.photo_bytes(name[:-4])).hexdigest() != digest:
                    raise SplatError(f"The registered training photo differs from the original archive: {name}")
                hashes[name] = digest
        manifest = {"version": 1, "run_id": run_id, "archive_sha256": sha256_file(archive),
                    "mesh_sha256": sha256_file(_mesh(run)), "photos": hashes,
                    "walkthrough_mesh_sha256": sha256_file(run / "60_texture" / "lod0.glb"),
                    "files": {name: sha256_file(directory / name) for name in FILES},
                    "T_mesh_from_splat": transform.tolist(), "seed_sources": seed_sources, "flags": FLAGS}
        write_json(directory / "recipe.json", manifest)
        digest = sha256_file(directory / "recipe.json")
        destination = library / digest
        try:
            directory.rename(destination)
        except OSError:
            # Another installer or an earlier attempt may already have sealed the identical inputs.
            if not destination.is_dir() or sha256_file(destination / "recipe.json") != digest:
                raise
            _check_files(destination, manifest)
    return digest


def _active(cancel_file):
    if cancel_file is not None and Path(cancel_file).exists():
        raise SplatError("Registered photo training was cancelled.")


def _prepare(run, archive, digest, images, cancel_file):
    _active(cancel_file)
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise SplatError("The selected registered photo recipe has an invalid digest.")
    bundle = _library(run) / digest
    path = bundle / "recipe.json"
    if not path.is_file() or sha256_file(path) != digest:
        raise SplatError("The selected registered photo recipe is missing or has changed.")
    manifest = load_strict(path)
    if manifest["version"] != 1 or manifest["run_id"] != run.name or manifest["flags"] != FLAGS:
        raise SplatError("The registered photo recipe does not match this run or trainer profile.")
    _check_transform(manifest["T_mesh_from_splat"])
    if archive is None or sha256_file(archive) != manifest["archive_sha256"]:
        raise SplatError("The original archive differs from the registered photo recipe.")
    if (sha256_file(_mesh(run)) != manifest["mesh_sha256"]
            or sha256_file(run / "60_texture" / "lod0.glb") != manifest["walkthrough_mesh_sha256"]):
        raise SplatError("The original mesh differs from the registered photo recipe.")
    _check_files(bundle, manifest)
    names = _names(bundle)
    if names != sorted(manifest["photos"]):
        raise SplatError("The camera table and registered photo inventory differ.")
    images.mkdir()
    with pr.PolycamExport(archive) as capture:
        for name in names:
            _active(cancel_file)
            data = capture.photo_bytes(name[:-4])
            if hashlib.sha256(data).hexdigest() != manifest["photos"][name]:
                raise SplatError(f"Original JPEG failed integrity verification: {name}")
            (images / name).write_bytes(data)
    return bundle, manifest


def placement_check(spz, mesh, transform):
    """Measure the fixed camera-derived placement. Do not refit the result to a different coordinate frame."""
    import open3d as o3d

    transform = _check_transform(transform)
    splat = read_spz(spz)
    xyz = np.column_stack([splat[key] for key in ("x", "y", "z")])
    if not np.isfinite(xyz).all() or not np.isfinite(splat["opacity"]).all():
        raise SplatError("The trained Gaussian model has non-finite parameters.")
    indices = np.flatnonzero(splat["opacity"] > 0)  # positive logit = alpha above 0.5
    if len(indices) < 5000:
        raise SplatError("The trained Gaussian model has too few solid splats to verify its placement.")
    solid = len(indices)
    indices = np.random.default_rng(314).choice(indices, min(solid, 100_000), replace=False)
    vertices, faces, _ = mesh_import.mesh_triangles(mesh, scanned_only=True)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    placed = (xyz[indices] @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
    distances = scene.compute_distance(o3d.core.Tensor(placed)).numpy()
    return {"solid_splats": solid, "used": len(indices), "median_m": float(np.median(distances)),
            "within_5cm": float((distances <= .05).mean()), "within_2cm": float((distances <= .02).mean()),
            "p90_m": float(np.percentile(distances, 90)), "regional_discrepancy": regional_discrepancy(placed, distances),
            "method": "Exact distance to scanned triangles at the registered camera transform"}


def run_registered(project, run_id, digest, *, timeout_s, progress, cancel_file=None):
    run = Path(project) / "runs" / run_id
    ctx = RunContext(project, run_id, load_strict(run / "config.json")["config"])
    base = run / "65_splat"
    base.mkdir(exist_ok=True)
    _active(cancel_file)
    work = Path(tempfile.mkdtemp(dir=base, prefix="registered-"))
    progress("Verifying registered cameras, seeds and source photographs", .01)
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        images = Path(temporary) / "images"
        bundle, recipe = _prepare(run, find_raw_zip(project), digest, images, cancel_file)
        ply = work / "room.ply"
        argv = [SPLAT_PYTHON, "-u", "-W", "ignore", TRAINER, "--model", bundle, "--images", images, "--out", ply, *FLAGS]
        def report(line):
            match = re.match(r"step (\d+)/(\d+)", line)
            if match:
                progress("Training the registered photoreal Gaussian model", .08 + .82 * int(match[1]) / int(match[2]))
        _active(cancel_file)
        run_step("registered_photo_train", argv, work / "logs", timeout_s=timeout_s, cancel_file=cancel_file, on_line=report)
    _active(cancel_file)
    progress("Verifying the learned appearance in the walkthrough frame", .92)
    train = load_strict(ply.with_suffix(".json"))
    if train["photos"] != len(recipe["photos"]) or train["iters"] != STEPS or train["depth_weight"] != 0:
        raise SplatError("The completed training does not match the registered photo recipe.")
    filename = f"splat-{work.name}.spz"
    compressed = work / filename
    compression = ply_to_spz(ply, compressed, min_opacity=.025)
    _active(cancel_file)
    texture = ctx.dir("texture")
    fit = placement_check(compressed, (texture / "lod0.glb").read_bytes(), recipe["T_mesh_from_splat"])
    if fit["within_5cm"] < MIN_WITHIN_5CM:
        raise SplatError(f"The registered Gaussian model failed the mesh placement check ({fit['within_5cm']:.0%} within 5 cm).")
    _active(cancel_file)
    info = {"file": filename, "profile": PROFILE, "method": "Photo-trained 3D Gaussian splat, registered cameras and adaptive densification",
            "created_at": timefmt.now_iso(), "T_mesh_from_splat": recipe["T_mesh_from_splat"], "fit": fit,
            "splats": compression["splats_out"], "compression": compression, "training": train, "recipe_sha256": digest,
            "inputs": {"train": train["photos"], "seed_sources": recipe["seed_sources"], "depth_loss": 0}}
    package = install_registered(ctx, compressed, info, work, cancel_file)
    progress("Done", 1.0)
    return {"package_id": package, "splats": info["splats"], "bytes": compression["bytes"], "fit": fit,
            "keyframes": train["photos"], "poses": "registered photo bundle adjustment", "profile": PROFILE,
            "train_seconds": train["seconds"]}


def install_registered(ctx, compressed, info, work, cancel_file):
    """Install a uniquely named, verified appearance and preserve the previous selection on failure."""
    texture = ctx.dir("texture")
    filename = info['file']
    _active(cancel_file)
    shutil.copyfile(compressed, texture / filename)
    active = texture / "splat.json"
    previous = load_strict(active) if active.exists() else None
    if previous is not None:
        shutil.copy2(active, work / "previous_splat.json")
    _active(cancel_file)
    write_json(active, info)
    try:
        package = install_splat(ctx, texture / filename, info, work)
    except BaseException:
        if previous is None:
            active.unlink(missing_ok=True)
        else:
            write_json(active, previous)
        raise
    return package
