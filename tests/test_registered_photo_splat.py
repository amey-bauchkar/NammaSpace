"""Opt-in registered photoreal replay, exercised without GPU training."""
from pathlib import Path

import numpy as np
import pytest

from namma.capture.polycam_raw import PolycamExport
from namma.core.jsonio import load_strict, write_json
from namma.studio import registered_photo_splat as reg, splat
from tests.test_polycam_raw import write_export


@pytest.fixture
def job(tmp_path):
    project = tmp_path / "project"
    originals = project / "capture" / "originals"
    originals.mkdir(parents=True)
    ids = ("100", "200", "300", "400")
    archive = write_export(originals / "Images.zip", ids)
    run = project / "runs" / "run"
    texture = run / "60_texture"
    texture.mkdir(parents=True)
    (texture / "lod0.glb").write_bytes(b"immutable test mesh")
    write_json(run / "config.json", {"config": {"profile": "import"}})
    write_json(texture / "splat.json", {"file": "previous.spz"})
    write_json(project / "project.json", {})
    model = tmp_path / "training"
    model.mkdir()
    names = [f"{k}.jpg" for k in ids[:3]]
    (model / "cameras.txt").write_text("1 PINHOLE 64 48 35 35 32 24\n")
    (model / "images.txt").write_text("".join(f"{i} 1 0 0 0 0 0 0 1 {n}\n\n" for i, n in enumerate(names, 1)))
    seeds = model / "seeds.txt"
    seeds.write_text("1 0 0 0 100 100 100 0\n")
    with PolycamExport(archive) as capture:
        for key in ids:
            (model / f"{key}.jpg").write_bytes(capture.photo_bytes(key))
    inputs = dict(model=model, seeds=seeds, transform=np.eye(4), seed_sources={"sfm_seeds": 1}, photo_dir=model)
    digest = reg.create_bundle(project, run.name, **inputs)
    return project, run, archive, inputs, digest


def test_sealed_replay_is_idempotent_and_extracts_only_registered_photos(job, tmp_path):
    project, run, archive, inputs, digest = job
    assert reg.create_bundle(project, run.name, **inputs) == digest
    directory = tmp_path / "extracted"
    bundle, manifest = reg._prepare(run, archive, digest, directory, None)
    assert {p.name for p in directory.iterdir()} == {"100.jpg", "200.jpg", "300.jpg"}
    assert "evidence" in bundle.parts and sorted(manifest["files"]) == sorted(reg.FILES)
    assert all(not Path(name).is_absolute() for name in manifest["photos"])
    assert (bundle / "points3D.txt").read_bytes() == inputs["seeds"].read_bytes()
    assert all(p.read_bytes() == (inputs["photo_dir"] / p.name).read_bytes() for p in directory.iterdir())


@pytest.mark.parametrize("damage", ["archive", "mesh", "seeds", "digest", "cancel"])
def test_preparation_rejects_changed_inputs_or_cancellation(job, tmp_path, damage):
    project, run, archive, inputs, digest = job
    cancel = None
    if damage == "archive":
        with archive.open("ab") as f:
            f.write(b"changed archive")
    elif damage == "mesh":
        (run / "60_texture" / "lod0.glb").write_bytes(b"different mesh")
    elif damage == "seeds":
        (reg._library(run) / digest / "points3D.txt").write_bytes(b"different seed inventory")
    elif damage == "digest":
        digest = "../elsewhere"
    else:
        cancel = tmp_path / "CANCEL"
        cancel.touch()
    with pytest.raises(reg.SplatError):
        reg._prepare(run, archive, digest, tmp_path / "extracted", cancel)


def test_placement_checks_delivered_points_without_refitting(tmp_path, monkeypatch):
    pytest.importorskip("open3d")
    from tests.test_mesh_import import box_room

    path = tmp_path / "room.glb"
    box_room(path, table=False, n=4)
    mesh = path.read_bytes()
    vertices, faces, _ = reg.mesh_import.mesh_triangles(mesh)
    xyz, _, _ = reg.mesh_import.sample_surface(vertices, faces, 5500)
    fields = dict(zip(("x", "y", "z"), xyz.T))
    fields["opacity"] = np.ones(len(xyz))
    monkeypatch.setattr(reg, "read_spz", lambda _: fields)
    identity = np.eye(4)
    assert reg.placement_check(tmp_path / "registered.spz", mesh, identity)["within_5cm"] > .99
    identity[0, 3] = 10
    assert reg.placement_check(tmp_path / "registered.spz", mesh, identity)["within_5cm"] == 0


@pytest.mark.parametrize("outcome", ["success", "bad_alignment", "cancelled", "install_failure"])
def test_worker_uses_rgb_recipe_and_preserves_active_version_on_failure(job, monkeypatch, tmp_path, outcome):
    project, run, _, _, digest = job
    write_json(project / "project.json", {"splat_options": {"registered_photo_recipes": {run.name: digest}}})
    cancel = tmp_path / "CANCEL"
    writes = []
    def train(step, argv, logs, *, cancel_file, **kwargs):
        assert cancel_file == cancel and "--depth-dir" not in argv and "--depth-weight" not in argv
        assert argv[argv.index("--strategy") + 1] == "budgeted" and "--absgrad" in argv
        ply = Path(argv[argv.index("--out") + 1])
        ply.write_bytes(b"trained output")
        write_json(ply.with_suffix(".json"), {"photos": 3, "iters": 20000, "depth_weight": 0, "seconds": 0.5})
        if outcome == "cancelled":
            cancel.touch()
    def compress(source, destination, *, min_opacity):
        assert min_opacity == .025
        destination.write_bytes(b"spz")
        return {"splats_out": 3, "bytes": 3}
    def install(ctx, asset, metadata, history):
        writes.append(metadata)
        assert history.parent == run / "65_splat" and load_strict(history / "previous_splat.json")["file"] == "previous.spz"
        assert asset.name == metadata["file"] and metadata["T_mesh_from_splat"] == np.eye(4).tolist()
        if outcome == "install_failure":
            raise ValueError("failed to install")
        return "example"
    monkeypatch.setattr("namma.studio.splat_baseline.available", lambda: (True, ""))
    monkeypatch.setattr(reg, "run_step", train)
    monkeypatch.setattr(reg, "placement_check", lambda *args: {"within_5cm": 0.1 if outcome == "bad_alignment" else .75})
    monkeypatch.setattr(reg, "ply_to_spz", compress)
    monkeypatch.setattr(reg, "install_splat", install)
    if outcome == "success":
        result = splat.make_photoreal(project, run.name, cancel_file=cancel)
        assert result["profile"] == reg.PROFILE and result["splats"] == 3
        assert load_strict(run / "60_texture" / "splat.json") == writes[0]
    else:
        with pytest.raises((reg.SplatError, ValueError)):
            splat.make_photoreal(project, run.name, cancel_file=cancel)
        assert len(writes) == int(outcome == "install_failure")
        assert load_strict(run / "60_texture" / "splat.json") == {"file": "previous.spz"}
