"""Full-resolution crop training (scripts/splat/splat_crops.py + train_splat.py --full-res-crops).

The geometry tests need only numpy. The smoke test runs the real trainer on the CPU with a stand-in for gsplat's
rasterizer (no GPU needed) and is skipped when torch is not installed (the Studio's environment has no torch; run it
with the splat environment or any Python that has torch + plyfile + pillow + pytest).
"""
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SPLAT_DIR = Path(__file__).resolve().parents[1] / "scripts" / "splat"
sys.path.insert(0, str(SPLAT_DIR))
import splat_crops as sc  # noqa: E402


def test_crop_intrinsics_shift_the_principal_point_only():
    K = np.array([[3000.0, 0, 2016], [0, 3000.0, 1512], [0, 0, 1]])
    X = np.array([0.4, -0.3, 2.5])                       # a point in camera coordinates (OpenCV: +Z forward)
    u, v = (K @ X)[:2] / X[2]
    x0, y0 = 1500, 900
    Kc = sc.crop_K(K, x0, y0)
    uc, vc = (Kc @ X)[:2] / X[2]
    assert abs(uc - (u - x0)) < 1e-9 and abs(vc - (v - y0)) < 1e-9
    assert Kc[0, 0] == K[0, 0] and Kc[1, 1] == K[1, 1]


def test_windows_line_up_with_the_depth_grid():
    rng = np.random.default_rng(0)
    W, H, dshape = 4032, 3024, (192, 256)
    for _ in range(200):
        x0, y0, w, h, (dx0, dy0, nw, nh) = sc.crop_box(W, H, 1024, rng, dshape)
        assert 0 <= x0 and 0 <= y0 and x0 + w <= W and y0 + h <= H
        assert 900 <= w <= 1100 and 900 <= h <= 1100
        # same scene region: window edges sit within half a photo pixel of the depth pixel edges
        sx, sy = W / dshape[1], H / dshape[0]
        assert abs(x0 - dx0 * sx) <= 0.5 and abs(x0 + w - (dx0 + nw) * sx) <= 0.5
        assert abs(y0 - dy0 * sy) <= 0.5 and abs(y0 + h - (dy0 + nh) * sy) <= 0.5
        assert dx0 + nw <= dshape[1] and dy0 + nh <= dshape[0]


def test_disk_cache_windows_match_the_photo(tmp_path):
    rgb = (np.arange(300 * 400 * 3) % 251).astype(np.uint8).reshape(300, 400, 3)
    p = sc.cache_photo(tmp_path, "a.jpg", rgb)
    mm = sc.open_cached(p)
    assert np.array_equal(sc.read_window(mm, 37, 11, 120, 90), rgb[11:101, 37:157])


def test_full_res_budget_numbers_for_the_kitchen():
    # 289 photos of 4032x3024, 70 % of 60,000 steps on 1024 px windows
    assert round(sc.gb(sc.cache_bytes(289, 4032, 3024)), 1) == 9.8
    assert 10 < sc.coverage_estimate(289, 4032, 3024, 42_000, 1024) < 14


# ------------------------------------------------------------------------------------------------- smoke test
def fake_gsplat(calls):
    """Stand-in for gsplat: a differentiable 'render' of the right shape that records (W, H, K) of every call."""
    g = types.ModuleType("gsplat")
    s = types.ModuleType("gsplat.strategy")

    def rasterization(means, quats, scales, opacities, colors, viewmats, Ks, W, H, sh_degree=0, packed=False,
                      rasterize_mode="", render_mode="RGB"):
        calls.append((W, H, Ks[0].detach().clone(), render_mode))
        base = torch.sigmoid(colors[:, 0, :].mean(0) + means.mean() * 0 + opacities.mean() * 0 + scales.mean() * 0
                             + quats.mean() * 0 + viewmats.sum() * 0)
        img = base.expand(1, H, W, 3)
        if render_mode == "RGB+ED":
            img = torch.cat([img, (means[:, 2].abs().mean() + 1.0).expand(1, H, W, 1)], -1)
        return img, torch.ones(1, H, W, 1), {"means2d": means, "radii": torch.ones(1, len(means), 2)}

    class MCMCStrategy:
        def __init__(self, **kw): pass
        def check_sanity(self, *a): pass
        def initialize_state(self): return {}
        def step_pre_backward(self, *a, **k): pass
        def step_post_backward(self, *a, **k): pass

    g.rasterization = rasterization
    s.MCMCStrategy = MCMCStrategy
    g.strategy = s
    return g, s


def write_dataset(d, n=4, W=4032, H=3024):
    from PIL import Image
    (d / "model").mkdir(parents=True)
    (d / "images").mkdir()
    (d / "depth").mkdir()
    (d / "model" / "cameras.txt").write_text(f"1 PINHOLE {W} {H} 3000 3000 {W / 2} {H / 2}\n")
    lines = []
    for i in range(n):
        name = f"{i:04d}.jpg"
        lines += [f"{i + 1} 1 0 0 0 {0.6 * i} 0 0 1 {name}", ""]
        x = np.linspace(0, 255, W, dtype=np.float32)
        Image.fromarray(np.stack([np.tile(x, (H, 1))] * 3, -1).astype(np.uint8)).save(d / "images" / name, quality=80)
        np.save(d / "depth" / f"{i:04d}.npy", np.full((192, 256), 2.0, np.float32))
    (d / "model" / "images.txt").write_text("\n".join(lines) + "\n")
    pts = "\n".join(f"{k + 1} {0.5 * np.sin(k) - 0.9} {0.5 * np.cos(k)} {1.5 + 0.01 * k} 128 128 128 0.1" for k in range(50))
    (d / "model" / "points3D.txt").write_text(pts + "\n")


def test_trainer_runs_coarse_then_full_res_windows_on_cpu(tmp_path, monkeypatch):
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("plyfile")
    calls = []
    g, s = fake_gsplat(calls)
    monkeypatch.setitem(sys.modules, "gsplat", g)
    monkeypatch.setitem(sys.modules, "gsplat.strategy", s)
    monkeypatch.setenv("NAMMA_SPLAT_DEVICE", "cpu")
    ts = importlib.import_module("train_splat")
    importlib.reload(ts)
    write_dataset(tmp_path)
    out = tmp_path / "room.ply"
    ts.main(["--model", str(tmp_path / "model"), "--images", str(tmp_path / "images"), "--out", str(out),
             "--iters", "20", "--max-side", "1024", "--full-res-crops", "--crop-size", "1024", "--coarse-until", "0.3",
             "--depth-dir", str(tmp_path / "depth"), "--depth-weight", "1.0", "--pose-opt", "--appearance", "--cap", "100"])
    summary = json.loads(out.with_suffix(".json").read_text())
    assert out.exists() and summary["full_res_crops"]["photo_size"] == [4032, 3024]
    train = [c for c in calls if c[3] == "RGB+ED"]
    coarse, fine = train[:6], train[6:]
    assert all((w, h) == (1024, 768) for w, h, _, _ in coarse)                 # whole photos at --max-side
    assert len(fine) == 14 and all(900 <= w <= 1100 and 900 <= h <= 1100 for w, h, _, _ in fine)
    for w, h, K, _ in fine:                                                       # full-res focal, shifted centre
        assert abs(float(K[0, 0]) - 3000) < 1e-3
        assert -1100 < 2016 - float(K[0, 2]) + 0 <= 4032 and float(K[0, 2]) <= 2016
    assert not out.with_suffix(".photo_cache").exists()                          # decoded cache removed


def test_interrupted_mcmc_crop_training_resumes_same_parameters(tmp_path, monkeypatch):
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("plyfile")
    g, s = fake_gsplat([])
    monkeypatch.setitem(sys.modules, "gsplat", g)
    monkeypatch.setitem(sys.modules, "gsplat.strategy", s)
    monkeypatch.setenv("NAMMA_SPLAT_DEVICE", "cpu")
    ts = importlib.reload(importlib.import_module("train_splat"))
    checkpoints = importlib.import_module("training_checkpoint")
    write_dataset(tmp_path, W=96, H=64)
    args = ["--model", str(tmp_path/"model"), "--images", str(tmp_path/"images"), "--iters", "6",
            "--max-side", "64", "--crop-size", "48", "--full-res-crops", "--cap", "100"]
    reference = tmp_path/"reference.ply"
    ts.main([*args, "--out", str(reference)])
    out = tmp_path/"resumed.ply"
    args += ["--out", str(out), "--training-checkpoint", str(tmp_path/"state.pt"),
             "--checkpoint-key", "test-recipe", "--checkpoint-every", "3"]
    save = checkpoints.save
    def interrupt(*values):
        save(*values)
        raise RuntimeError("simulated interruption")
    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "save", interrupt)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            ts.main(args)
    with pytest.raises(ValueError, match="Incompatible"):
        ts.main([*args, "--checkpoint-key", "wrong-input"])
    ts.main(args)
    assert out.read_bytes() == reference.read_bytes()


def test_checkpoint_sidecars_preserve_spz(tmp_path, monkeypatch):
    global torch
    torch = pytest.importorskip("torch")
    plyfile = pytest.importorskip("plyfile")
    from namma.studio.splat_spz import ply_to_spz
    from importlib import metadata
    actual_version = metadata.version
    monkeypatch.setattr(metadata, "version", lambda name: "mock" if name == "gsplat" else actual_version(name))
    g, s = fake_gsplat([])
    monkeypatch.setitem(sys.modules, "gsplat", g)
    monkeypatch.setitem(sys.modules, "gsplat.strategy", s)
    monkeypatch.setenv("NAMMA_SPLAT_DEVICE", "cpu")
    ts = importlib.reload(importlib.import_module("train_splat"))
    write_dataset(tmp_path, W=64, H=48)
    for name in ("legacy", "evidence"):
        ply = tmp_path / f"{name}.ply"
        args = ["--model", str(tmp_path / "model"), "--images", str(tmp_path / "images"),
                "--out", str(ply), "--iters", "2", "--cap", "100", "--pose-opt", "--appearance"]
        if name == "evidence":
            args.extend(["--camera-table", str(tmp_path / "cameras.json")])
        ts.main(args)
        ply_to_spz(ply, ply.with_suffix(".spz"))
    assert (tmp_path / "legacy.spz").read_bytes() == (tmp_path / "evidence.spz").read_bytes()
    rows = plyfile.PlyData.read(tmp_path / "evidence.ply")["vertex"]
    assert np.array_equal(rows["row_id"], np.arange(len(rows.data)))
    assert len(json.loads((tmp_path / "cameras.json").read_text())) == 4


@pytest.mark.parametrize("mode", ["bilateral", "blur"])
def test_experimental_appearance_and_blur_train_on_cpu(tmp_path, monkeypatch, mode):
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("plyfile")
    calls = []
    g, s = fake_gsplat(calls)
    monkeypatch.setitem(sys.modules, "gsplat", g)
    monkeypatch.setitem(sys.modules, "gsplat.strategy", s)
    monkeypatch.setenv("NAMMA_SPLAT_DEVICE", "cpu")
    ts = importlib.reload(importlib.import_module("train_splat"))
    write_dataset(tmp_path, W=64, H=48)
    output = tmp_path / "candidate.ply"
    args = ["--model", str(tmp_path/"model"), "--images", str(tmp_path/"images"),
            "--out", str(output), "--iters", "2", "--strategy", "none", "--depth-dir", str(tmp_path/"depth"),
            "--depth-edge-mask"]
    if mode == "bilateral":
        args += ["--bilateral-appearance"]
    else:
        motion = tmp_path / "motion.json"
        motion.write_text(json.dumps({f"{i:04d}.jpg": [0,0,0,.01,0,0] for i in range(4)}))
        args += ["--blur-motion", str(motion)]
    ts.main(args)
    assert output.is_file()
    if mode == "bilateral":
        assert np.isfinite(np.load(output.with_suffix(".bilateral.npy"))).all()
    else:
        assert len(calls) == 8
        assert output.with_suffix(".blur.json").is_file()


def test_absgrad_is_enabled_on_renderer_and_strategy_together(tmp_path, monkeypatch):
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("plyfile")
    g, s = fake_gsplat([])
    raster = g.rasterization
    observed = {}
    def raster_with_absgrad(*args, **kw):
        observed["raster"] = kw.pop("absgrad", False)
        return raster(*args, **kw)
    class Default(s.MCMCStrategy):
        def __init__(self, **kw):
            observed["strategy"] = kw
        def initialize_state(self, scene_scale):
            return {}
    g.rasterization, s.DefaultStrategy = raster_with_absgrad, Default
    monkeypatch.setitem(sys.modules, "gsplat", g)
    monkeypatch.setitem(sys.modules, "gsplat.strategy", s)
    monkeypatch.setenv("NAMMA_SPLAT_DEVICE", "cpu")
    ts = importlib.reload(importlib.import_module("train_splat"))
    write_dataset(tmp_path, W=64, H=48)
    ts.main(["--model",str(tmp_path/"model"),"--images",str(tmp_path/"images"),"--out",str(tmp_path/"out.ply"),
             "--iters","1","--strategy","default","--absgrad"])
    assert observed["raster"] and observed["strategy"]["absgrad"]
    assert observed["strategy"]["grow_grad2d"] == .0008


def test_photos_as_jpeg_train_on_the_same_pixels(tmp_path, monkeypatch):
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("plyfile")
    from PIL import Image
    g, s = fake_gsplat([])
    monkeypatch.setitem(sys.modules, "gsplat", g)
    monkeypatch.setitem(sys.modules, "gsplat.strategy", s)
    monkeypatch.setenv("NAMMA_SPLAT_DEVICE", "cpu")
    ts = importlib.reload(importlib.import_module("train_splat"))
    write_dataset(tmp_path, W=64, H=48)
    f = tmp_path / "images" / "0000.jpg"
    photo = ts.JpegPhoto(f.read_bytes(), (48, 64, 3))
    assert photo.shape[:2] == (48, 64)
    assert torch.equal(photo.to("cpu"), torch.from_numpy(np.array(Image.open(f).convert("RGB"))))
    made = []

    class Counted(ts.JpegPhoto):
        def __init__(self, *args):
            super().__init__(*args)
            made.append(self)
    monkeypatch.setattr(ts, "JpegPhoto", Counted)
    out = tmp_path / "room.ply"
    args = ["--model", str(tmp_path / "model"), "--images", str(tmp_path / "images"), "--out", str(out),
            "--iters", "2", "--strategy", "none", "--photos-as-jpeg"]
    ts.main(args + ["--max-side", "64"])
    assert out.is_file() and len(made) == 4                       # used at their own size: kept as JPEG bytes
    ts.main(args + ["--max-side", "32"])
    assert len(made) == 4                                         # resized: held as pixels, as before


def test_faint_splats_are_pruned_while_growing_and_after(tmp_path, monkeypatch):
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("plyfile")
    g, s = fake_gsplat([])
    seen, removed = {}, []

    class Default(s.MCMCStrategy):
        def __init__(self, **kw):
            seen.update(kw)

        def initialize_state(self, scene_scale):
            return {}
    s.DefaultStrategy = Default
    ops = types.ModuleType("gsplat.strategy.ops")
    ops.remove = lambda params, opts, state, mask: removed.append((int(mask.sum()), len(mask)))
    s.ops = ops
    monkeypatch.setitem(sys.modules, "gsplat", g)
    monkeypatch.setitem(sys.modules, "gsplat.strategy", s)
    monkeypatch.setitem(sys.modules, "gsplat.strategy.ops", ops)
    monkeypatch.setenv("NAMMA_SPLAT_DEVICE", "cpu")
    ts = importlib.reload(importlib.import_module("train_splat"))
    write_dataset(tmp_path, W=16, H=12)
    ts.main(["--model", str(tmp_path / "model"), "--images", str(tmp_path / "images"), "--out", str(tmp_path / "o.ply"),
             "--iters", "1000", "--strategy", "default", "--prune-opa", "0.02", "--late-prune-opa", "0.6",
             "--revised-opacity"])
    assert seen["prune_opa"] == 0.02 and seen["revised_opacity"] is True
    assert removed == [(50, 50)]          # start opacity 0.5 < 0.6: once, at the last step of the second half


def _trainer_on_cpu(monkeypatch):
    g, s = fake_gsplat([])
    monkeypatch.setitem(sys.modules, "gsplat", g)
    monkeypatch.setitem(sys.modules, "gsplat.strategy", s)
    monkeypatch.setenv("NAMMA_SPLAT_DEVICE", "cpu")
    return importlib.reload(importlib.import_module("train_splat"))


def test_depth_needle_and_vignetting_terms(monkeypatch):
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("plyfile")
    ts = _trainer_on_cpu(monkeypatch)
    md = torch.full((6, 8), 2.0)
    rd, valid = md + 0.5, torch.ones(6, 8, dtype=torch.bool)
    flat = torch.full((1, 24, 32, 3), 0.5)                       # no edges: plain log-L1 along x plus along y
    assert abs(float(ts.log_l1(rd, md, valid)) - np.log(1.5)) < 1e-6
    assert abs(float(ts.edge_aware_log_l1(rd, md, flat, valid)) - 2 * np.log(1.5)) < 1e-6
    edge = flat.clone()
    edge[..., :16, :], edge[..., 16:, :] = 0.0, 1.0              # black | white: the 6 x-pairs across it count exp(-1)
    expected = np.log(1.5) * ((36 + 6 * np.exp(-1)) / 42 + 1)
    assert abs(float(ts.edge_aware_log_l1(rd, md, edge, valid)) - expected) < 1e-6
    some = valid.clone()
    some[:, 4:] = False                                          # only valid LiDAR pixels count
    expected = np.log(1.5) * ((18 + 6 * np.exp(-1)) / 24 + 1)
    assert abs(float(ts.edge_aware_log_l1(rd, md, edge, some)) - expected) < 1e-6
    disc = torch.log(torch.tensor([[0.02, 0.02, 1e-4]]))
    blob = torch.log(torch.tensor([[0.02, 0.02, 0.02]]))
    needle = torch.log(torch.tensor([[0.2, 0.005, 1e-4]]))
    assert float(ts.erank_penalty(disc)) < 1e-3 and float(ts.erank_penalty(blob)) == 0.0
    assert float(ts.erank_penalty(needle)) > 2.0
    K = torch.tensor([[100.0, 0, 16], [0, 100.0, 12], [0, 0, 1]])
    assert torch.equal(ts.vignette_gain(torch.zeros(3, 3), K, 32, 24), torch.ones(24, 32, 3))
    v = ts.vignette_gain(torch.tensor([[-0.5, 0.0, 0.0]] * 3), K, 32, 24)
    assert float(v[12, 16].min()) > 0.999 and float(v[0, 0].max()) < float(v[12, 16].min())


def test_trainer_runs_with_the_camera_model_depth_and_needle_terms(tmp_path, monkeypatch):
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("plyfile")
    ts = _trainer_on_cpu(monkeypatch)
    write_dataset(tmp_path, W=64, H=48)
    out = tmp_path / "e.ply"
    base = ["--model", str(tmp_path / "model"), "--images", str(tmp_path / "images"), "--out", str(out),
            "--iters", "6", "--strategy", "none", "--depth-dir", str(tmp_path / "depth")]
    with pytest.raises(SystemExit):
        ts.main(base + ["--exposure-model"])                      # a form of --appearance
    ts.main(base + ["--appearance", "--exposure-model", "--depth-loss", "edge-logl1", "--depth-weight", "0.2",
                    "--erank-reg", "0.01", "--erank-from", "0", "--sh-decay", "1e-4"])
    summary = json.loads(out.with_suffix(".json").read_text())
    assert summary["depth_loss"] == "edge-logl1" and summary["erank_reg"] == 0.01 and summary["sh_decay"] == 1e-4
    vig = summary["exposure_model"]["vignetting_rgb_r2_r4_r6"]
    assert len(vig) == 3 and all(len(row) == 3 for row in vig)


def test_revised_opacity_keeps_split_children_finite(tmp_path, monkeypatch):
    """gsplat's revised split gives each child logit(1 - sqrt(1 - sigmoid(o))), which is +inf from o = 16.7 (the
    sigmoid rounds to 1.0 in float32). With --revised-opacity the trainer holds o at or below 15 before every growth
    step; without it nothing changes."""
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("plyfile")
    g, s = fake_gsplat([])
    seen = []

    class Default(s.MCMCStrategy):
        def __init__(self, **kw):
            pass

        def initialize_state(self, scene_scale):
            return {}

        def step_post_backward(self, params, opts, state, step, info, packed=False):
            seen.append(float(params["opacities"].max()))
            with torch.no_grad():
                params["opacities"].data.fill_(18.0)          # where long training takes the most solid splats
    s.DefaultStrategy = Default
    monkeypatch.setitem(sys.modules, "gsplat", g)
    monkeypatch.setitem(sys.modules, "gsplat.strategy", s)
    monkeypatch.setenv("NAMMA_SPLAT_DEVICE", "cpu")
    ts = importlib.reload(importlib.import_module("train_splat"))
    write_dataset(tmp_path, W=16, H=12)
    args = ["--model", str(tmp_path / "model"), "--images", str(tmp_path / "images"), "--iters", "5", "--strategy", "default"]
    ts.main(args + ["--out", str(tmp_path / "a.ply"), "--revised-opacity"])
    assert len(seen) == 5 and max(seen[1:]) == 15.0
    seen.clear()
    ts.main(args + ["--out", str(tmp_path / "b.ply")])
    assert len(seen) == 5 and min(seen[1:]) > 17.5
