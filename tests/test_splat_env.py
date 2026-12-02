"""Which gsplat training build a GPU needs (RTX 50 = CUDA 12.8), whether the installed one can drive it, the GPU-
memory-scaled splat budgets, and the setup script's plan (no GPU, network or install needed)."""
import hashlib
import importlib
import io
import sys
import zipfile
from pathlib import Path

import pytest

from namma.recon import hardware, splat_env

ROOT = Path(__file__).resolve().parents[1]
CU124_ARCHS = ["sm_50", "sm_60", "sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_90"]   # torch 2.4.1+cu124 (measured)
CU124 = {"torch": "2.4.1+cu124", "cuda": "12.4", "gsplat": "1.5.3+pt24cu124", "arch_list": CU124_ARCHS}


def gpu(name, total_mb, cap):
    return {"available": True, "reason": None, "gpus": [{"index": 0, "name": name, "driver": "600.00", "vram_total_mb": total_mb,
                                                         "vram_used_mb": 300.0, "vram_free_mb": total_mb - 300.0,
                                                         "compute_capability": cap}]}


RTX2050, RTX4050, RTX5050 = gpu("RTX 2050", 4096.0, "8.6"), gpu("RTX 4050 Laptop", 6141.0, "8.9"), \
    gpu("NVIDIA GeForce RTX 5050 Laptop GPU", 8151.0, "12.0")


def test_rtx_50_needs_the_cuda_12_8_build():
    assert splat_env.parse_capability("12.0") == (12, 0) and splat_env.parse_capability("n/a") is None
    assert splat_env.route_for("8.6") == "cu124" and splat_env.route_for("8.9") == "cu124"
    assert splat_env.route_for("12.0") == "cu128" and splat_env.route_for("10.0") == "cu128"
    assert splat_env.route_for(None) == "cu124"


def test_gpu_code_compatibility_rules():
    assert splat_env.runs_on(CU124_ARCHS, "8.6") and splat_env.runs_on(CU124_ARCHS, "8.9")   # sm_86 code runs on 8.9
    assert not splat_env.runs_on(CU124_ARCHS, "12.0")                    # the "no kernel image" failure
    assert splat_env.runs_on(CU124_ARCHS + ["compute_90"], "12.0")       # portable PTX would be compiled by the driver
    assert splat_env.runs_on(["sm_80", "sm_90", "sm_100", "sm_120"], "12.0")
    assert not splat_env.runs_on(["sm_89"], "8.6") and not splat_env.runs_on([], "8.6")


def test_assessment_names_the_problem_and_the_fix():
    missing = splat_env.assess(None, RTX5050)
    assert not missing["ok"] and "setup_splat_env.py" in missing["reason"]
    wrong = splat_env.assess(CU124, RTX5050)
    assert not wrong["ok"] and wrong["route_needed"] == "cu128"
    assert "RTX 5050" in wrong["reason"] and "cu128" in wrong["reason"] and "setup_splat_env.py" in wrong["reason"]
    assert splat_env.assess(CU124, RTX2050)["ok"] and splat_env.assess(CU124, RTX4050)["ok"]
    cu128 = {**CU124, "torch": "2.7.1+cu128", "cuda": "12.8", "gsplat": "1.5.3", "arch_list": CU124_ARCHS + ["sm_100", "sm_120"]}
    assert splat_env.assess(cu128, RTX5050)["ok"]
    assert not splat_env.assess({**CU124, "gsplat": None, "gsplat_error": "x"}, RTX2050)["ok"]
    nogpu = splat_env.assess(CU124, {"available": False, "gpus": [], "reason": "nvidia-smi not found"})
    assert not nogpu["ok"] and nogpu["gpu"] is None and "no NVIDIA GPU" in nogpu["reason"]


def test_studio_refuses_a_splat_build_that_cannot_drive_the_gpu(monkeypatch, tmp_path):
    from namma.studio import splat_baseline, splat_large
    fake = tmp_path / "python.exe"
    fake.write_text("")
    for mod in (splat_baseline, splat_large):
        monkeypatch.setattr(mod, "SPLAT_PYTHON", fake)
        monkeypatch.setattr(splat_env, "status", lambda python, gpu_info=None: splat_env.assess(CU124, RTX5050))
        ok, why = mod.available()
        assert not ok and "cu128" in why
        monkeypatch.setattr(splat_env, "status", lambda python, gpu_info=None: splat_env.assess(CU124, RTX2050))
        assert mod.available() == (True, "")
        monkeypatch.setattr(mod, "SPLAT_PYTHON", tmp_path / "missing.exe")
        assert "setup_splat_env.py" in mod.available()[1]


def test_splat_budgets_grow_with_gpu_memory(monkeypatch):
    monkeypatch.setenv("NAMMA_SPLAT_CAP_SCALE", "auto")
    hardware.resources.cache_clear()
    res = hardware.resources()
    assert hardware.splat_cap_scale(res, RTX4050) == 1.0                    # the reference card
    assert hardware.splat_cap_scale(res, RTX2050) == 1.0                    # never below the measured numbers
    assert hardware.splat_cap_scale(res, RTX5050) == pytest.approx(1.374, abs=0.001)
    assert hardware.splat_cap(600_000, res, RTX5050) == 820_000
    assert hardware.splat_cap(2_000_000, res, RTX5050) == 2_740_000
    assert hardware.splat_cap_scale(res, gpu("RTX 4090", 24564.0, "8.9")) == 2.0       # capped: models stay viewable
    assert hardware.splat_cap(600_000, res, {"available": False, "gpus": [], "reason": "x"}) == 600_000
    off = hardware.Resources(**{**res.as_dict(), "gpu": "off"})
    assert hardware.splat_cap(600_000, off, RTX5050) == 600_000
    fixed = hardware.Resources(**{**res.as_dict(), "splat_cap_scale": "1.5"})
    assert hardware.splat_cap(600_000, fixed, RTX2050) == 900_000
    monkeypatch.setenv("NAMMA_SPLAT_CAP_SCALE", "off")                       # what the test suite uses
    hardware.resources.cache_clear()
    assert hardware.splat_cap(600_000, info=RTX5050) == 600_000
    monkeypatch.setenv("NAMMA_SPLAT_CAP_SCALE", "lots")
    hardware.resources.cache_clear()
    with pytest.raises(ValueError, match="splat_cap_scale"):
        hardware.load_resources()


def _setup_script():
    sys.path.insert(0, str(ROOT / "scripts"))
    return importlib.import_module("setup_splat_env")


def test_setup_plans_the_right_build_for_each_gpu():
    s = _setup_script()
    py = splat_env.SPLAT_PYTHON
    old = s.plan("cu124", py)
    flat = [" ".join(map(str, c)) if not isinstance(c, str) else c for _, c, _ in old]
    assert any("torch==2.4.1" in c and "whl/cu124" in c for c in flat)
    assert any("requirements-splat.txt" in c and "docs.gsplat.studio" in c for c in flat)
    new = s.plan("cu128", py, nvcc=Path(r"C:\CUDA\v12.8\bin\nvcc.exe"), vcvars=Path(r"C:\VS\vcvars64.bat"))
    flat = [" ".join(map(str, c)) if not isinstance(c, str) else c for _, c, _ in new]
    assert any("torch==2.7.1" in c and "whl/cu128" in c for c in flat)
    build_desc, build, env = new[-1]
    assert isinstance(build, str) and "vcvars64.bat" in build and "--no-build-isolation" in build
    assert "--no-binary gsplat" in build and '"gsplat==1.5.3"' in build
    assert env["TORCH_CUDA_ARCH_LIST"] == "12.0+PTX" and env["CUDA_HOME"] == r"C:\CUDA\v12.8"
    assert env["DISTUTILS_USE_SDK"] == "1" and env["BUILD_NO_CUDA"] == "0"
    req = s.common_requirements()
    assert not any(r.lower().startswith("gsplat") for r in req) and "ninja" in req and "plyfile" in req
    src = s.plan("cu128", py, nvcc=Path(r"C:\CUDA\v12.8\bin\nvcc.exe"), vcvars=Path("v.bat"), gsplat_source=Path(r"C:\g"))
    assert r'"C:\g"' in src[-1][1] and "--no-binary" not in src[-1][1]
    assert s.old_route_name({"cuda": "12.4"}) == "cu124" and s.old_route_name({"error": "x"}) == "old"


def test_setup_fetches_its_installer_and_checks_it(monkeypatch, tmp_path):
    """tools/ is not in git: on a friend's computer the script downloads uv itself and refuses a file whose SHA-256
    differs from the pinned one (no network here: the download is replaced)."""
    s = _setup_script()
    import setup_tools
    assert s.UV_URL.endswith("/0.9.5/" + s.UV_ZIP["file"]) and s.UV_ZIP["bytes"] == 20_760_405
    assert len(s.UV_ZIP["sha256"]) == 64
    monkeypatch.setattr(s, "TOOLS", tmp_path)
    monkeypatch.setattr(s, "UV", tmp_path / "uv" / "uv.exe")
    calls = []
    monkeypatch.setattr(setup_tools, "download", lambda url, dst, size: calls.append(url))
    s.install_uv(dry=True)
    assert not calls and not (tmp_path / "uv").exists()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("uv.exe", b"MZ uv")
        z.writestr("uvx.exe", b"MZ uvx")
    blob = buf.getvalue()

    def fake_download(url, dst, size):
        calls.append(url)
        dst.write_bytes(blob)

    monkeypatch.setattr(setup_tools, "download", fake_download)
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        s.install_uv(dry=False)
    assert calls == [s.UV_URL] and not s.UV.exists()
    assert not (tmp_path / "downloads" / s.UV_ZIP["file"]).exists()        # deleted, never unpacked
    monkeypatch.setattr(s, "UV_ZIP", {**s.UV_ZIP, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()})
    s.install_uv(dry=False)
    assert s.UV.read_bytes() == b"MZ uv" and len(calls) == 2
