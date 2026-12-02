"""The separate gsplat training environment (tools/splat-env): which build a GPU needs, and whether the installed one
can drive this machine's GPU.

Two builds exist; scripts/setup_splat_env.py installs the one this GPU needs:

  cu124  PyTorch 2.4.1 for CUDA 12.4 + gsplat's ready-built 1.5.3+pt24cu124 wheel (requirements-splat.txt). Nothing to
         compile. Its GPU code covers compute capability 5.0-9.0: GTX 10 up to RTX 40 series.
  cu128  PyTorch 2.7.1 for CUDA 12.8 + gsplat 1.5.3 compiled from source against it (needs the CUDA Toolkit 12.8 or
         12.9 and Visual Studio 2022's C++ build tools while installing). For RTX 50 series (Blackwell, compute
         capability 12.0) such as the RTX 5050 / 5060 laptop GPUs: with the cu124 build their first GPU kernel fails
         with "no kernel image is available for execution on the device" (HP Omen, RTX 5060, 2026:
         HP_OMEN_RECONSTRUCTION_AND_FIDELITY_REPORT.md). gsplat publishes no ready-built wheels for PyTorch newer than
         2.4 (checked 2026-12-02), hence the compile.

Only the training environment is GPU-generation specific: the bundled COLMAP CUDA build carries RTX 50 code (built
with CUDA 13.2, -arch sm_120), CuPy is the CUDA 13 build, and the viewer runs in the browser.
"""
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from namma import PROJECT_ROOT

SPLAT_ENV = PROJECT_ROOT / "tools" / "splat-env"
SPLAT_PYTHON = SPLAT_ENV / "Scripts" / "python.exe"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

ROUTES = {
    "cu124": {"torch": "2.4.1", "index": "https://download.pytorch.org/whl/cu124", "gsplat": "1.5.3+pt24cu124",
              "gsplat_from": "wheel", "gpus": "GTX 10 to RTX 40 series (compute capability 5.0-9.0)"},
    "cu128": {"torch": "2.7.1", "index": "https://download.pytorch.org/whl/cu128", "gsplat": "1.5.3",
              "gsplat_from": "source", "cuda_toolkit": (12, 8), "arch_list": "12.0+PTX",
              "gpus": "RTX 50 series (Blackwell, compute capability 10.0 and newer)"},
}

PROBE = r"""
import json, sys
out = {"python": sys.version.split()[0]}
try:
    import torch
    out.update(torch=torch.__version__, cuda=torch.version.cuda, arch_list=torch.cuda.get_arch_list(),
               cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        out["device"] = torch.cuda.get_device_name(0)
        out["capability"] = "%d.%d" % torch.cuda.get_device_capability(0)
except Exception as e:
    out["torch_error"] = repr(e)[:300]
try:
    from importlib.metadata import version
    out["gsplat"] = version("gsplat")
except Exception as e:
    out["gsplat_error"] = repr(e)[:300]
print("SPLAT_ENV " + json.dumps(out))
"""

# A real forward + backward pass through gsplat's GPU kernels (what training does every step).
SMOKE = r"""
import json, time
import torch
from gsplat import rasterization
t0 = time.time()
dev = "cuda"
n = 2000
g = torch.Generator(device="cpu").manual_seed(0)
means = (torch.rand(n, 3, generator=g) - 0.5).mul(2).add(torch.tensor([0, 0, 4.0])).to(dev).requires_grad_()
quats = torch.nn.functional.normalize(torch.rand(n, 4, generator=g), dim=1).to(dev)
scales = torch.full((n, 3), 0.03, device=dev)
opac = torch.full((n,), 0.8, device=dev)
cols = torch.rand(n, 3, generator=g).to(dev)
K = torch.tensor([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]], device=dev)
img, alpha, info = rasterization(means, quats, scales, opac, cols, torch.eye(4, device=dev)[None], K[None], 320, 240,
                                 packed=False, rasterize_mode="antialiased")
img.mean().backward()
torch.cuda.synchronize()
ok = bool(torch.isfinite(img).all()) and float(alpha.max()) > 0 and means.grad is not None
print("SPLAT_SMOKE " + json.dumps({"ok": ok, "seconds": round(time.time() - t0, 2),
                                   "peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)}))
"""


def parse_capability(text):
    """'8.6' / '12.0' (nvidia-smi compute_cap) -> (8, 6) / (12, 0); None when unknown."""
    m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", str(text or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def route_for(capability):
    """The build a GPU of this compute capability needs: 'cu128' for Blackwell (10.0+, RTX 50), else 'cu124'."""
    cap = parse_capability(capability) if not isinstance(capability, tuple) else capability
    return "cu128" if cap is not None and cap >= (10, 0) else "cu124"


def runs_on(arch_list, capability):
    """Can GPU code compiled for `arch_list` (torch.cuda.get_arch_list(): 'sm_86', 'compute_90', ...) run on a GPU of
    this compute capability? Machine code (sm_XY) runs on the same major version with minor >= Y; portable code
    (compute_XY, PTX) is compiled by the driver for any equal or newer GPU."""
    cap = parse_capability(capability) if not isinstance(capability, tuple) else capability
    if cap is None:
        return False
    for a in arch_list or []:
        m = re.fullmatch(r"(sm|compute)_(\d+?)(\d)a?", str(a))
        if not m:
            continue
        major, minor = int(m.group(2)), int(m.group(3))
        if m.group(1) == "sm" and major == cap[0] and minor <= cap[1]:
            return True
        if m.group(1) == "compute" and (major, minor) <= cap:
            return True
    return False


def _run(python, code, marker, timeout_s):
    try:
        p = subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=timeout_s,
                           creationflags=NO_WINDOW, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": f"{e.__class__.__name__}: {e}"[:300]}
    for line in (p.stdout or "").splitlines():
        if line.startswith(marker + " "):
            return json.loads(line[len(marker) + 1:])
    tail = ((p.stderr or "") + (p.stdout or "")).strip().splitlines()[-3:]
    return {"error": " | ".join(tail)[:500] or f"exit code {p.returncode}"}


def probe(python=SPLAT_PYTHON, timeout_s=180):
    """What the environment at `python` contains (PyTorch, its GPU code, gsplat) and the GPU PyTorch sees."""
    if not Path(python).exists():
        return {"error": f"{python} not found"}
    return _run(python, PROBE, "SPLAT_ENV", timeout_s)


def smoke(python=SPLAT_PYTHON, timeout_s=900):
    """Render and back-propagate 2,000 splats on the GPU with gsplat (proves the compiled kernels run here). The
    first call after installing a source build can take minutes if gsplat still compiles itself."""
    if not Path(python).exists():
        return {"ok": False, "error": f"{python} not found"}
    out = _run(python, SMOKE, "SPLAT_SMOKE", timeout_s)
    out.setdefault("ok", False)
    return out


def assess(found, gpu_info):
    """found: probe() of the installed environment (or None if not installed); gpu_info: hardware.detect_gpus().
    -> {"installed", "ok", "route_needed", "reason", ...} without running anything."""
    gpus = gpu_info.get("gpus") or [] if gpu_info.get("available") else []
    gpu = gpus[0] if gpus else None
    cap = parse_capability(gpu.get("compute_capability")) if gpu else None
    need = route_for(cap) if cap else None
    out = {"installed": found is not None, "ok": False, "route_needed": need, "gpu": gpu["name"] if gpu else None,
           "compute_capability": gpu.get("compute_capability") if gpu else None}
    fix = "python scripts/setup_splat_env.py"
    if found is None:
        out["reason"] = f"the splat environment is not installed: run {fix}"
        return out
    out.update({k: found.get(k) for k in ("torch", "cuda", "gsplat", "arch_list")})
    if found.get("error") or found.get("torch_error"):
        out["reason"] = f"the splat environment does not start ({found.get('error') or found.get('torch_error')}): run {fix}"
        return out
    if found.get("gsplat_error") or not found.get("gsplat"):
        out["reason"] = f"gsplat is missing from the splat environment: run {fix}"
        return out
    if not gpu:
        out["reason"] = f"no NVIDIA GPU: {gpu_info.get('reason') or 'none found'} (splat training needs one)"
        return out
    if not runs_on(found.get("arch_list"), cap):
        have = ", ".join(found.get("arch_list") or []) or "none"
        out["reason"] = (f"the splat environment (PyTorch {found.get('torch')}, GPU code {have}) cannot run on the "
                         f"{gpu['name']} (compute capability {gpu.get('compute_capability')}); it needs the {need} "
                         f"build for {ROUTES[need]['gpus']}: run {fix}")
        return out
    out.update(ok=True, reason=f"PyTorch {found.get('torch')}, gsplat {found.get('gsplat')}, runs on the {gpu['name']}")
    return out


_CACHE = {}
_LOCK = threading.Lock()


def status(python=SPLAT_PYTHON, gpu_info=None, max_age_s=3600.0):
    """assess() for the installed environment and this machine's GPU, cached per environment (re-probed when the
    environment changes, e.g. after scripts/setup_splat_env.py, or after max_age_s)."""
    from namma.recon import hardware
    python = Path(python)
    gpu_info = gpu_info if gpu_info is not None else hardware.detect_gpus()
    if not python.exists():
        return assess(None, gpu_info)
    cfg = python.parent.parent / "pyvenv.cfg"
    stamp = (str(python), (cfg if cfg.exists() else python).stat().st_mtime)
    with _LOCK:
        hit = _CACHE.get(stamp)
    if hit is None or time.monotonic() - hit[0] > max_age_s:
        found = probe(python)
        with _LOCK:
            _CACHE.clear()
            hit = _CACHE[stamp] = (time.monotonic(), found)
    return assess(hit[1], gpu_info)


_PENDING = {"thread": None}


def status_nowait(python=SPLAT_PYTHON, gpu_info=None):
    """status() if it is already known for the installed environment, else start finding out in the background and
    return {"ok": None, "reason": "checking ..."} (for the Studio's health poll, which must answer at once)."""
    python = Path(python)
    if not python.exists():
        return status(python, gpu_info)
    cfg = python.parent.parent / "pyvenv.cfg"
    stamp = (str(python), (cfg if cfg.exists() else python).stat().st_mtime)
    with _LOCK:
        known = stamp in _CACHE
    if known:
        return status(python, gpu_info)
    t = _PENDING["thread"]
    if t is None or not t.is_alive():
        _PENDING["thread"] = threading.Thread(target=status, args=(python, gpu_info), daemon=True)
        _PENDING["thread"].start()
    return {"installed": True, "ok": None, "reason": "checking the splat environment"}
