"""Install the gsplat training environment (tools/splat-env) that this computer's NVIDIA GPU needs.

    python scripts/setup_splat_env.py             # check; install, or replace an environment that cannot drive this GPU
    python scripts/setup_splat_env.py --check     # only report
    python scripts/setup_splat_env.py --dry-run   # print the commands without running them
    python scripts/setup_splat_env.py --rebuild   # install again even if the current one works

GTX 10 to RTX 40 series ("cu124"): PyTorch 2.4.1 for CUDA 12.4 and gsplat's ready-built 1.5.3 wheel (requirements-
splat.txt). About 2.5 GB of downloads, no compiler, a few minutes.

RTX 50 series, e.g. an RTX 5050 / 5060 laptop ("cu128"): PyTorch 2.7.1 for CUDA 12.8 (~3 GB) and gsplat 1.5.3 compiled
from source on this computer (10-30 minutes; gsplat publishes no ready-built version for PyTorch newer than 2.4). The
cu124 build cannot run on these GPUs at all ("no kernel image is available"). Install first:
  1. the latest NVIDIA driver (GeForce Game Ready or Studio),
  2. the CUDA Toolkit 12.8 or 12.9 (not 13: PyTorch 2.7.1 is built with CUDA 12.8)
     https://developer.nvidia.com/cuda-12-8-1-download-archive  (the installer sets CUDA_PATH),
  3. Visual Studio 2022 Build Tools with the "Desktop development with C++" workload
     https://aka.ms/vs/17/release/vs_BuildTools.exe

An existing environment that cannot drive this GPU is kept, renamed to tools/splat-env-<build> (e.g. splat-env-cu124).
uv 0.9.5 (the installer, 20 MB, fetched into tools/uv and checked against GitHub's published SHA-256 when missing),
Python 3.10 and the packages go into tools/ (uv's folders: tools/uv/python, tools/uv/cache); nothing system-wide.
Afterwards the Studio picks the new environment up by itself; check with: python scripts/hw_diag.py --splat-smoke
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from _bootstrap import ROOT

from namma.recon import hardware, splat_env

TOOLS = ROOT / "tools"
UV = TOOLS / "uv" / "uv.exe"
UV_URL = "https://github.com/astral-sh/uv/releases/download/0.9.5/uv-x86_64-pc-windows-msvc.zip"
UV_ZIP = {"file": "uv-x86_64-pc-windows-msvc.zip", "bytes": 20_760_405,          # GitHub's published SHA-256 (0.9.5)
          "sha256": "515dc53d7553f1357d0abc1f70acd921fbb9e30230b1d9a08737236daa6ee920"}
GSPLAT_INDEX = "https://docs.gsplat.studio/whl/gsplat/"
REQUIREMENTS = ROOT / "requirements-splat.txt"


def install_uv(dry):
    """uv 0.9.5 (it installs Python 3.10 and the packages) into tools/uv, checked against GitHub's published SHA-256."""
    print(f"\n== uv 0.9.5 into tools/uv ({UV_ZIP['bytes'] / 2**20:.0f} MB, {UV_URL})", flush=True)
    if dry:
        return
    import setup_tools                          # scripts/setup_tools.py: resumable download, safe unzip
    dl = TOOLS / "downloads" / UV_ZIP["file"]
    dl.parent.mkdir(parents=True, exist_ok=True)
    if not (dl.exists() and dl.stat().st_size == UV_ZIP["bytes"]):
        setup_tools.download(UV_URL, dl, UV_ZIP["bytes"])
    if setup_tools.sha256(dl) != UV_ZIP["sha256"]:
        dl.unlink()
        sys.exit(f"{UV_ZIP['file']}: SHA-256 mismatch, deleted without unpacking; run this script again.")
    UV.parent.mkdir(parents=True, exist_ok=True)
    setup_tools.safe_unzip(dl, UV.parent)
    if not UV.exists():
        sys.exit(f"{UV_ZIP['file']} did not contain uv.exe")


def uv_env():
    return {**os.environ, "UV_PYTHON_INSTALL_DIR": str(TOOLS / "uv" / "python"), "UV_CACHE_DIR": str(TOOLS / "uv" / "cache")}


def common_requirements():
    """requirements-splat.txt without its gsplat line (the RTX 50 route builds gsplat itself), plus the build tools."""
    keep = [ln.split("#")[0].strip() for ln in REQUIREMENTS.read_text(encoding="utf-8").splitlines()]
    return [r for r in keep if r and not r.lower().startswith("gsplat")] + ["ninja", "wheel"]


def find_nvcc(env=None):
    """-> (nvcc path, (major, minor)) of a CUDA Toolkit 12.8+ (but 12.x), or (None, reason)."""
    env = os.environ if env is None else env
    cands = []
    if env.get("CUDA_PATH"):
        cands.append(Path(env["CUDA_PATH"]) / "bin" / "nvcc.exe")
    cands += sorted(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob("v12.*/bin/nvcc.exe"), reverse=True)
    seen = []
    for c in cands:
        if not c.exists() or c in seen:
            continue
        seen.append(c)
        try:
            out = subprocess.run([str(c), "--version"], capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        m = re.search(r"release (\d+)\.(\d+)", out)
        if m and (12, 8) <= (int(m.group(1)), int(m.group(2))) < (13, 0):
            return c, (int(m.group(1)), int(m.group(2)))
    found = ", ".join(str(c.parent.parent.name) for c in seen) or "none"
    return None, f"CUDA Toolkit 12.8 or 12.9 not found (found: {found})"


def find_vcvars():
    """-> path of Visual Studio 2022's vcvars64.bat (C++ build tools), or None."""
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / \
        "Installer" / "vswhere.exe"
    roots = []
    if vswhere.exists():
        try:
            out = subprocess.run([str(vswhere), "-products", "*", "-version", "[17.0,18.0)", "-requires",
                                  "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                                 capture_output=True, text=True, timeout=60).stdout
            roots = [Path(x.strip()) for x in out.splitlines() if x.strip()]
        except (OSError, subprocess.TimeoutExpired):
            roots = []
    for base in (r"C:\Program Files\Microsoft Visual Studio\2022", r"C:\Program Files (x86)\Microsoft Visual Studio\2022"):
        roots += sorted(Path(base).glob("*")) if Path(base).exists() else []
    for r in roots:
        bat = r / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if bat.exists():
            return bat
    return None


def old_route_name(found):
    cuda = (found or {}).get("cuda") or ""
    return "cu" + cuda.replace(".", "") if re.fullmatch(r"\d+\.\d", cuda) else "old"


def plan(route, py, *, nvcc=None, vcvars=None, capability=(12, 0), gsplat_source=None, jobs=4):
    """The commands that build the environment, as (description, argv or cmd-line string, env overrides)."""
    r = splat_env.ROUTES[route]
    steps = [("Python 3.10 for the environment", [str(UV), "python", "install", "3.10"], {}),
             ("empty environment tools/splat-env", [str(UV), "venv", "--python", "3.10", str(splat_env.SPLAT_ENV)], {}),
             (f"PyTorch {r['torch']} ({route})", [str(UV), "pip", "install", "--python", str(py), f"torch=={r['torch']}",
                                                 "--index-url", r["index"]], {})]
    if route == "cu124":
        steps.append(("gsplat 1.5.3 (ready-built) and the trainer's packages",
                      [str(UV), "pip", "install", "--python", str(py), "-r", str(REQUIREMENTS),
                       "--find-links", GSPLAT_INDEX], {}))
        return steps
    steps.append(("the trainer's packages and build tools",
                  [str(UV), "pip", "install", "--python", str(py), *common_requirements()], {}))
    cuda_root = Path(nvcc).parent.parent if nvcc else Path("<CUDA 12.8>")
    arch = f"{capability[0]}.{capability[1]}+PTX"
    source = str(gsplat_source) if gsplat_source else f"gsplat=={r['gsplat']}"
    extra = [] if gsplat_source else ["--no-binary", "gsplat"]
    # a short cache folder: the compiler's object paths inside it must stay under Windows' 260-character limit
    short_cache = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "nsb"
    build = (f'call "{vcvars or "<vcvars64.bat>"}" >nul && "{UV}" pip install --python "{py}" --no-build-isolation '
             f'--reinstall-package gsplat {" ".join(extra)} "{source}"')
    steps.append((f"gsplat {r['gsplat']} compiled for compute capability {arch} (10-30 minutes)", build,
                  {"DISTUTILS_USE_SDK": "1", "TORCH_CUDA_ARCH_LIST": arch, "CUDA_HOME": str(cuda_root),
                   "CUDA_PATH": str(cuda_root), "MAX_JOBS": str(jobs), "BUILD_NO_CUDA": "0",
                   "UV_CACHE_DIR": str(short_cache)}))
    return steps


def run(desc, cmd, extra_env, dry):
    shown = cmd if isinstance(cmd, str) else " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print(f"\n== {desc}\n   {shown}" + (f"\n   env: {extra_env}" if extra_env else ""), flush=True)
    if dry:
        return
    env = {**uv_env(), **extra_env}
    t0 = time.time()
    if isinstance(cmd, str):                    # needs cmd.exe (Visual Studio's vcvars64.bat sets up the compiler)
        p = subprocess.run(f'cmd /d /s /c "{cmd}"', env=env)
    else:
        p = subprocess.run(cmd, env=env)
    if p.returncode != 0:
        hint = ""
        if desc.startswith("gsplat"):
            hint = ("\nIf the compiler stopped on a missing header (e.g. glm/glm.hpp), build from a git checkout instead:\n"
                    "  git clone --recursive --branch v1.5.3 https://github.com/nerfstudio-project/gsplat C:\\gsplat-src\n"
                    "  python scripts/setup_splat_env.py --rebuild --gsplat-source C:\\gsplat-src\n"
                    "If nvcc rejected the Visual Studio version, install Visual Studio 2022 Build Tools (not a newer one).")
        sys.exit(f"FAILED ({desc}), exit code {p.returncode}. Fix the cause and run this script again (it starts over "
                 f"in a fresh tools/splat-env; the previous environment stays in tools/).{hint}")
    print(f"   done in {time.time() - t0:.0f} s", flush=True)


def report(st):
    print(f"GPU:   {st['gpu'] or 'no NVIDIA GPU found'}"
          + (f" (compute capability {st['compute_capability']}, needs the {st['route_needed']} build)" if st['gpu'] else ""))
    if st["installed"]:
        print(f"Env:   tools/splat-env: PyTorch {st.get('torch')}, gsplat {st.get('gsplat')}")
    print(f"State: {'OK - ' if st['ok'] else 'NOT READY - '}{st['reason']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="only report")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, change nothing")
    ap.add_argument("--rebuild", action="store_true", help="install again even if the current environment works")
    ap.add_argument("--route", choices=sorted(splat_env.ROUTES), help="force a build (default: what this GPU needs)")
    ap.add_argument("--gsplat-source", help="cu128: build gsplat from this folder (a git checkout of gsplat v1.5.3 "
                                            "with --recursive submodules) instead of the PyPI source release")
    ap.add_argument("--jobs", type=int, default=max(1, min(6, (os.cpu_count() or 4) // 2)),
                    help="parallel compiler jobs for the gsplat build (each can take 1-2 GB of RAM)")
    a = ap.parse_args(argv)
    if sys.platform != "win32" and not (a.check or a.dry_run):
        sys.exit("This script sets up Windows. On Linux install PyTorch and gsplat for your CUDA version "
                 "(requirements-splat.txt lists the other packages).")
    gpu = hardware.detect_gpus()
    st = splat_env.status(gpu_info=gpu)
    report(st)
    if a.check:
        return 0 if st["ok"] else 1
    if st["ok"] and not a.rebuild and not a.route:
        print("\nNothing to do: the installed environment runs on this GPU.")
        return 0
    route = a.route or st["route_needed"]
    if route is None:
        sys.exit("\nNo NVIDIA GPU was found (nvidia-smi). Install the NVIDIA driver first, or pass --route cu124 / "
                 "cu128 to install for a GPU this computer does not have.")
    cap = splat_env.parse_capability(st.get("compute_capability")) or (12, 0)
    nvcc = vcvars = None
    if route == "cu128":
        nvcc, why = find_nvcc()
        vcvars = find_vcvars()
        missing = []
        if nvcc is None:
            missing.append(f"- {why}: install the CUDA Toolkit 12.8 or 12.9 "
                           "(https://developer.nvidia.com/cuda-12-8-1-download-archive), then open a new terminal")
        if vcvars is None:
            missing.append("- Visual Studio 2022 C++ build tools not found: install Build Tools for Visual Studio 2022 "
                           "with 'Desktop development with C++' (https://aka.ms/vs/17/release/vs_BuildTools.exe)")
        if missing and not a.dry_run:
            sys.exit("\nThe RTX 50 build compiles gsplat on this computer and needs:\n" + "\n".join(missing))
        if nvcc:
            print(f"CUDA:  {nvcc}")
        if vcvars:
            print(f"MSVC:  {vcvars}")
        if cap < (10, 0):
            cap = (12, 0)                      # forced cu128 on an older GPU: still build the RTX 50 code
    if not UV.exists():
        install_uv(a.dry_run)
    py = splat_env.SPLAT_PYTHON
    steps = plan(route, py, nvcc=nvcc, vcvars=vcvars, capability=cap, gsplat_source=a.gsplat_source, jobs=a.jobs)
    if splat_env.SPLAT_ENV.exists():
        keep = TOOLS / f"splat-env-{old_route_name(splat_env.probe())}"
        if keep.exists():
            keep = keep.with_name(keep.name + time.strftime("-%Y%m%d-%H%M%S"))
        print(f"\n== keep the current environment as {keep.relative_to(ROOT)}")
        if not a.dry_run:
            try:
                splat_env.SPLAT_ENV.rename(keep)
            except OSError as e:
                sys.exit(f"Cannot rename tools/splat-env ({e}): close the Studio and any running training, then run "
                         "this script again.")
    for desc, cmd, extra in steps:
        run(desc, cmd, extra, a.dry_run)
    if a.dry_run:
        print("\n(dry run: nothing was changed)")
        return 0
    st = splat_env.status(gpu_info=gpu)
    report(st)
    if not st["ok"]:
        sys.exit("The new environment cannot drive this GPU (see above).")
    print("\nGPU test: rendering 2,000 splats with gsplat ...", flush=True)
    sm = splat_env.smoke()
    print(f"GPU test: {'passed' if sm.get('ok') else 'FAILED'} {sm}")
    return 0 if sm.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
