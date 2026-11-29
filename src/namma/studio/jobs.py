"""Start, observe, cancel and resume worker processes. One heavy reconstruction at a time.

The single-job rule protects the laptop's RAM (Phase 12: D-01 / D-04 memory crashes): a second
reconstruction request is refused with a clear message instead of being started in parallel.
A run whose worker died (closed laptop, crash) is reported as "interrupted" and can be resumed.
"""
import os
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from datetime import datetime, timezone
from threading import Lock

import psutil

from namma import PROJECT_ROOT
from namma.core import timefmt
from namma.core.jsonio import load_strict, write_json
from namma.studio.profiles import config_sha256, get_profile

QUEUE_FILE = "queued.json"      # in <run>/65_splat: start the photoreal view when the reconstruction succeeds
FLAGS = (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0))


def comparison_work(project, run_id):
    key = sha256(str(project.resolve()).encode()).hexdigest()
    return PROJECT_ROOT / "scratch" / "appearance-trials" / "jobs" / key / run_id


def _comparison_active(work, state):
    if state.get("status") == "running":
        return _alive(state.get("pid"))
    if state.get("status") != "starting":
        return False
    launch = work / "launch.json"
    if launch.is_file():
        launched = load_strict(launch)
        if launched["request"] == state.get("request"):
            return _alive(launched["pid"])
    # Parent process may still be writing the child's PID.
    return (datetime.now(timezone.utc) - timefmt.parse(state["started_at"])).total_seconds() < 30


@contextmanager
def _gpu_launch(store_root):
    """Serialize the busy check and PID handoff across local Studio processes."""
    lock_path = comparison_work(store_root, "gpu-launch.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise JobError("JOB-BUSY", "Another Studio job is starting.") from exc
        yield


class JobError(RuntimeError):
    def __init__(self, code, message, status=409):
        super().__init__(message)
        self.code, self.status = code, status


def _alive(pid):
    try:
        p = psutil.Process(int(pid))
        if not (p.is_running() and p.status() != psutil.STATUS_ZOMBIE):
            return False
        # Guard against PID recycling on Windows: ensure process is python or reconstruction tool
        name = p.name().lower()
        valid = ("python", "colmap", "openmvs", "densify", "reconstruct", "texture")
        return any(v in name for v in valid)
    except (psutil.Error, ValueError, TypeError):
        return False


def _spawn(args, log_path):
    env = dict(os.environ, PYTHONPATH=str(PROJECT_ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTHONIOENCODING="utf-8")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "ab")
    return subprocess.Popen([sys.executable, "-m", "namma.studio.worker", *args], stdout=log, stderr=subprocess.STDOUT,
                            cwd=str(PROJECT_ROOT), env=env, creationflags=FLAGS)


class JobManager:
    def __init__(self, store):
        self.store = store
        self._splat_launch_lock = Lock()

    # ----------------------------------------------------------------- capture check
    def start_ingest(self, project_id, max_frames=None):
        if max_frames is None:
            from namma.recon import hardware
            max_frames = hardware.resources().max_images
        d = self.store.path(project_id)
        st = d / "capture" / "ingest_status.json"
        if st.exists():
            s = load_strict(st)
            if s.get("status") == "running" and _alive(s.get("pid")):
                raise JobError("INGEST-RUNNING", "The capture check is already running.")
        self.store.clear_capture(project_id)
        write_json(st, {"status": "starting", "started_at": timefmt.now_iso(), "label": "Starting", "fraction": 0})
        p = _spawn(["ingest", "--project-dir", str(d), "--max-frames", str(max_frames)], d / "capture" / "ingest_worker.log")
        return {"pid": p.pid}

    def ingest_status(self, project_id):
        d = self.store.path(project_id)
        st = d / "capture" / "ingest_status.json"
        s = load_strict(st) if st.exists() else {"status": "not_started"}
        if s.get("status") in ("running", "starting") and s.get("pid") and not _alive(s["pid"]):
            s["status"] = "error"
            s["error"] = "The capture check stopped unexpectedly; run it again."
        rep = d / "capture" / "capture_report.json"
        if s.get("status") == "done" and rep.exists():
            s["report"] = load_strict(rep)
        return s

    # ----------------------------------------------------------------- photoreal view (Gaussian splat of an import)
    def splat_status(self, project_id, run_id):
        work = self.store.run_dir(project_id, run_id) / "65_splat"
        st = work / "status.json"
        comparison = comparison_work(self.store.path(project_id), run_id) / "status.json"
        if comparison.is_file() and (not st.exists() or comparison.stat().st_mtime_ns > st.stat().st_mtime_ns):
            st = comparison
        s = load_strict(st) if st.exists() else {"status": "not_started"}
        if st == comparison and s.get("status") in ("running", "starting") and not _comparison_active(st.parent, s):
            s.update(status="error", error="The private comparison stopped. Run it again to resume a compatible checkpoint.")
        if s.get("status") in ("running", "starting") and s.get("pid") and not _alive(s["pid"]):
            s["status"] = "error"
            s["error"] = "The photoreal training stopped unexpectedly; start it again."
        from namma.studio.splat import available, find_keyframes_zip
        ok, why = available()
        run_d = self.store.run_dir(project_id, run_id)
        has_kf = find_keyframes_zip(self.store.path(project_id)) is not None
        has_sfm = (run_d / "30_undistorted" / "images").is_dir() and (run_d / "70_frame" / "frame.json").is_file()
        s["available"] = ok and (has_kf or has_sfm)
        s["unavailable_reason"] = why or (None if s["available"] else
                                          "No photo keyframes or reconstruction cameras available for this space.")
        s["queued"] = (work / QUEUE_FILE).exists()
        project = self.store.path(project_id)
        native = project / "capture/nammacap/manifest.json"
        if ok and native.is_file() and self.store.get(project_id).get("splat_options", {}).get("native_baseline") is True:
            manifest = load_strict(native)
            if manifest.get("depth", {}).get("available"):
                s["native_frames"] = [c["id"] for c in manifest["coordinate_frames"]]
        s["can_queue"] = ok
        metadata = run_d / "60_texture/splat.json"
        s["can_compare_appearance"] = bool(ok and has_kf and metadata.is_file()
            and (run_d / "90_package/scene/splat.spz").is_file()
            and load_strict(metadata).get("poses") == "Polycam LiDAR scan, arkit poses")
        return s

    def queue_splat(self, project_id, run_id):
        """Make the photoreal view automatically once this run's reconstruction succeeds. A run that already
        succeeded starts now; a failed / cancelled run keeps the request, so Resume still makes it afterwards."""
        from namma.studio.splat import available
        ok, why = available()
        if not ok:
            raise JobError("SPLAT-UNAVAILABLE", why, 400)
        status = self.run_status(project_id, run_id)["status"]
        if status == "succeeded":
            return {"queued": False, **self.start_splat(project_id, run_id)}
        work = self.store.run_dir(project_id, run_id) / "65_splat"
        s = self.splat_status(project_id, run_id)
        if s.get("status") in ("running", "starting"):
            raise JobError("SPLAT-RUNNING", "The photoreal view is already being made.")
        work.mkdir(parents=True, exist_ok=True)
        write_json(work / QUEUE_FILE, {"queued_at": timefmt.now_iso(), "run_status": status})
        return {"queued": True}

    def unqueue_splat(self, project_id, run_id):
        (self.store.run_dir(project_id, run_id) / "65_splat" / QUEUE_FILE).unlink(missing_ok=True)
        return {"queued": False}

    def start_splat(self, project_id, run_id, *, native_frame=None, compare_appearance=False):
        with self._splat_launch_lock, _gpu_launch(self.store.root):
            return self._launch_splat(project_id, run_id, native_frame, compare_appearance)

    def _launch_splat(self, project_id, run_id, native_frame, compare_appearance):
        s = self.splat_status(project_id, run_id)
        if compare_appearance and not s.get("can_compare_appearance"):
            raise JobError("APPEARANCE-INPUT", "This trial requires a packaged LiDAR splat with known ARKit poses.", 400)
        if s.get("status") in ("running", "starting"):
            raise JobError("SPLAT-RUNNING", "The photoreal view is already being made.")
        if native_frame is not None:
            from namma.studio.splat import available
            manifest = self.store.path(project_id) / "capture/nammacap/manifest.json"
            if type(native_frame) is not int or not manifest.is_file():
                raise JobError("NATIVE-INPUT", "Select a coordinate frame from an imported native capture.", 400)
            if native_frame not in s.get("native_frames", []):
                raise JobError("NATIVE-FRAME", "Enable the native baseline and select an available LiDAR coordinate frame.", 400)
            ok, why = available()
            if not ok:
                raise JobError("SPLAT-UNAVAILABLE", why, 400)
        elif not s["available"]:
            raise JobError("SPLAT-UNAVAILABLE", s["unavailable_reason"], 400)
        act = self.active()
        if act:
            raise JobError("JOB-BUSY", f"A reconstruction is running ({act[0]}); the photoreal training uses the same "
                                       "GPU and memory - wait for it to finish.")
        for proj in self.store.list():                         # one GPU training at a time
            for r in proj.get("runs", []):
                st = self.store.root / proj["project_id"] / "runs" / r["run_id"] / "65_splat" / "status.json"
                if st.exists():
                    o = load_strict(st)
                    if o.get("status") == "running" and _alive(o.get("pid")):
                        raise JobError("JOB-BUSY", "Another photoreal view is being made; wait for it to finish.")
        work = comparison_work(self.store.path(project_id), run_id) if compare_appearance else self.store.run_dir(project_id, run_id) / "65_splat"
        work.mkdir(parents=True, exist_ok=True)
        import uuid
        request = uuid.uuid4().hex
        if compare_appearance:
            (work/"CANCEL").unlink(missing_ok=True)
        write_json(work / "status.json", {"status": "starting", "started_at": timefmt.now_iso(), "label": "Starting",
                                          "fraction": 0, "comparison": compare_appearance, "request": request})
        extra = ["--native-frame", str(native_frame)] if native_frame is not None else []
        if compare_appearance:
            extra.append("--compare-appearance")
        try:
            p = _spawn(["splat", "--project-dir", str(self.store.path(project_id)), "--run", run_id, *extra],
                       work / "worker.log")
        except OSError as exc:
            write_json(work / "status.json", {"status": "error", "error": str(exc)})
            raise JobError("SPLAT-LAUNCH", f"Could not start the appearance worker: {exc}") from exc
        if compare_appearance:
            write_json(work/"launch.json", {"request": request, "pid": p.pid})
        return {"pid": p.pid}

    def cancel_splat(self, project_id, run_id):
        work = self.store.run_dir(project_id, run_id) / "65_splat"
        if self.splat_status(project_id, run_id).get("comparison"):
            work = comparison_work(self.store.path(project_id), run_id)
        work.mkdir(parents=True, exist_ok=True)
        (work / "CANCEL").write_text("cancel", encoding="utf-8")
        return {"cancel_requested": True}

    # ----------------------------------------------------------------- reconstruction
    def active(self):
        """(project_id, run_id) of the reconstruction that is running now (Studio worker or CLI), or None."""
        for proj in self.store.list():
            for r in proj.get("runs", []):
                d = self.store.root / proj["project_id"] / "runs" / r["run_id"]
                trial = comparison_work(d.parent.parent, r["run_id"]) / "status.json"
                if trial.is_file():
                    state = load_strict(trial)
                    if _comparison_active(trial.parent, state):
                        return proj["project_id"], r["run_id"]
                st = load_strict(d / "run.json") if (d / "run.json").exists() else {}
                w = load_strict(d / "worker.json") if (d / "worker.json").exists() else {}
                pids = [x for x in (st.get("pid"), w.get("pid")) if x]
                if st.get("status", "queued" if w else None) in ("running", "queued") and any(_alive(x) for x in pids):
                    return proj["project_id"], r["run_id"]
        return None

    def start_run(self, project_id, profile):
        with self._splat_launch_lock, _gpu_launch(self.store.root):
            return self._launch_run(project_id, profile)

    def _launch_run(self, project_id, profile):
        d = self.store.path(project_id)
        rep = d / "capture" / "capture_report.json"
        rep_doc = load_strict(rep) if rep.exists() else None
        if not rep_doc or rep_doc.get("status") != "ready" or rep_doc.get("stats", {}).get("inputs_accepted", 0) < 2:
            raise JobError("CAPTURE-NOT-READY", "Check the capture first; it must have usable photos or video frames.", 400)
        act = self.active()
        if act:
            raise JobError("JOB-BUSY", f"Another reconstruction is running ({act[0]}). This laptop runs one at a time "
                                       "to stay within memory; wait for it to finish or cancel it.")
        cfg = get_profile(profile)
        run_id = self.store.new_run_id(project_id)
        proj = self.store.get(project_id)
        proj["runs"].append({"run_id": run_id, "profile": profile, "created_at": timefmt.now_iso(),
                             "config_sha256": config_sha256(cfg)})
        self.store.save(proj)
        run_dir = d / "runs" / run_id
        run_dir.mkdir(parents=True)
        p = _spawn(["reconstruct", "--project-dir", str(d), "--run", run_id, "--profile", profile],
                   run_dir / "logs" / "worker.log")
        write_json(run_dir / "worker.json", {"pid": p.pid, "started_at": timefmt.now_iso(), "profile": profile})
        return {"run_id": run_id, "pid": p.pid}

    def resume_run(self, project_id, run_id):
        run_dir = self.store.run_dir(project_id, run_id)
        st = self.run_status(project_id, run_id)
        if st["status"] in ("running", "queued"):
            raise JobError("RUN-RUNNING", "This run is still running.")
        if st["status"] == "succeeded":
            raise JobError("RUN-DONE", "This run already finished.")
        act = self.active()
        if act:
            raise JobError("JOB-BUSY", f"Another reconstruction is running ({act[0]}).")
        profile = st.get("profile") or "standard"
        (run_dir / "CANCEL").unlink(missing_ok=True)
        p = _spawn(["reconstruct", "--project-dir", str(self.store.path(project_id)), "--run", run_id,
                    "--profile", profile], run_dir / "logs" / "worker.log")
        write_json(run_dir / "worker.json", {"pid": p.pid, "started_at": timefmt.now_iso(), "profile": profile})
        return {"run_id": run_id, "pid": p.pid}

    def cancel_run(self, project_id, run_id):
        run_dir = self.store.run_dir(project_id, run_id)
        (run_dir / "CANCEL").write_text(timefmt.now_iso(), encoding="utf-8")
        return {"cancel_requested": True}

    def run_status(self, project_id, run_id):
        run_dir = self.store.run_dir(project_id, run_id)
        st_path = run_dir / "run.json"
        st = load_strict(st_path) if st_path.exists() else {"run_id": run_id, "status": "queued", "stages": [],
                                                            "progress": 0}
        w = run_dir / "worker.json"
        pids = [x for x in (st.get("pid"), load_strict(w).get("pid") if w.exists() else None) if x]
        if st.get("status") in ("running", "queued") and pids and not any(_alive(x) for x in pids):
            if (run_dir / "run.json").exists() or not w.exists() or (timefmt.parse(timefmt.now_iso()) - timefmt.parse(
                    load_strict(w)["started_at"])).total_seconds() > 60:
                st["status"] = "interrupted"
                st["error"] = {"stage": (st.get("current") or {}).get("stage"),
                               "message": "Processing stopped unexpectedly (the worker is no longer running).",
                               "hint": "Press Resume: completed steps are kept and processing continues."}
        if w.exists():
            st["profile"] = st.get("profile") or load_strict(w).get("profile")
        return st

    def tail_log(self, project_id, run_id, lines=60):
        run_dir = self.store.run_dir(project_id, run_id)
        logs = sorted((run_dir / "logs").glob("*.log"), key=lambda p: p.stat().st_mtime)
        if not logs:
            return {"file": None, "lines": []}
        last = logs[-1]
        with open(last, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 20000))
            text = f.read().decode("utf-8", "replace")
        return {"file": last.name, "lines": text.splitlines()[-lines:]}
