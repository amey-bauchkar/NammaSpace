"""Worker process for long Studio tasks (keeps the web server responsive and survives page reloads).

    python -m namma.studio.worker ingest      --project-dir <dir> [--max-frames 200]
    python -m namma.studio.worker reconstruct --project-dir <dir> --run <run_id> --profile preview|standard
    python -m namma.studio.worker splat       --project-dir <dir> --run <run_id>     (photoreal view, imports)
"""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from namma.core import timefmt
from namma.core.jsonio import write_json


def task_ingest(a):
    from namma.capture.ingest import ingest_capture
    d = Path(a.project_dir)
    st = d / "capture" / "ingest_status.json"
    state = {"status": "running", "pid": os.getpid(), "started_at": timefmt.now_iso(), "label": "Starting", "fraction": 0}
    write_json(st, state)

    def progress(label, frac):
        state.update(label=label, fraction=round(frac, 3))
        write_json(st, state)
    try:
        from namma.capture import polycam_report
        if polycam_report.find_raw_zip(d) is not None:           # Polycam LiDAR scan: its own capture report
            rep = polycam_report.build_report(d, progress=progress)
            state.update(status="done", result=rep["status"], ended_at=timefmt.now_iso(), fraction=1)
            write_json(st, state)
            return 0
        title = json.loads((d / "project.json").read_text(encoding="utf-8")).get("title", "")
        rep = ingest_capture(d, max_frames=a.max_frames, venue_label=title, progress=progress)
        state.update(status="done", result=rep["status"], ended_at=timefmt.now_iso(), fraction=1)
    except Exception as e:
        (d / "capture").mkdir(parents=True, exist_ok=True)
        (d / "capture" / "ingest_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        state.update(status="error", error=f"{e.__class__.__name__}: {e}", ended_at=timefmt.now_iso())
    write_json(st, state)
    return 0 if state["status"] == "done" else 1


def task_reconstruct(a):
    from namma.studio.pipeline import run_pipeline
    from namma.studio.profiles import get_profile
    cfg = get_profile(a.profile)
    run_dir = Path(a.project_dir) / "runs" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "worker.json", {"pid": os.getpid(), "started_at": timefmt.now_iso(), "profile": a.profile})
    st = run_pipeline(a.project_dir, a.run, cfg, stop_after=a.stop_after)
    print(json.dumps({"status": st["status"], "error": st.get("error")}, indent=1))
    if st["status"] != "succeeded":
        return 1
    if not a.stop_after:
        start_queued_splat(a)
    return 0


def start_queued_splat(a):
    """Photoreal view queued for this run (JobManager.queue_splat): train it now, in this process, so the GPU is free
    of the reconstruction. Only after a successful full run; the request is kept otherwise (Resume makes it later).
    -> splat exit code, or None when nothing was queued."""
    from namma.core.jsonio import load_strict
    from namma.studio.jobs import QUEUE_FILE, _alive
    proj = Path(a.project_dir)
    marker = proj / "runs" / a.run / "65_splat" / QUEUE_FILE
    if not marker.exists():
        return None
    for st in proj.parent.glob("*/runs/*/65_splat/status.json"):     # one GPU training at a time
        try:
            o = load_strict(st)
        except Exception:                                           # noqa: BLE001 - an unreadable status is no job
            continue
        if o.get("status") in ("running", "starting") and _alive(o.get("pid")):
            write_json(marker.parent / "status.json",
                       {"status": "error", "ended_at": timefmt.now_iso(),
                        "error": "The queued photoreal view did not start: another one was being made. Start it again."})
            marker.unlink(missing_ok=True)
            return 1
    marker.unlink(missing_ok=True)
    print("starting the queued photoreal view", flush=True)
    return task_splat(a)


def task_splat(a):
    from namma.studio.splat import make_photoreal
    work = Path(a.project_dir) / "runs" / a.run / "65_splat"
    comparison = getattr(a, "compare_appearance", False)
    if comparison:
        from namma.studio.jobs import comparison_work
        work = comparison_work(Path(a.project_dir), a.run)
    work.mkdir(parents=True, exist_ok=True)
    st = work / "status.json"
    cancel = work / "CANCEL"
    if not comparison:
        cancel.unlink(missing_ok=True)
    state = {"status": "running", "pid": os.getpid(), "started_at": timefmt.now_iso(), "label": "Starting",
             "fraction": 0, "comparison": comparison}
    write_json(st, state)

    def progress(label, frac):
        state.update(label=label, fraction=round(frac, 3))
        write_json(st, state)
    try:
        if comparison:
            import uuid
            import re
            from namma import PROJECT_ROOT
            from namma.core.jsonio import load_strict
            from namma.recon.runner import run_step
            from namma.studio.splat import SPLAT_PYTHON
            private = PROJECT_ROOT / "scratch" / "appearance-trials" / uuid.uuid4().hex
            progress("Comparing the shipped splat and private GPU candidates", .05)

            def training_progress(line):
                step = re.search(r"step (\d+)/(\d+) loss", line)
                if step:
                    done, total = map(int, step.groups())
                    progress(f"Training private candidate, step {done:,} of {total:,}", .1 + .7*done/total)

            try:
                run_step("appearance_trial", [SPLAT_PYTHON, PROJECT_ROOT/"scripts/splat/scan_challenger.py",
                         a.project_dir, a.run, private, "--high-quality", "--checkpoint-dir", work/"checkpoints"],
                         private.parent/(private.name+"-logs"), timeout_s=7*3600, cancel_file=cancel,
                         follow=(private, "training*.log"), on_line=training_progress)
            except Exception as exc:
                failure = private/"failure.json"
                if failure.is_file():
                    raise RuntimeError(load_strict(failure)["error"]) from exc
                raise
            result = load_strict(private/"result.json")
            progress("Checking the exported candidates at fixed Studio viewpoints", .85)
            run_step("appearance_browser", [sys.executable, PROJECT_ROOT/"scripts/browser/appearance_comparison.py",
                     a.project_dir, a.run, private, private/"browser"], private.parent/(private.name+"-logs"),
                     timeout_s=1800, cancel_file=cancel)
            trained = result["pilot"]
            decision = trained["development_decision"] if trained["surface_decision"] == "pass" else trained["surface_decision"]
            state["result"] = {"kind": "private_appearance_trial", "decision": result["decision"],
                               "trained_delta_db": result["pilot"]["mean_delta_db"],
                               "regional_delta_db": result.get("mean_delta_db"),
                               "training_decision": decision,
                               "experiment": private.name}
        elif getattr(a, "native_frame", None) is not None:
            from namma.studio.native_job import train_native
            state["result"] = train_native(a.project_dir, a.run, a.native_frame, progress, cancel)
        else:
            state["result"] = make_photoreal(a.project_dir, a.run, progress=progress, cancel_file=cancel)
        state.update(status="done", ended_at=timefmt.now_iso(), fraction=1)
    except Exception as e:
        (work / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        cancelled = cancel.exists()
        state.update(status="cancelled" if cancelled else "error", ended_at=timefmt.now_iso(),
                     error=None if cancelled else f"{e}")
    write_json(st, state)
    return 0 if state["status"] == "done" else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["ingest", "reconstruct", "splat"])
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--run")
    ap.add_argument("--profile", default="standard")
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--stop-after")
    ap.add_argument("--native-frame", type=int)
    ap.add_argument("--compare-appearance", action="store_true")
    a = ap.parse_args(argv)
    return {"ingest": task_ingest, "reconstruct": task_reconstruct, "splat": task_splat}[a.task](a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
