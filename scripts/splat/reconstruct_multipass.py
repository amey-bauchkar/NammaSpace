"""One command from Polycam 'Images' zips (one or more passes of one space) to a trained splat.

    set NAMMA_CUDA_DLL_DIRS=<CUDA 12.x bin>;<torch\\lib with cuDNN>        (COLMAP's ALIKED / LightGlue on the GPU)
    python scripts/splat/reconstruct_multipass.py PASS1.zip [PASS2.zip ...] --work DIR [--train]
        [--exclude HELD.txt --check DEV.txt --afe]

Steps (each skipped when its output already exists in DIR): ARKit anchor poses and pass alignment, feature matching,
LiDAR loop closure + pose graph, bundle adjustment (kept only if it keeps the metric scale), trainer inputs, held-out
check photos, with --train the splat itself (the settings chosen on the lab capture, docs/execution/) and with --afe the
regional repair pass (scripts/splat/afe_run.py). Needs scipy and COLMAP (scripts/setup_tools.py --cuda).
Polycam "raw data" zips work too (they carry anchor_updates/).
DIR holds personal capture data: keep it out of version control.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from namma.capture import multipass as mp  # noqa: E402

MIN_CONNECTED = 0.95                                          # share of photos in the largest verified component



def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zips", nargs="+", type=Path)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, help="photo names (s<pass>/<id>.jpg) never used for matching or training")
    ap.add_argument("--voxel", type=float, default=0.01)
    ap.add_argument("--max-points", type=int, default=2_400_000)
    ap.add_argument("--train", action="store_true", help="train the splat; run the same command again after an "
                    "interruption and it resumes from its last checkpoint")
    ap.add_argument("--iters", type=int, default=80_000)
    ap.add_argument("--cap", type=int, default=3_200_000, help="maximum splats (this recipe peaked at 6.4 GB of an "
                    "8 GB card on the 170 m2 lab)")
    ap.add_argument("--train-args", default="", help="extra train_splat.py arguments, space separated")
    ap.add_argument("--sh-degree", type=int, default=1, help="view-dependent colour detail, 0-3 (3 needs ~2x the "
                    "GPU memory of 1; the 170 m2 lab peaked at 6.5 GB with 3)")
    ap.add_argument("--fast-turn-percentile", type=float, default=85.0, help="leave out photos turned faster than "
                    "this percentile (rolling-shutter skew); 100 keeps all")
    ap.add_argument("--check", type=Path, help="photo names (also in --exclude) placed by their neighbours' corrections; "
                    "they judge AFE repairs and are never trained on")
    ap.add_argument("--afe", action="store_true", help="after training, repair defective regions (scripts/splat/"
                    "afe_run.py); needs --check")
    a = ap.parse_args(argv)
    work = a.work
    work.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(m, flush=True)
    with mp.Passes(a.zips) as passes:
        for s, (T, fit) in mp.align_passes(passes).items():
            log(f"pass {s} placed in pass 1's frame: {fit:.0%} of it within 10 cm")
        skip = set(a.exclude.read_text().split()) if a.exclude else set()
        names = [n for n in passes.views if n not in skip]
        try:
            poses, _ = mp.solve_poses(passes, names, work, progress=log, min_connected=MIN_CONNECTED)
        except ValueError as e:
            raise SystemExit(str(e)) from e
        inputs = work / "train"
        if not (inputs / "model" / "points3D.txt").exists():
            n = mp.write_inputs(passes, poses, names, inputs, voxel=a.voxel, max_points=a.max_points)
            log(f"trainer inputs: {len(names)} photos, {n} start points -> {inputs}")
        check_names = a.check.read_text().split() if a.check else []
        if check_names and not (work / "check" / "model" / "images.txt").exists():
            if set(check_names) & set(names):
                raise SystemExit("--check photos must also be in --exclude (never matched or trained)")
            mp.write_inputs(passes, mp.place(passes, poses, check_names), check_names, work / "check", seeds=False)
            log(f"check photos placed: {len(check_names)} -> {work / 'check'}")
        turns = work / "fast_turns.txt"
        if a.fast_turn_percentile < 100 and not turns.exists():
            fast = mp.fast_turns([(passes.exports[passes.views[n]["pass"] - 1], passes.views[n]["id"],
                                   n.replace("/", "_")) for n in names], a.fast_turn_percentile)
            turns.write_text("".join(f"{n}\n" for n in fast))
            log(f"{len(fast)} fastest-turning photos left out of training")
    if a.train:
        from namma.studio.splat_baseline import SPLAT_PYTHON, TRAINER
        cmd = [str(SPLAT_PYTHON), "-u", "-W", "ignore", str(TRAINER), "--model", str(inputs / "model"), "--images",
               str(inputs / "images"), "--depth-dir", str(inputs / "depth"), "--out", str(work / "room.ply"),
               "--iters", str(a.iters), "--cap", str(a.cap), *mp.TRAIN_RECIPE, "--eval-pose-steps", "0",
               "--sh-degree", str(a.sh_degree), "--checkpoint-every", "4000",
               *(["--exclude", str(turns)] if turns.exists() else []), *a.train_args.split()]
        if not (work / "room.ply").exists():
            log(" ".join(cmd))
            subprocess.run(cmd, check=True)
    if a.afe:
        if not a.check:
            raise SystemExit("--afe needs --check photos to judge its repairs")
        if not (work / "afe" / "ledger.json").exists() or "output" not in json.loads((work / "afe" / "ledger.json").read_text()):
            from namma.studio.splat_baseline import SPLAT_PYTHON
            subprocess.run([str(SPLAT_PYTHON), "-u", "-W", "ignore", str(ROOT / "scripts/splat/afe_run.py"),
                            str(work / "room.ply"), "--train", str(work / "train"), "--check", str(work / "check"),
                            "--out", str(work / "afe")], check=True)


if __name__ == "__main__":
    main()
