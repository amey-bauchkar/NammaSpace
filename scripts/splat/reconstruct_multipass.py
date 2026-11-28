"""One command from Polycam 'Images' zips (one or more passes of one space) to a trained splat.

    set NAMMA_CUDA_DLL_DIRS=<CUDA 12.x bin>;<torch\\lib with cuDNN>        (COLMAP's ALIKED / LightGlue on the GPU)
    python scripts/splat/reconstruct_multipass.py PASS1.zip [PASS2.zip ...] --work DIR [--train]

Steps (each skipped when its output already exists in DIR): ARKit anchor poses and pass alignment, feature matching,
LiDAR loop closure + pose graph, bundle adjustment, trainer inputs, and with --train the splat itself (the settings
chosen on the lab capture, docs/execution/). Needs scipy and COLMAP (scripts/setup_tools.py --cuda).
DIR holds personal capture data: keep it out of version control.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from namma.capture import multipass as mp  # noqa: E402
from namma.core.jsonio import write_json  # noqa: E402

MIN_CONNECTED = 0.95                                          # share of photos in the largest verified component


def dump(path, poses):
    write_json(path, {n: np.round(T, 9).tolist() for n, T in poses.items()})


def load(path):
    return {n: np.array(T) for n, T in json.loads(path.read_text()).items()}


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
    a = ap.parse_args(argv)
    work = a.work
    work.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(m, flush=True)
    with mp.Passes(a.zips) as passes:
        for s, (T, fit) in mp.align_passes(passes).items():
            log(f"pass {s} placed in pass 1's frame: {fit:.0%} of it within 10 cm")
        skip = set(a.exclude.read_text().split()) if a.exclude else set()
        names = [n for n in passes.views if n not in skip]
        db = work / "database.db"
        if not db.exists():
            mp.match(passes, names, work)
        components = mp.graph_components(db)
        log(f"verified match graph: largest component {components[0]} of {len(names)}")
        if components[0] < MIN_CONNECTED * len(names):
            raise SystemExit("the photos do not connect into one space: not enough overlap between areas / passes")
        mp.write_photos(passes, names, work / "images")
        if not (work / "poses_graph.json").exists():
            poses, report = mp.solve(passes, names, db, progress=log)
            dump(work / "poses_graph.json", poses)
            write_json(work / "poses_graph.report.json", report)
        if not (work / "poses.json").exists():
            poses, stats = mp.bundle(passes, load(work / "poses_graph.json"), db, work / "images", work / "bundle",
                                     progress=log)
            dump(work / "poses.json", poses)
            write_json(work / "poses.report.json", stats)
        poses = load(work / "poses.json")
        inputs = work / "train"
        if not (inputs / "model" / "points3D.txt").exists():
            n = mp.write_inputs(passes, poses, names, inputs, voxel=a.voxel, max_points=a.max_points)
            log(f"trainer inputs: {len(names)} photos, {n} start points -> {inputs}")
    if a.train:
        from namma.studio.splat_claude import SPLAT_PYTHON, TRAINER
        cmd = [str(SPLAT_PYTHON), "-u", "-W", "ignore", str(TRAINER), "--model", str(inputs / "model"), "--images",
               str(inputs / "images"), "--depth-dir", str(inputs / "depth"), "--out", str(work / "room.ply"),
               "--iters", str(a.iters), "--cap", str(a.cap), "--max-side", "1024", "--strategy", "default",
               "--opacity-reg", "0", "--scale-reg", "0", "--sparse-cams", "--pose-opt", "--appearance",
               "--depth-weight", "1.0", "--reset-every", str(10**6), "--eval-pose-steps", "0", "--sh-degree", "1",
               "--checkpoint-every", "4000", *a.train_args.split()]
        log(" ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
