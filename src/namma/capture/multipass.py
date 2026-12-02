"""Camera poses for one space captured in one or more Polycam LiDAR passes ('Images' zips).

Why not each pass's ARKit track: it drifts by decimetres over a large space, passes start their own origins, and
ARKit's later corrections (anchor_updates/) are not in cameras/*.json. Steps (each usable on its own):

  load          passes -> views {name: pose (ARKit final anchors), intrinsics}, depth and photo access
  align_passes  every pass into pass 1's frame: gravity-aligned yaw search on top-down wall maps, then ICP
  propose_pairs time neighbours + the most-overlapping revisits within and across passes
  match         COLMAP ALIKED + LightGlue on those pairs, each photo with its own ARKit intrinsics
  solve         metric loop closure from matched LiDAR points + pose graph (namma.capture.loop_closure), two rounds
  bundle        COLMAP triangulation + bundle adjustment from the pose graph (intrinsics fixed), twice
  place         held-out photos by the correction of their time neighbours (their pixels are never used)
  write_inputs  images, COLMAP text model, LiDAR depth maps, dense start points for scripts/splat/train_splat.py

Names are 's<pass>/<keyframe id>.jpg'. Poses are camera->world, ARKit axes (+x right, +y up, -z forward), metres.
location/ in the exports (GPS) is never read.
"""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from namma.capture import loop_closure as lc
from namma.capture import polycam_poses as pp
from namma.capture.polycam_raw import PolycamExport

SEQUENTIAL, SAME_PASS, CROSS_PASS, PAIR_RADIUS_M = 10, 16, 14, 4.0
FEATURES = ("--FeatureExtraction.type", "ALIKED_N16ROT", "--AlikedExtraction.max_num_features", 2048,
            "--AlikedExtraction.min_score", 0.05)


# ------------------------------------------------------------------------------------------------ input
class Passes:
    """Read-only view of the capture zips."""

    def __init__(self, zips):
        self.exports = [PolycamExport(z) for z in zips]
        self.views = {}
        for s, ex in enumerate(self.exports, 1):
            anchors = ex.anchor_poses()
            for k in ex.ids:
                self.views[f"s{s}/{k}.jpg"] = {"pass": s, "id": k, "T": anchors.get(k, ex.raw_pose(k)),
                                               "intr": ex.raw_intrinsics(k), "anchored": k in anchors}

    def close(self):
        for ex in self.exports:
            ex.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def photo(self, name):
        v = self.views[name]
        return self.exports[v["pass"] - 1].raw_photo_bytes(v["id"])

    def depth(self, name, *, min_level=2, max_m=4.0):
        """LiDAR metres on its own grid, 0 where below the confidence level or out of range."""
        v = self.views[name]
        d, c = self.exports[v["pass"] - 1].raw_depth(v["id"])
        return np.where((c >= min_level) & np.isfinite(d) & (d > 0.2) & (d < max_m), np.nan_to_num(d), 0.0)


def _depth_intrinsics(intr, shape):
    h, w = shape
    sx, sy = w / intr["width"], h / intr["height"]
    return intr["fx"] * sx, intr["fy"] * sy, intr["cx"] * sx, intr["cy"] * sy


def _points(depth, intr, T, stride):
    h, w = depth.shape
    v, u = np.mgrid[stride // 2:h:stride, stride // 2:w:stride]
    z = depth[v, u]
    m = z > 0
    fx, fy, cx, cy = _depth_intrinsics(intr, depth.shape)
    P = np.stack([(u[m] + 0.5 - cx) / fx * z[m], -(v[m] + 0.5 - cy) / fy * z[m], -z[m]], 1)
    return P @ T[:3, :3].T + T[:3, 3]


# ------------------------------------------------------------------------------------------------ pass alignment
def _floor_height(P):
    h, e = np.histogram(P[:, 1], bins=400)
    lower = e[:-1] < np.percentile(P[:, 1], 40)
    return float(e[:-1][lower][np.argmax(h[lower])] + (e[1] - e[0]) / 2)


def _voxel(P, size):
    return P[np.unique(np.floor(P / size).astype(np.int64), axis=0, return_index=True)[1]]


def _wall_map(P, floor, cell, origin, shape):
    m = (P[:, 1] > floor + 0.9) & (P[:, 1] < floor + 2.3)
    ij = np.floor((P[m][:, [0, 2]] - origin) / cell).astype(int)
    ok = (ij >= 0).all(1) & (ij < shape).all(1)
    img = np.zeros(shape, np.float32)
    np.add.at(img, (ij[ok, 0], ij[ok, 1]), 1)
    return np.minimum(img, 3) / 3


def _yaw(deg):
    a = np.radians(deg)
    R = np.eye(3)
    R[0, 0] = R[2, 2] = np.cos(a)
    R[0, 2], R[2, 0] = np.sin(a), -np.sin(a)
    return R


def align_clouds(target, source, *, cell=0.08, step_deg=1.0):
    """4x4 placing gravity-aligned `source` points on `target` (both +Y up): yaw + translation search, then ICP.
    -> (T, share of source within 10 cm of target)."""
    from namma.studio.splat_align import _icp
    fa, fb = _floor_height(target), _floor_height(source)
    oa = target[:, [0, 2]].min(0) - 1
    sa = tuple(np.ceil((target[:, [0, 2]].max(0) + 1 - oa) / cell).astype(int))
    ma = _wall_map(target, fa, cell, oa, sa)
    ma -= ma.mean()
    best = None
    for deg in np.arange(0, 360, step_deg):
        Br = source @ _yaw(deg).T
        ob = Br[:, [0, 2]].min(0)
        sb = tuple(np.ceil((Br[:, [0, 2]].max(0) - ob) / cell).astype(int) + 1)
        mb = _wall_map(Br, fb, cell, ob, sb)
        c = fftconvolve(ma, mb[::-1, ::-1], mode="full")
        i, j = np.unravel_index(np.argmax(c), c.shape)
        score = float(c[i, j] / (np.linalg.norm(mb) + 1e-9))
        if best is None or score > best[0]:
            best = (score, deg, oa + (np.array([i, j]) - (np.array(sb) - 1)) * cell - ob)
    _, deg, shift = best
    R, t = _yaw(deg), np.array([shift[0], fa - fb, shift[1]])
    tree = cKDTree(target)
    X = source @ R.T + t
    sample = X[np.random.default_rng(0).choice(len(X), min(len(X), 40_000), replace=False)]
    for radius, iters in ((0.4, 20), (0.2, 20), (0.08, 20)):
        sample, R2, t2 = _icp(sample, target, tree, iters, 70, False, radius)
        R, t = R2 @ R, R2 @ t + t2
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    inside = float((tree.query(source @ R.T + t, workers=-1)[0] < 0.10).mean())
    return T, inside


def align_passes(passes, *, every=3, stride=4):
    """Move every later pass into pass 1's frame (updates view poses in place) -> {pass: (T, fit)}."""
    clouds = {}
    for s in sorted({v["pass"] for v in passes.views.values()}):
        names = sorted(n for n, v in passes.views.items() if v["pass"] == s)[::every]
        clouds[s] = _voxel(np.concatenate([_points(passes.depth(n, max_m=3.0), passes.views[n]["intr"],
                                                   passes.views[n]["T"], stride) for n in names]), 0.04)
    out = {}
    for s in list(clouds)[1:]:
        T, fit = align_clouds(clouds[1], clouds[s])
        if fit < 0.3:
            raise ValueError(f"pass {s} does not overlap pass 1 ({fit:.0%} within 10 cm): a different space?")
        for v in passes.views.values():
            if v["pass"] == s:
                v["T"] = T @ v["T"]
        out[s] = (T, fit)
    return out


# ------------------------------------------------------------------------------------------------ pairs and matching
def propose_pairs(passes, names):
    """Time neighbours in each pass + revisits ranked by how much of one view's LiDAR points the other sees."""
    views = passes.views
    T = np.array([views[n]["T"] for n in names])
    C, F = T[:, :3, 3], -T[:, :3, 2]
    sess = np.array([views[n]["pass"] for n in names])
    K = np.array([[views[n]["intr"][k] for k in ("fx", "fy", "cx", "cy", "width", "height")] for n in names])
    inv = np.linalg.inv(T)
    order = {s: sorted(np.where(sess == s)[0], key=lambda i: int(views[names[i]]["id"])) for s in set(sess.tolist())}
    position = {i: p for idx in order.values() for p, i in enumerate(idx)}
    pairs = set()
    for idx in order.values():
        for a in range(len(idx)):
            pairs.update(tuple(sorted((int(idx[a]), int(b)))) for b in idx[a + 1:a + 1 + SEQUENTIAL])
    for i, n in enumerate(names):
        P = _points(passes.depth(n), views[n]["intr"], T[i], 16)
        cand = np.where((np.linalg.norm(C - C[i], axis=1) < PAIR_RADIUS_M) & (F @ F[i] > 0.2))[0]
        cand = cand[cand != i]
        if len(P) < 10 or not len(cand):
            continue
        X = np.einsum("nij,pj->npi", inv[cand][:, :3, :3], P) + inv[cand][:, None, :3, 3]
        z = -X[:, :, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K[cand, 0:1] * X[:, :, 0] / z + K[cand, 2:3]
            v = -K[cand, 1:2] * X[:, :, 1] / z + K[cand, 3:4]
        score = ((z > 0.2) & (u > 0) & (u < K[cand, 4:5]) & (v > 0) & (v < K[cand, 5:6])).mean(1)
        score = score * (0.5 + 0.5 * (F[cand] @ F[i]))
        for same, limit in ((True, SAME_PASS), (False, CROSS_PASS)):
            sel = np.where(((sess[cand] == sess[i]) == same) & (score > 0.2))[0]
            if same:
                sel = np.array([j for j in sel if abs(position[cand[j]] - position[i]) > SEQUENTIAL], int)
            taken = []
            for j in sel[np.argsort(-score[sel])] if len(sel) else []:
                c = int(cand[j])
                if all(not (sess[c] == sess[t] and abs(position[c] - position[t]) < 3) for t in taken):
                    taken.append(c)
                if len(taken) == limit:
                    break
            pairs.update(tuple(sorted((i, c))) for c in taken)
    return [(names[a], names[b]) for a, b in sorted(pairs)]


def _colmap_env(root=None):
    """COLMAP's ONNX models need the CUDA / cuDNN DLLs on PATH: NAMMA_CUDA_DLL_DIRS (os.pathsep separated), else the
    installed CUDA toolkit's bin, a CUDA runtime unpacked in tools/cuda-runtime-<version>/bin and the splat
    environment's torch/lib (cuDNN, cuBLAS), when they exist. COLMAP 4.2's ONNX Runtime needs a CUDA >= 12.5 runtime
    (cudaLibraryLoadData ...); torch 2.4's cudart64_12.dll is 12.4 and fails with Windows error 127."""
    extra = os.environ.get("NAMMA_CUDA_DLL_DIRS")
    if not extra:
        root = Path(root) if root else Path(__file__).resolve().parents[3]
        found = [Path(os.environ["CUDA_PATH"]) / "bin"] if os.environ.get("CUDA_PATH") else []
        found += sorted((root / "tools").glob("cuda-runtime-*/bin"), reverse=True)
        found.append(root / "tools" / "splat-env" / "Lib" / "site-packages" / "torch" / "lib")
        extra = os.pathsep.join(str(p) for p in found if p.is_dir())
    if extra and extra not in os.environ["PATH"]:
        os.environ["PATH"] = extra + os.pathsep + os.environ["PATH"]


def fast_turns(exports_and_ids, percentile=85.0):
    """Keyframes turned fastest while taken (ARKit angular velocity above this percentile). A rolling-shutter frame
    turned at 0.41 rad/s is skewed ~4 px, which a pinhole model cannot fit; leaving these 15 % out of training gave
    LPIPS 0.452 vs 0.457 and sharper renders on the 2026-11-29 room. exports_and_ids: [(PolycamExport, id, name)]."""
    av = {name: float(ex.quality(k).get("angular_velocity") or 0.0) for ex, k, name in exports_and_ids}
    if not av:
        return []
    cut = float(np.percentile(list(av.values()), percentile))
    return sorted(n for n, v in av.items() if v > cut)


# Training recipe chosen on the 2026-11-29 room (8k-step tests on held-out photos, LPIPS): 640 px photos (0.440 vs
# 0.457 at 1024: the ISO ~3000 grain averages out), opacity / scale penalties on the splats each photo sees (0.453),
# fast turns left out (0.452); together 0.431, and at 40k steps 0.324 vs 0.362. A 3x depth weight was worse (0.471).
TRAIN_RECIPE = ("--max-side", "640", "--strategy", "default", "--opacity-reg", "0.01", "--scale-reg", "0.01",
                "--reg-visible", "--reset-every", "1000000", "--sparse-cams", "--pose-opt", "--appearance",
                "--depth-weight", "1.0")


def solve_poses(passes, names, work, *, progress=print, min_connected=0.95):
    """match -> loop closure + pose graph -> bundle adjustment (kept only if it keeps the metric scale), each step
    cached in `work`. -> ({name: 4x4 camera->world}, report)."""
    import json
    work = Path(work)
    load = lambda p: {n: np.array(T) for n, T in json.loads(p.read_text()).items()}
    dump = lambda p, P: p.write_text(json.dumps({n: np.round(T, 9).tolist() for n, T in P.items()}))
    if (work / "poses.json").exists():
        return load(work / "poses.json"), json.loads((work / "poses.report.json").read_text())
    db = work / "database.db"
    if not db.exists():
        match(passes, names, work)
    components = graph_components(db)
    progress(f"verified match graph: largest component {components[0]} of {len(names)}")
    if components[0] < min_connected * len(names):
        raise ValueError("the photos do not connect into one space: not enough overlap between areas / passes")
    write_photos(passes, names, work / "images")
    if not (work / "poses_graph.json").exists():
        graph, report = solve(passes, names, db, progress=progress)
        dump(work / "poses_graph.json", graph)
        (work / "poses_graph.report.json").write_text(json.dumps(report))
    graph = load(work / "poses_graph.json")
    try:
        poses, stats = bundle(passes, graph, db, work / "images", work / "bundle", progress=progress)
    except ValueError as e:              # BA has no metric anchor; when it collapses, the LiDAR-metric graph is safer
        progress(f"bundle adjustment rejected ({e}); using the pose graph")
        poses, stats = graph, {"bundle_adjustment": f"rejected: {e}", "poses": "pose graph"}
    dump(work / "poses.json", poses)
    (work / "poses.report.json").write_text(json.dumps(stats))
    return poses, stats


def colmap_step(name, logs, *args, timeout_s=6 * 3600):
    from namma.recon.runner import run_step
    from namma.recon.tools import find_tools
    _colmap_env()
    run_step(name, [find_tools(require_openmvs=False).colmap, *args], Path(logs), timeout_s=timeout_s)


def write_photos(passes, names, folder):
    for n in names:
        p = Path(folder) / n
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(passes.photo(n))


def match(passes, names, work):
    """Features + LightGlue matching -> work/database.db (only `names` ever enter the database)."""
    work = Path(work)
    db = work / "database.db"
    if db.exists():
        raise FileExistsError(db)
    write_photos(passes, names, work / "images")
    (work / "names.txt").write_text("".join(f"{n}\n" for n in names))
    colmap_step("features", work / "logs", "feature_extractor", "--database_path", db, "--image_path", work / "images",
                "--image_list_path", work / "names.txt", "--ImageReader.camera_model", "PINHOLE",
                "--ImageReader.single_camera_per_image", 1, *FEATURES)
    set_cameras(passes, db)
    pairs = propose_pairs(passes, names)
    (work / "pairs.txt").write_text("".join(f"{a} {b}\n" for a, b in pairs))
    colmap_step("matching", work / "logs", "matches_importer", "--database_path", db, "--match_list_path",
                work / "pairs.txt", "--match_type", "pairs", "--FeatureMatching.type", "ALIKED_LIGHTGLUE")
    return db


def set_cameras(passes, db):
    """Every photo keeps its own ARKit intrinsics (autofocus changes the focal length)."""
    con = sqlite3.connect(str(db))
    try:
        for name, cid in con.execute("SELECT name, camera_id FROM images").fetchall():
            c = passes.views[name]["intr"]
            con.execute("UPDATE cameras SET model=1, width=?, height=?, params=?, prior_focal_length=1 WHERE camera_id=?",
                        (c["width"], c["height"], np.array([c["fx"], c["fy"], c["cx"], c["cy"]], np.float64).tobytes(),
                         cid))
        con.commit()
    finally:
        con.close()


def graph_components(db, min_inliers=15):
    con = sqlite3.connect(str(db))
    try:
        ids = [i for (i,) in con.execute("SELECT image_id FROM images")]
        edges = [divmod(p, 2147483647) for p, n in con.execute("SELECT pair_id, rows FROM two_view_geometries")
                 if n >= min_inliers]
    finally:
        con.close()
    parent = {i: i for i in ids}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in edges:
        parent[root(a)] = root(b)
    sizes = {}
    for i in ids:
        sizes[root(i)] = sizes.get(root(i), 0) + 1
    return sorted(sizes.values(), reverse=True)


# ------------------------------------------------------------------------------------------------ pose solve
def _keypoint_points(passes, db, min_level):
    """image_id -> (name, (K,3) camera-frame LiDAR point per keypoint, NaN without trustworthy depth)."""
    con = sqlite3.connect(str(db))
    try:
        names = dict(con.execute("SELECT image_id, name FROM images"))
        out = {}
        for iid, rows, cols, blob in con.execute("SELECT image_id, rows, cols, data FROM keypoints"):
            n = names[iid]
            kp = np.frombuffer(blob, np.float32).reshape(rows, cols)[:, :2]
            intr = passes.views[n]["intr"]
            d = passes.depth(n, min_level=min_level, max_m=5.0)
            hi, lo = maximum_filter(d, 3), minimum_filter(np.where(d > 0, d, 1e3), 3)
            d = np.where((hi - lo) < 0.06 * np.maximum(d, 1e-3) + 0.02, d, 0)   # no silhouette (mixed) pixels
            u = np.clip((kp[:, 0] * d.shape[1] / intr["width"]).astype(int), 0, d.shape[1] - 1)
            v = np.clip((kp[:, 1] * d.shape[0] / intr["height"]).astype(int), 0, d.shape[0] - 1)
            z = d[v, u]
            X = np.stack([(kp[:, 0] - intr["cx"]) / intr["fx"] * z, -(kp[:, 1] - intr["cy"]) / intr["fy"] * z, -z], 1)
            out[iid] = (n, np.where(z[:, None] > 0, X, np.nan))
    finally:
        con.close()
    return out


def loop_edges(db, points, index, judge, *, max_rot_deg, max_shift_m, min_matches=20):
    """Metric relative pose per verified pair; pairs that disagree with `judge` (look-alikes) are rejected."""
    edges = {k: [] for k in ("i", "j", "R", "t", "sigma_r", "sigma_t", "robust")}
    stats = {"pairs": 0, "without_depth": 0, "no_rigid_fit": 0, "rejected_lookalike": 0, "accepted": 0}
    con = sqlite3.connect(str(db))
    try:
        rows = con.execute("SELECT pair_id, rows, data FROM two_view_geometries WHERE rows >= ?",
                           (min_matches,)).fetchall()
    finally:
        con.close()
    for pair_id, count, blob in rows:
        a, b = divmod(pair_id, 2147483647)
        if a not in points or b not in points or points[a][0] not in index or points[b][0] not in index:
            continue
        stats["pairs"] += 1
        m = np.frombuffer(blob, np.uint32).reshape(count, 2)
        Pi, Pj = points[a][1][m[:, 0]], points[b][1][m[:, 1]]
        ok = np.isfinite(Pi[:, 0]) & np.isfinite(Pj[:, 0])
        if ok.sum() < 12:
            stats["without_depth"] += 1
            continue
        fit = lc.rigid_ransac(Pj[ok], Pi[ok], threshold=0.05, iterations=128, min_inliers=12, seed=pair_id % 2**32)
        if fit is None:
            stats["no_rigid_fit"] += 1
            continue
        R, t, inliers = fit
        i, j = index[points[a][0]], index[points[b][0]]
        Z = np.linalg.inv(judge[i]) @ judge[j]
        if (np.degrees(np.linalg.norm(lc.rotation_log(Z[:3, :3].T @ R))) > max_rot_deg
                or np.linalg.norm(Z[:3, 3] - t) > max_shift_m):
            stats["rejected_lookalike"] += 1
            continue
        q = np.sqrt(min(int(inliers.sum()), 150) / 12)
        for key, value in (("i", i), ("j", j), ("R", R), ("t", t), ("sigma_r", np.radians(1.2) / q),
                           ("sigma_t", 0.04 / q), ("robust", True)):
            edges[key].append(value)
        stats["accepted"] += 1
    return edges, stats


def odometry_edges(passes, names, prior, edges):
    """ARKit's short-range motion (trusted) between each photo and the next two of its pass."""
    for s in sorted({passes.views[n]["pass"] for n in names}):
        order = sorted((k for k, n in enumerate(names) if passes.views[n]["pass"] == s),
                       key=lambda k: int(passes.views[names[k]]["id"]))
        for step in (1, 2):
            for x, y in zip(order, order[step:]):
                Z = np.linalg.inv(prior[x]) @ prior[y]
                gap = (int(passes.views[names[y]]["id"]) - int(passes.views[names[x]]["id"])) / 1e6
                travel = np.linalg.norm(Z[:3, 3])
                for key, value in (("i", x), ("j", y), ("R", Z[:3, :3]), ("t", Z[:3, 3]),
                                   ("sigma_r", np.radians(0.3 + 0.02 * gap)),
                                   ("sigma_t", 0.008 + 0.01 * travel + 0.001 * gap), ("robust", False)):
                    edges[key].append(value)
    return edges


def solve(passes, names, db, *, progress=print):
    """Two rounds of loop closure: first judged by ARKit (loose), then by round one (tight) -> {name: 4x4}, report."""
    prior = np.array([passes.views[n]["T"] for n in names])
    index = {n: k for k, n in enumerate(names)}
    judge, report = prior, {}
    for round_, (level, rot, shift) in enumerate(((2, 6.0, 1.0), (1, 3.0, 0.3)), 1):
        points = _keypoint_points(passes, db, level)
        edges, stats = loop_edges(db, points, index, judge, max_rot_deg=rot, max_shift_m=shift)
        if stats["accepted"] < len(names) // 4:
            raise ValueError(f"too few metric loop closures ({stats['accepted']} for {len(names)} photos)")
        edges = odometry_edges(passes, names, prior, edges)
        poses, residual = lc.optimise(prior, {k: np.array(v) for k, v in edges.items()}, up=(0, 1, 0))
        moved = np.linalg.norm(poses[:, :3, 3] - prior[:, :3, 3], axis=1)
        stats["moved_m_p50_p90_max"] = np.round(np.percentile(moved, [50, 90, 100]), 3).tolist()
        report[f"round_{round_}"] = stats
        progress(f"loop closure round {round_}: {stats}")
        judge = poses
    return {n: judge[k] for n, k in index.items()}, report


# ------------------------------------------------------------------------------------------------ bundle adjustment
def bundle(passes, poses, db, images, work, *, progress=print):
    """Triangulate with the pose-graph poses, bundle adjust, retriangulate, bundle adjust (intrinsics fixed).
    The result is put back on the pose graph's frame and scale by a similarity of the camera centres."""
    work = Path(work)
    db_ids = pp._db_images(db)
    priors = {n[:-4]: poses[n] for n in db_ids}
    intr = {k: passes.views[f"{k}.jpg"]["intr"] for k in priors}
    pp._write_model(work / "prior", intr, db_ids, priors)

    def tri(src, dst, px):
        (work / dst).mkdir(parents=True)
        colmap_step(dst, work / "logs", "point_triangulator", "--database_path", db, "--image_path", images,
                    "--input_path", work / src, "--output_path", work / dst, "--clear_points", 1,
                    "--refine_intrinsics", 0, "--Mapper.filter_max_reproj_error", px,
                    "--Mapper.tri_merge_max_reproj_error", px, "--Mapper.tri_complete_max_reproj_error", px)

    def adjust(src, dst):
        (work / dst).mkdir(parents=True)
        colmap_step(dst, work / "logs", "bundle_adjuster", "--input_path", work / src, "--output_path", work / dst,
                    "--BundleAdjustment.refine_focal_length", 0, "--BundleAdjustment.refine_principal_point", 0,
                    "--BundleAdjustment.refine_extra_params", 0, "--BundleAdjustmentCeres.max_num_iterations", 100)
    if (work / "ba2_txt" / "images.txt").exists():        # a finished BA from an earlier run of the same command
        progress("bundle adjustment: reusing the earlier result")
    else:
        progress("bundle adjustment (CPU)")
        tri("prior", "tri1", 12)
        adjust("tri1", "ba1")
        tri("ba1", "tri2", 4)
        adjust("tri2", "ba2")
        (work / "ba2_txt").mkdir()
        colmap_step("convert", work / "logs", "model_converter", "--input_path", work / "ba2", "--output_path",
                    work / "ba2_txt", "--output_type", "TXT")
    solved, stats = pp._read_model(work / "ba2_txt")
    from namma.recon.colmap import read_images_txt
    solved = {n: pp.colmap_to_arkit_c2w(v["R"], v["t"]) for n, v in
              read_images_txt(work / "ba2_txt" / "images.txt").items()}
    keys = [n for n in solved if n in poses]
    s, R, t, res = pp.similarity(np.array([solved[n][:3, 3] for n in keys]), np.array([poses[n][:3, 3] for n in keys]))
    # BA has no metric anchor, so its scale can drift; the similarity above puts it back on the LiDAR-metric graph.
    # 2026-11-30 room: BA drifted to 0.90, and the rescaled BA still beat the graph on held-out photos (LPIPS 0.457 vs
    # 0.486, same 8k-step training). Only a gross change means BA collapsed.
    if not 0.8 < s < 1.25:
        raise ValueError(f"bundle adjustment changed the metric scale by {s:.3f}")
    stats.update(scale_to_pose_graph=round(float(s), 5), centre_change_m_p50_p90=[
        round(float(np.percentile(res, q)), 4) for q in (50, 90)])
    out = dict(poses)
    out.update({n: pp.apply_similarity(solved[n], s, R, t) for n in keys})
    return out, stats


# ------------------------------------------------------------------------------------------------ outputs
def place(passes, solved, held_out):
    """Poses for photos that were never matched or trained: the correction of the training photos just before and
    after each one, applied to its own ARKit pose."""
    stamp = lambda n: int(passes.views[n]["id"])
    out = {}
    for s in sorted({passes.views[n]["pass"] for n in held_out}):
        train = sorted((n for n in solved if passes.views[n]["pass"] == s), key=stamp)
        t = np.array([stamp(n) for n in train])
        C = [solved[n] @ np.linalg.inv(passes.views[n]["T"]) for n in train]
        for n in (n for n in held_out if passes.views[n]["pass"] == s):
            i = int(np.searchsorted(t, stamp(n)))
            lo, hi = max(i - 1, 0), min(i, len(train) - 1)
            w = 0.0 if hi == lo else (stamp(n) - t[lo]) / (t[hi] - t[lo])
            A, B, P = C[lo], C[hi], passes.views[n]["T"]
            R = A[:3, :3] @ lc.rotation_exp(w * lc.rotation_log(A[:3, :3].T @ B[:3, :3]))
            T = np.eye(4)
            T[:3, :3] = R @ P[:3, :3]
            T[:3, 3] = (1 - w) * (A[:3, :3] @ P[:3, 3] + A[:3, 3]) + w * (B[:3, :3] @ P[:3, 3] + B[:3, 3])
            out[n] = T
    return out


def write_inputs(passes, poses, names, out, *, voxel=0.014, max_points=1_500_000, seeds=True):
    """Trainer inputs (flat names s<pass>_<id>.jpg): images/, model/ (COLMAP text), depth/*.npy, dense start points."""
    from namma.studio.splat_lidar import _write_cameras_images
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(exist_ok=True)
    cams, posed, flat = {}, {}, []
    for i, n in enumerate(names, 1):
        f = n.replace("/", "_")
        (out / "images" / f).write_bytes(passes.photo(n))
        c = passes.views[n]["intr"]
        cams[i] = (c["width"], c["height"], c["fx"], c["fy"], c["cx"], c["cy"])
        posed[f] = (i, poses[n])
        flat.append(f)
        np.save(out / "depth" / f"{f[:-4]}.npy", passes.depth(n, max_m=1e9).astype(np.float16))
    _write_cameras_images(out / "model", cams, posed, flat)
    if not seeds:
        (out / "model" / "points3D.txt").write_text("")
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "splat"))
    import dense_seed
    P, C = dense_seed.dense_points(out / "model", out / "images", out / "depth", voxel=voxel, max_points=max_points)
    dense_seed.write_points(out / "model" / "points3D.txt", P, C)
    return len(P)
