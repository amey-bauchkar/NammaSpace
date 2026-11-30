"""Clean a trained splat against the packaged textured mesh: remove floating blobs, fill blank spots.

  tools/splat-env/Scripts/python.exe scripts/splat/clean_fill.py --ply room.ply --package <90_package> --out clean.ply

The splat must already be placed in the package (appearance.splat.to_model). Opt-in, writes a new PLY, never edits
the input. Two edits, both decided by the scanned mesh (measured LiDAR geometry), not by a generative model:

* floaters: splats more than --far from every mesh surface that also sit in a sparse neighbourhood (few splats within
  --nbr-r), and faint oversized haze; dense far-off clusters (lamps, thin objects the mesh missed) are kept.
* blank spots: mesh surface points with no opaque splat within --blank-r get a thin disc lying on the surface, coloured
  from the mesh texture (Polycam bakes it from the same photos), colour-matched to the splat by a per-channel linear fit
  on covered points. Filled colour is ESTIMATED; the report counts what was added.
"""
import argparse
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

C0 = 0.28209479177387814


def glb_surface(path):
    """-> list of (V (n,3) glb frame, F (m,3), colour source) per primitive; colour source: ('tex', uv, image array)
    or ('col', per-vertex rgb 0..1) or None."""
    b = Path(path).read_bytes()
    jl = struct.unpack("<I", b[12:16])[0]
    doc, binary = json.loads(b[20:20 + jl]), b[20 + jl + 8:]

    def acc(i):
        a = doc["accessors"][i]
        bv = doc["bufferViews"][a["bufferView"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        dt = np.dtype({5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[a["componentType"]])
        off, stride = bv.get("byteOffset", 0) + a.get("byteOffset", 0), bv.get("byteStride", 0)
        if stride and stride != n * dt.itemsize:
            raw = np.frombuffer(binary, np.uint8, a["count"] * stride, off).reshape(a["count"], stride)
            out = np.ascontiguousarray(raw[:, :n * dt.itemsize]).view(dt).reshape(a["count"], n)
        else:
            out = np.frombuffer(binary, dt, a["count"] * n, off).reshape(a["count"], n)
        if a.get("normalized") and dt.kind == "u":
            out = out / np.iinfo(dt).max
        return out

    images = {}

    def image(tex_i):
        src = doc["textures"][tex_i]["source"]
        if src not in images:
            bv = doc["bufferViews"][doc["images"][src]["bufferView"]]
            o = bv.get("byteOffset", 0)
            images[src] = np.asarray(Image.open(io.BytesIO(binary[o:o + bv["byteLength"]])).convert("RGB"))
        return images[src]

    out = []

    def walk(ni, parent):
        node = doc["nodes"][ni]
        M = parent @ node_matrix(node)
        for p in doc["meshes"][node["mesh"]]["primitives"] if "mesh" in node else []:
            if p.get("mode", 4) != 4:
                continue
            at = p["attributes"]
            V = acc(at["POSITION"]).astype(np.float64) @ M[:3, :3].T + M[:3, 3]
            F = acc(p["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in p else np.arange(len(V)).reshape(-1, 3)
            src = None
            mat = doc.get("materials", [])[p["material"]] if "material" in p else {}
            tex = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
            if tex is not None and "TEXCOORD_0" in at:
                src = ("tex", acc(at["TEXCOORD_0"]).astype(np.float64), image(tex["index"]))
            elif "COLOR_0" in at:
                src = ("col", acc(at["COLOR_0"])[:, :3].astype(np.float64))
            out.append((V, F, src))
        for c in node.get("children", []):
            walk(c, M)

    scene = doc.get("scenes", [{}])[doc.get("scene", 0)]
    for ni in scene.get("nodes", range(len(doc["nodes"]))):
        walk(ni, np.eye(4))
    return out


def node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], float).reshape(4, 4).T
    T = np.eye(4)
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    T[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * n.get("scale", [1, 1, 1])
    T[:3, 3] = n.get("translation", [0, 0, 0])
    return T


def sample(prims, spacing, rng):
    """Area-uniform samples, about one per spacing^2 -> points, unit normals, rgb 0..1 (nan where no colour)."""
    Ps, Ns, Cs = [], [], []
    for V, F, src in prims:
        tri = V[F]
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area = np.linalg.norm(cr, axis=1) / 2
        n = int(area.sum() / spacing ** 2)
        if n == 0:
            continue
        pick = rng.choice(len(F), n, p=area / area.sum())
        r1, r2 = rng.random((2, n))
        s = np.sqrt(r1)
        w = np.column_stack([1 - s, s * (1 - r2), s * r2])
        Ps.append(np.einsum("nk,nkd->nd", w, tri[pick]))
        Ns.append(cr[pick] / np.maximum(np.linalg.norm(cr[pick], axis=1, keepdims=True), 1e-12))
        if src is None:
            Cs.append(np.full((n, 3), np.nan))
        elif src[0] == "col":
            Cs.append(np.einsum("nk,nkd->nd", w, src[1][F[pick]]))
        else:
            uv, img = np.einsum("nk,nkd->nd", w, src[1][F[pick]]), src[2]
            h, wd = img.shape[:2]
            x = np.clip((uv[:, 0] % 1) * wd, 0, wd - 1).astype(int)
            y = np.clip((uv[:, 1] % 1) * h, 0, h - 1).astype(int)          # glTF uv origin is the top-left
            Cs.append(img[y, x] / 255.0)
    return np.vstack(Ps), np.vstack(Ns), np.vstack(Cs)


def quat_wxyz(R):
    """Rotation matrices (n,3,3) -> unit quaternions (w, x, y, z)."""
    t = np.trace(R, axis1=1, axis2=2)
    q = np.empty((len(R), 4))
    q[:, 0] = np.sqrt(np.maximum(1 + t, 1e-12)) / 2
    q[:, 1] = np.copysign(np.sqrt(np.maximum(1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], 0)) / 2, R[:, 2, 1] - R[:, 1, 2])
    q[:, 2] = np.copysign(np.sqrt(np.maximum(1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2], 0)) / 2, R[:, 0, 2] - R[:, 2, 0])
    q[:, 3] = np.copysign(np.sqrt(np.maximum(1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2], 0)) / 2, R[:, 1, 0] - R[:, 0, 1])
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def disc_rotations(N):
    """Rotations whose third axis is the surface normal (the disc's thin axis)."""
    a = np.where(np.abs(N[:, [0]]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    u = np.cross(N, a)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return quat_wxyz(np.stack([u, np.cross(N, u), N], axis=2))


def look(position, yaw, pitch):
    """World->camera (OpenCV) for a camera at `position` (model frame, +Y up) with yaw / pitch in radians."""
    fwd = np.array([np.cos(pitch) * np.sin(yaw), np.sin(pitch), np.cos(pitch) * np.cos(yaw)])
    right = np.cross(fwd, [0, 1, 0])
    right /= np.linalg.norm(right)
    V = np.eye(4)
    V[:3, :3] = np.stack([right, np.cross(fwd, right), fwd])
    V[:3, 3] = -V[:3, :3] @ position
    return V


def see_through(splats, P, N, pkg, to_model, unit, *, size=(480, 360), fov_deg=70, max_depth=4.0, max_alpha=0.3,
                min_views=2, yaws=8, pitches=(-35, 0, 45), max_spots=200, seed=0):
    """Render walking views (the package's photo spots, appearance.splat.capture_xz, at eye height, several headings
    and pitches) of the splat and of the mesh, the mesh drawn with the same rasteriser as tiny opaque discs.
    -> (blank: mesh points seen through the splat (accumulated opacity < max_alpha) in >= min_views views,
        seen_rgb: the splat's rendered colour on mesh points where it is opaque and on the surface (nan elsewhere))."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from render_development import parameters_from_fields
    from train_splat import render
    spots = np.asarray(pkg["appearance"]["splat"].get("capture_xz") or [], float)
    if not len(spots):
        raise SystemExit("the package has no photo spots (appearance.splat.capture_xz): run replace_splat.py "
                         "--capture-poses, or package with a current Studio")
    spots = spots[np.random.default_rng(seed).permutation(len(spots))[:max_spots]]
    dev = "cuda"
    params = parameters_from_fields(splats, splats.dtype.names, dev)
    degree = int(round((params["shN"].shape[1] + 1) ** 0.5)) - 1
    n = len(P)
    mesh = {"means": torch.as_tensor(P, dtype=torch.float32, device=dev),
            "quats": torch.as_tensor(disc_rotations(N), dtype=torch.float32, device=dev),
            "scales": torch.log(torch.tensor([[0.012 * unit, 0.012 * unit, 0.001 * unit]], device=dev)).expand(n, 3),
            "opacities": torch.full((n,), 8.0, device=dev), "sh0": torch.zeros(n, 1, 3, device=dev),
            "shN": torch.empty(n, 0, 3, device=dev)}
    W, H = size
    f = (H / 2) / np.tan(np.radians(fov_deg) / 2)
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    Kinv = torch.linalg.inv(K)
    eye = float(pkg["eye_height_units"])
    uv = torch.stack(torch.meshgrid(torch.arange(W, device=dev) + 0.5, torch.arange(H, device=dev) + 0.5,
                                    indexing="xy"), -1).reshape(-1, 2)
    rays = torch.cat([uv, torch.ones(len(uv), 1, device=dev)], 1) @ Kinv.T
    hits, seen, seen_rgb = [], [], []
    with torch.no_grad():
        for x, z in spots:
            for yaw in np.linspace(0, 2 * np.pi, yaws, endpoint=False):
                for pitch in pitches:
                    S = look(np.array([x, eye, z]), yaw, np.radians(pitch)) @ to_model
                    s = np.cbrt(np.linalg.det(S[:3, :3]))
                    S[:3] /= s                                       # camera in splat units, rotation orthonormal
                    St = torch.tensor(S, dtype=torch.float32, device=dev)
                    img, a, _ = render(params, St, K, W, H, degree, mode="RGB+ED")
                    md, ma, _ = render(mesh, St, K, W, H, 0, mode="ED")
                    a, ma, md = a[0, ..., 0].reshape(-1), ma[0, ..., 0].reshape(-1), md[0, ..., 0].reshape(-1)
                    img = img[0].reshape(-1, 4)
                    mz = md                                              # "ED" is already divided by alpha
                    near = (ma > 0.95) & (mz < max_depth * unit)
                    Sinv = torch.linalg.inv(St)
                    world = lambda m: ((rays[m] * mz[m][:, None]) @ Sinv[:3, :3].T + Sinv[:3, 3]).cpu().numpy()
                    sel = near & (a < max_alpha)
                    if sel.any():
                        hits.append(world(sel))
                    on = near & (a > 0.95) & ((img[:, 3] - mz).abs() < 0.05 * unit)
                    on &= torch.rand_like(a) < 0.1                       # a sample of the covered pixels is plenty
                    if on.any():
                        seen.append(world(on))
                        seen_rgb.append(img[on, :3].clamp(0, 1).cpu().numpy())
    del params, mesh
    torch.cuda.empty_cache()
    tree = cKDTree(P)
    count = np.zeros(len(P), np.int32)
    if hits:
        d, i = tree.query(np.vstack(hits), distance_upper_bound=0.03 * unit)
        np.add.at(count, i[np.isfinite(d)], 1)
    rgb_sum, rgb_n = np.zeros((len(P), 3)), np.zeros(len(P))
    if seen:
        d, i = tree.query(np.vstack(seen), distance_upper_bound=0.03 * unit)
        ok = np.isfinite(d)
        np.add.at(rgb_sum, i[ok], np.vstack(seen_rgb)[ok])
        np.add.at(rgb_n, i[ok], 1)
    with np.errstate(invalid="ignore"):
        return count >= min_views, rgb_sum / rgb_n[:, None]


def clean_fill(ply, package_dir, *, far=0.30, nbr_r=0.08, min_nbrs=4, haze_scale=0.15, haze_opacity=0.25,
               max_alpha=0.3, min_views=2, clear=0.05, local_r=0.25, opaque=0.3, spacing=0.015, disc=0.015, fill_opacity=0.9,
               seed=0):
    pkg = json.loads((Path(package_dir) / "scene_package.json").read_text(encoding="utf-8"))
    glb = Path(package_dir) / next(l["path"] for l in pkg["appearance"]["lods"] if l["lod"] == 0)
    to_model = np.asarray(pkg["appearance"]["splat"]["to_model"]["matrix_row_major"], float).reshape(4, 4)
    mesh_to_model = np.asarray(pkg["appearance"]["to_model"]["matrix_row_major"], float).reshape(4, 4)
    M = np.linalg.inv(to_model) @ mesh_to_model                         # mesh (glb) frame -> splat frame
    v = PlyData.read(str(ply))["vertex"].data
    X = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)
    op = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
    S = np.exp(np.column_stack([v[f"scale_{i}"] for i in range(3)]).astype(np.float64))

    P, N, C = sample(glb_surface(glb), spacing, np.random.default_rng(seed))
    P = P @ M[:3, :3].T + M[:3, 3]
    N = N @ M[:3, :3].T
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    unit = float(np.cbrt(abs(np.linalg.det(M[:3, :3]))))                # splat units per mesh unit (1 when metric)

    # floaters
    d_mesh, _ = cKDTree(P).query(X, distance_upper_bound=4 * far)
    nbrs = cKDTree(X).query_ball_point(X, nbr_r, return_length=True, workers=-1)
    sparse_far = (d_mesh > far) & (nbrs < min_nbrs)
    haze = (S.max(1) > haze_scale) & (op < haze_opacity)
    drop = sparse_far | haze

    keep = ~drop
    # blank spots: mesh surface a walker sees through the splat (rendered from the photo spots, at eye height)
    blank, seen = see_through(v[keep], P, N, pkg, to_model, unit, max_alpha=max_alpha, min_views=min_views)
    blank &= np.isfinite(C).all(1)
    # a solid splat close by means the mesh is just offset from it (thin objects on walls): never cover it
    d_solid, _ = cKDTree(X[keep & (op >= opaque)]).query(P[blank], distance_upper_bound=clear * unit)
    blank[np.flatnonzero(blank)[np.isfinite(d_solid)]] = False
    # thin the fill to one disc per spacing cell
    cell = np.floor(P[blank] / spacing).astype(np.int64)
    _, first = np.unique(cell, axis=0, return_index=True)
    fi = np.flatnonzero(blank)[np.sort(first)]
    # colour: the splat's own rendered colour around the hole, plus the texture's detail scaled by a global fit
    ref = np.flatnonzero(np.isfinite(seen).all(1) & np.isfinite(C).all(1))
    fit = [np.polyfit(C[ref, c], seen[ref, c], 1) for c in range(3)]
    col = np.column_stack([np.polyval(fit[c], C[fi, c]) for c in range(3)])
    d, k = cKDTree(P[ref]).query(P[fi], k=24, distance_upper_bound=local_r * unit)
    ok = np.isfinite(d)
    has = ok.any(1)
    w = ok[has][..., None].astype(float)
    kk = np.where(ok[has], k[has], 0)
    local_seen = (seen[ref][kk] * w).sum(1) / w.sum(1)
    local_tex = (C[ref][kk] * w).sum(1) / w.sum(1)
    slope = np.clip([f[0] for f in fit], 0, 1)
    col[has] = local_seen + slope * (C[fi[has]] - local_tex)
    col = np.clip(col, 0, 1)

    kept = v[keep]
    add = np.zeros(len(fi), dtype=v.dtype)
    add["x"], add["y"], add["z"] = P[fi].T.astype(np.float32)
    for c in range(3):
        add[f"f_dc_{c}"] = (col[:, c] - 0.5) / C0
    add["opacity"] = np.log(fill_opacity / (1 - fill_opacity))
    sc = np.log([disc * unit, disc * unit, 0.001 * unit])
    for i in range(3):
        add[f"scale_{i}"] = sc[i]
    q = disc_rotations(N[fi])
    for i in range(4):
        add[f"rot_{i}"] = q[:, i]
    report = {"input_splats": int(len(v)), "removed_far_sparse": int(sparse_far.sum()), "removed_haze": int(haze.sum()),
              "removed": int(drop.sum()), "removed_opaque": int((drop & (op >= opaque)).sum()),
              "mesh_samples": int(len(P)), "blank_share": round(float(blank.mean()), 4), "added_discs": int(len(fi)),
              "added_area_m2": round(float(len(fi) * spacing ** 2), 2), "fill_locally_matched": int(has.sum()),
              "colour_fit": [[round(float(a), 3), round(float(b), 3)] for a, b in fit],
              "params": dict(far=far, nbr_r=nbr_r, min_nbrs=min_nbrs, haze_scale=haze_scale, haze_opacity=haze_opacity,
                             max_alpha=max_alpha, min_views=min_views, clear=clear, local_r=local_r, opaque=opaque,
                             spacing=spacing, disc=disc, fill_opacity=fill_opacity)}
    return np.concatenate([kept, add]), report, X[drop]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", type=Path, required=True)
    ap.add_argument("--package", type=Path, required=True, help="the 90_package directory the splat is placed in")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--far", type=float, default=0.30)
    ap.add_argument("--min-nbrs", type=int, default=4)
    ap.add_argument("--max-alpha", type=float, default=0.3, help="a mesh point is blank where the splat is fainter")
    ap.add_argument("--min-views", type=int, default=2, help="... in at least this many walking views")
    ap.add_argument("--no-fill", action="store_true")
    a = ap.parse_args(argv)
    if a.out.resolve() == a.ply.resolve():
        raise SystemExit("--out must be a new file")
    data, report, _ = clean_fill(a.ply, a.package, far=a.far, min_nbrs=a.min_nbrs, max_alpha=a.max_alpha,
                                 min_views=a.min_views)
    if a.no_fill:
        data = data[:report["input_splats"] - report["removed"]]
        report["added_discs"] = 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(data, "vertex")]).write(str(a.out))
    a.out.with_suffix(".clean_fill.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
