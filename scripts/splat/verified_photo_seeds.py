"""Opt-in Gaussian initialization from RGB tracks and multiview-checked export range estimates.

Only reads images named in the supplied COLMAP model. The range PNGs in a raw
Polycam export have unknown provenance here. They never enter the measured
depth pipeline or a depth loss. Output coordinates are those of the model.
"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from namma.capture.polycam_raw import PolycamExport
from namma.core.jsonio import write_json
from namma.recon.colmap import qvec_to_rotmat, read_cameras_txt


def load_tracks(model):
    points = {}
    colors = {}
    with (model / "points3D.txt").open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            row = line.split()
            if float(row[7]) <= 2.0 and len(row[8:]) >= 4:
                key = int(row[0])
                points[key] = np.asarray(row[1:4], dtype=float)
                colors[key] = np.asarray(row[4:7], dtype=np.uint8)
    return points, colors


def calibrate(depth, ranges, pixels):
    """Fit just a scale on alternating tracks, then test on disjoint tracks."""
    h, w = depth.shape
    x, y = np.rint(pixels).astype(int).T
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (ranges > .2) & (ranges < 10)
    values = depth[y[inside], x[inside]]
    valid = (values > .2) & (values < 10)
    ranges, values = ranges[inside][valid], values[valid]
    if len(values) < 24:
        return None
    scale = float(np.median(ranges[::2] / values[::2]))
    target = ranges[1::2]
    diff = np.abs(scale * values[1::2] - target)
    agreement = float(np.mean(diff <= np.maximum(.055, target * .045)))
    if not .65 <= scale <= 1.5 or agreement < .6:
        return None
    return scale, agreement


def read_views(model, archive, points):
    cams = read_cameras_txt(model / "cameras.txt")
    views = []
    with PolycamExport(archive) as ex, (model / "images.txt").open(encoding="utf-8") as stream:
        if ex.corrected:
            raise ValueError("This experiment expects raw cameras, photos and range grids in the same frame")
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.split()
            observations = np.fromstring(next(stream), sep=" ").reshape(-1, 3)
            key = Path(fields[9]).stem
            cam = cams[int(fields[8])]
            if cam["model"] != "PINHOLE":
                raise ValueError("A pinhole model in the native photo frame is required")
            depth = np.nan_to_num(ex.raw_range_grid(key), nan=0.0)
            h, w = depth.shape
            R = qvec_to_rotmat([float(x) for x in fields[1:5]])
            t = np.array(fields[5:8], dtype=float)
            ids = observations[:, 2].astype(np.int64)
            valid = np.array([idx in points for idx in ids], dtype=bool)
            if valid.sum() < 24:
                continue
            xyz = np.stack([points[idx] for idx in ids[valid]])
            pixel_scale = np.array([w / cam["width"], h / cam["height"]])
            pixels = (observations[valid, :2] + .5) * pixel_scale - .5
            fit = calibrate(depth, xyz @ R[2] + t[2], pixels)
            if fit is None:
                continue
            scale, agreement = fit
            fx, fy, cx, cy = cam["params"]
            focal = np.array([fx, fy]) * pixel_scale
            principal = (np.array([cx, cy]) + .5) * pixel_scale - .5
            rgb = cv2.resize(ex.image(key), (w, h), interpolation=cv2.INTER_AREA)
            views.append(dict(name=key, depth=depth*scale, image=rgb, R=R, t=t, center=-R.T@t,
                              focal=focal, principal=principal, scale=scale, agreement=agreement))
    return views


def multiview_samples(view, neighbors, rng):
    depth, rgb = view["depth"], view["image"]
    y, x = np.mgrid[:depth.shape[0]:2, :depth.shape[1]:2]
    # Randomize the pixel grid phase between images.
    y = np.minimum(y + rng.integers(2), depth.shape[0]-1)
    x = np.minimum(x + rng.integers(2), depth.shape[1]-1)
    z = depth[y,x]
    gradient = cv2.dilate(depth, np.ones((3,3),np.uint8)) - cv2.erode(depth,np.ones((3,3),np.uint8))
    ok = (z > .25) & (z < 8) & (gradient[y,x] < np.maximum(.08, z*.05))
    y,x,z = y[ok],x[ok],z[ok]
    ray = (np.column_stack([x,y]) - view["principal"]) / view["focal"]
    world = np.column_stack([ray*z[:,None],z]) @ view["R"] + view["center"]
    colors = rgb[y,x].astype(np.int16)
    votes = np.zeros(len(world),np.uint8)
    for peer in neighbors:
        p = world @ peer["R"].T + peer["t"]
        uv = np.rint(p[:,:2] / np.maximum(p[:,2:],.01) * peer["focal"] + peer["principal"]).astype(int)
        h,w = peer["depth"].shape
        valid = (p[:,2]>.2) & (uv[:,0]>=0) & (uv[:,0]<w) & (uv[:,1]>=0) & (uv[:,1]<h)
        rows = np.flatnonzero(valid)
        xx,yy = uv[rows].T
        match = np.abs(peer["depth"][yy,xx]-p[rows,2]) < np.maximum(.035,.025*p[rows,2])
        color_match = np.abs(colors[rows]-peer["image"][yy,xx]).mean(1) < 29
        votes[rows] += (match & color_match).astype(np.uint8)
    take = np.flatnonzero(votes>=2)
    if len(take)>2800:
        take = rng.choice(take,2800,replace=False)
    return world[take],colors[take]


def prepare(model, archive, output, max_points):
    if max_points <= 0:
        raise ValueError("The verified range seed budget must be positive")
    points, colors = load_tracks(model)
    views = read_views(model, archive, points)
    if len(views)<6:
        raise ValueError(f"Only {len(views)} range grids matched independent photo tracks")
    centers = np.array([v["center"] for v in views])
    forward = np.array([v["R"][2] for v in views])
    cloud, color = [], []
    rng = np.random.default_rng(907)
    for view in views:
        dist = np.linalg.norm(centers-view["center"],axis=1)
        cos = forward @ view["R"][2]
        eligible = np.flatnonzero((dist>.08)&(dist<2.0)&(cos>.45))
        rank = dist[eligible] + 1.25*(1-cos[eligible])
        neighbors = [views[i] for i in eligible[np.argsort(rank)[:12]]]
        xyz, rgb = multiview_samples(view,neighbors,rng)
        cloud.append(xyz)
        color.append(rgb)
    xyz, rgb = np.vstack(cloud), np.vstack(color)
    if not len(xyz):
        raise ValueError("No samples survived the multi-view check")
    # Shuffle before thinning so overlapping surfaces do not always take the first camera's exposure.
    order = rng.permutation(len(xyz))
    _, first = np.unique(np.floor(xyz[order]/.014).astype(np.int32),axis=0,return_index=True)
    indices = order[first]
    if len(indices)>max_points:
        indices = rng.choice(indices,max_points,replace=False)
    rgb = np.vstack((list(colors.values()),rgb[indices]))
    xyz = np.vstack((list(points.values()),xyz[indices]))
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as stream:
        for idx,(p,c) in enumerate(zip(xyz,rgb),1):
            stream.write(f"{idx} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]} 0\n")
    report = dict(source="unverified export range estimates; photo-coloured seeds only",views=len(views),
                  independent_track_agreement=float(np.median([v["agreement"] for v in views])),
                  median_scale=float(np.median([v["scale"] for v in views])),
                  corroborated_observations=sum(map(len,cloud)),range_seeds=len(indices),sfm_seeds=len(points))
    write_json(output.with_suffix(".json"),report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--max-points",type=int,default=230000)
    args=parser.parse_args()
    print(prepare(args.model,args.archive,args.output,args.max_points))
