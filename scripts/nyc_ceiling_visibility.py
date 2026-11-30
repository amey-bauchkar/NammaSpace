"""Private NYC development audit. Coordinates and thresholds are in reconstruction units."""
import argparse
import hashlib
import json
from pathlib import Path
from colmap_training_views import training_views

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import cKDTree



NORMAL = np.array([-.03350623, -.9483231, -.3155323])
NORMAL /= np.linalg.norm(NORMAL)
HEIGHT = .47195285
CELL = .08


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
        return checksum.hexdigest()


def gap_cells(xyz):
    axis = np.cross(NORMAL, [1., 0., 0.])
    axis /= np.linalg.norm(axis)
    basis = np.stack([axis, np.cross(NORMAL, axis)])
    support = xyz[np.abs(xyz @ NORMAL - HEIGHT) <= .022]
    cells = np.floor(support @ basis.T / CELL).astype(int)
    offset = cells.min(axis=0) - 4
    grid = np.zeros(cells.max(axis=0) - offset + 5, dtype=bool)
    grid[tuple((cells - offset).T)] = True
    closed = ndimage.binary_closing(grid, iterations=2)
    gaps = ndimage.binary_fill_holes(closed) & ~ndimage.binary_dilation(grid)
    labels, count = ndimage.label(gaps)
    result = []
    for region in range(1, count + 1):
        for cell in np.argwhere(labels == region) + offset:
            result.append((region, cell, ((cell + .5) * CELL) @ basis + HEIGHT * NORMAL))
    return result, len(support), int(grid.sum())


def audit(root, project, out):
    images = root / "local-bounded-diagnostic/images"
    excluded = set((images.parent / "exclude.txt").read_text().splitlines())
    allowed = {p.name for p in images.glob("*.JPG")} - excluded
    poses = root / "official-binary/images.bin"
    views = list(training_views(poses, allowed))
    if not views or len(views) != len(allowed) or len({v[0] for v in views}) != len(views):
        raise ValueError("Training inventory and registered poses disagree")
    camera_file = root / "official-model/cameras.txt"
    cameras = {}
    for line in camera_file.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            cid, model, *values = line.split()
            if model != "PINHOLE":
                raise ValueError(f"Unsupported calibration {model}")
            cameras[int(cid)] = list(map(float, values))
    points_file = root / "official-model/points3D.txt"
    points = np.loadtxt(points_file, usecols=(0, 1, 2, 3))
    points = points[np.isin(points[:, 0], np.unique(np.concatenate([v[-1]["id"] for v in views])))]
    points = points[np.argsort(points[:, 0])]
    cells, support, occupied = gap_cells(points[:, 1:])
    records = [dict(region=int(region), uv=uv.tolist(), xyz=xyz.tolist(), views=[]) for region, uv, xyz in cells]
    source_hashes = {}
    for name, cid, rotation, translation, tracks in views:
        width, height, fx, fy, cx, cy = cameras[cid]
        centre = -rotation.T @ translation
        samples = []
        for row in records:
            delta = np.asarray(row["xyz"]) - centre
            x, y, depth = rotation @ delta
            if depth <= 0 or delta @ NORMAL < .2 * np.linalg.norm(delta):
                continue
            pixel = np.array([fx*x/depth + cx, fy*y/depth + cy])
            if np.all(pixel >= 20) and np.all(pixel < [width-20, height-20]):
                samples.append((row, depth, pixel))
        if not samples:
            continue
        tree = cKDTree(tracks["xy"])
        with Image.open(images / name) as photo:
            source_hashes[name] = digest(images / name)
            scale = np.array(photo.size) / [width, height]
            for row, depth, pixel in samples:
                near = tree.query_ball_point(pixel, 12)
                ids = tracks["id"][near]
                z = points[np.searchsorted(points[:, 0], ids), 1:] @ rotation[2] + translation[2]
                foreground = bool(np.any(z < depth - .045))
                u, v = np.rint(pixel * scale).astype(int)
                crop = np.asarray(photo.crop((u-3,v-3,u+4,v+4)).convert("RGB"))
                row["views"].append(dict(name=name, centre=centre.tolist(), pixel=[int(u),int(v)],
                                         foreground=foreground, nearby_tracks=len(near),
                                         rgb=np.median(crop, axis=(0,1)).tolist()))
    for row in records:
        independent = []
        for view in sorted(row["views"], key=lambda v: (-v["nearby_tracks"], v["name"])):
            if view["foreground"] or any(np.linalg.norm(np.subtract(view["centre"], old["centre"])) < .15 for old in independent):
                continue
            independent.append(view)
        row["spaced_views"] = [v["name"] for v in independent]
        colors = np.array([v["rgb"] for v in independent])
        row["rgb_span"] = np.ptp(colors, axis=0).tolist() if len(colors) >= 2 else None
    meta = json.loads(project.read_text(encoding="utf-8"))
    asset = project.parent / "runs" / meta["splat_preview"]["run_id"] / "90_package/model.spz"
    report = dict(status="abstained", reason="Sparse tracks can flag foreground but cannot certify free rays or fixture clearance.",
                  plane=[*NORMAL, HEIGHT], cell_size=CELL, calibration=cameras, world_up=meta["splat_preview"]["world_up"],
                  training_views=len(views), support_points=support, occupied_cells=occupied, cells=records,
                  hashes={p.name:digest(p) for p in [asset, project, poses, camera_file, points_file, images.parent/"exclude.txt", Path(__file__)]},
                  sampled_photo_hashes=source_hashes)
    out.mkdir(parents=True, exist_ok=True)
    for region in sorted({r["region"] for r in records}):
        rows = [r for r in records if r["region"] == region]
        best = max(rows, key=lambda r:len(r["spaced_views"]))
        names = best["spaced_views"][:6]
        if not names:
            continue
        sheet = Image.new("RGB", (128*len(names), 152))
        draw = ImageDraw.Draw(sheet)
        for i, name in enumerate(names):
            u, v = next(view["pixel"] for view in best["views"] if view["name"] == name)
            with Image.open(images/name) as photo:
                sheet.paste(photo.crop((u-64,v-64,u+64,v+64)), (128*i,0))
            draw.ellipse((128*i+60,60,128*i+68,68), outline="red")
            draw.text((128*i,130), name, fill="white")
        sheet.save(out / f"region-{region}.jpg")
    (out/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(views=len(views), support=support, occupied=occupied, cells=len(records),
                          regions=len({r["region"] for r in records}), sampled_images=len(source_hashes),
                          corroboration_candidates=sum(len(r["spaced_views"]) >= 2 for r in records))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.root, args.project, args.output)

