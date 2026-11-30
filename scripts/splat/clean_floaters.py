"""Measure airborne Gaussian centres and protruding axes against registered sensor depth.

The analysis uses only the explicitly supplied fit views. Editing operates on
stable row numbers in the exact evaluated SPZ. All other quantized fields pass
through unchanged, including the view-dependent colour coefficients.
"""
import argparse
from pathlib import Path
import struct

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import binary_erosion, maximum_filter, minimum_filter
from scipy.spatial import cKDTree

from scan_challenger import read_model
from complete_room import write_combined
from namma.capture import polycam_raw as pr
from namma.core.jsonio import load_strict, sha256_file, write_json


def bit_counts(mask):
    table = np.array([i.bit_count() for i in range(256)], dtype='u1')
    return table[mask.view('u1').reshape(-1, mask.dtype.itemsize)].sum(axis=1, dtype='u1')


def ray_votes(centres, capture, keys, transform, geometry, placement):
    """Count multi-view free-space rays. Nearby returns and depth edges protect thin surfaces."""
    free = np.zeros(len(centres), np.uint16)
    surface = np.zeros_like(free)
    directions = np.zeros(len(centres), np.uint32)
    time_groups = np.zeros_like(directions)
    photo_edges = np.zeros_like(free)
    mesh_free = np.zeros_like(free)
    mesh_edges = np.zeros_like(free)
    mesh_directions = np.zeros_like(directions)
    photo_sum = np.zeros((len(centres), 3), 'f4')
    photo_square = np.zeros_like(photo_sum)
    import open3d as o3d
    import cv2
    for i, key in enumerate(keys):
        depth, confidence = capture.raw_depth(key)
        h, w = depth.shape
        good = np.isfinite(depth) & (depth > .20) & (depth < 5.0)
        lower = minimum_filter(np.where(good, depth, 100.), size=5)
        upper = maximum_filter(np.where(good, depth, 0.), size=5)
        # A valid centre return alone is insufficient near silhouettes or missing depth.
        confident = minimum_filter((good & (confidence == 2)).astype('u1'), size=3).astype(bool)
        photo = cv2.resize(capture.raw_photo(key), (w, h), interpolation=cv2.INTER_AREA)
        edge = maximum_filter(cv2.Canny(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY), 32, 72), size=3) > 0
        pose = pr.opencv_c2w(transform @ capture.raw_pose(key)).astype('f4')
        k = pr.scaled_K(capture.raw_intrinsics(key), depth.shape)
        q = (centres - pose[:3, 3]) @ pose[:3, :3]
        z = q[:, 2]
        index = np.flatnonzero((z > .15) & (z < 12.) & (abs(q[:, 0]) < z) & (abs(q[:, 1]) < z))
        z = z[index]
        u = np.rint(k[0, 0] * q[index, 0] / z + k[0, 2]).astype('i4')
        v = np.rint(k[1, 1] * q[index, 1] / z + k[1, 2]).astype('i4')
        visible = (u >= 3) & (u < w-3) & (v >= 3) & (v < h-3)
        index, z, u, v = index[visible], z[visible], u[visible], v[visible]
        margin = .105 + .018 * z
        # Even a medium-confidence neighbouring return vetoes aggressive carving.
        near = good[v, u] & (confidence[v, u] >= 1) & (lower[v, u] <= z + margin) & (upper[v, u] >= z - margin)
        surface[index[near]] += 1
        clear = confident[v, u] & (lower[v, u] > z + margin + .075)
        # The scanned triangles supply a second visibility signal beyond LiDAR range.
        # Include a border of neighbouring rays to protect depth discontinuities.
        camera_mesh = placement @ pose
        yy, xx = np.mgrid[:h, :w]
        rays = np.empty((h,w,6), 'f4')
        rays[:,:,:3] = camera_mesh[:3,3]
        local = np.stack(((xx-k[0,2])/k[0,0], (yy-k[1,2])/k[1,1], np.ones((h,w))), axis=-1)
        rays[:,:,3:] = local @ camera_mesh[:3,:3].T
        hit = geometry.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        conservative = minimum_filter(np.where(np.isfinite(hit) & (hit < 16), hit, 0.), size=5)
        clear_mesh = conservative[v,u] > z + .24 + .02*z
        mx = index[clear_mesh]
        mesh_free[mx] += 1
        mesh_edges[mx] += edge[v[clear_mesh],u[clear_mesh]]
        radiance = photo[v[clear_mesh], u[clear_mesh]].astype('f4') / 255
        photo_sum[mx] += radiance
        photo_square[mx] += radiance * radiance
        delta_mesh = centres[mx] - pose[:3,3]
        sector_mesh = np.floor((np.arctan2(delta_mesh[:,0],delta_mesh[:,2])+np.pi)*12/(2*np.pi)).astype('u4')%12
        mesh_directions[mx] |= np.uint32(1) << sector_mesh
        ix = index[clear]
        free[ix] += 1
        photo_edges[ix] += edge[v[clear], u[clear]]
        delta = centres[ix] - pose[:3, 3]
        bearing = np.arctan2(delta[:, 0], delta[:, 2])
        sector = np.floor((bearing + np.pi) * 12 / (2*np.pi)).astype('u4') % 12
        directions[ix] |= np.uint32(1) << sector
        time_groups[ix] |= np.uint32(1) << np.uint32(min(31, i * 32 // len(keys)))
    denominator = np.maximum(mesh_free, 1)[:, None]
    variance = np.maximum(0, photo_square / denominator - (photo_sum / denominator)**2)
    return dict(free=free, surface=surface, edge=photo_edges, mesh_free=mesh_free, mesh_edges=mesh_edges,
                photo_scatter=np.sqrt(variance.mean(axis=1)),
                mesh_directions=bit_counts(mesh_directions), directions=bit_counts(directions), blocks=bit_counts(time_groups))


def probe_grid(fields, xyz):
    cell = .03
    scales = np.exp(fields['scale'].astype('f4') / 16 - 10)
    row, axis = np.nonzero(scales > .055)
    vec = fields['rotation'][row].astype('f4') / 127.5 - 1
    real = np.sqrt(np.maximum(0., 1 - (vec * vec).sum(1)))
    basis = np.eye(3)[axis]
    vectors = Rotation.from_quat(np.column_stack((vec, real))).apply(basis).astype('f4')
    offset = 2.2 * scales[row, axis, None] * vectors
    probes = np.concatenate((xyz, xyz[row] + offset, xyz[row] - offset))
    cells = np.floor(probes / cell).astype('i4')
    origin = cells.min(0)
    cells -= origin
    shape = cells.max(0) + 1
    packed, inverse = np.unique(np.ravel_multi_index(cells.T, shape), return_inverse=True)
    grid = ((np.column_stack(np.unravel_index(packed, shape)) + origin + .5) * cell).astype('f4')
    return grid, inverse, row, axis


def scanned_scene(mesh):
    import open3d as o3d
    from namma.studio.mesh_import import mesh_triangles
    geometry = o3d.t.geometry.RaycastingScene()
    verts, faces, _ = mesh_triangles(mesh.read_bytes(), scanned_only=True)
    geometry.add_triangles(o3d.core.Tensor(verts.astype('f4')), o3d.core.Tensor(faces.astype('uint32')))
    return geometry


def measure(asset, archive, mesh, plan, out):
    import open3d as o3d
    _, _, fields, xyz = read_model(asset)
    grid, inverse, row, axis = probe_grid(fields, xyz)
    geometry = scanned_scene(mesh)
    aligned = grid @ np.array(plan['placement'])[:3,:3].T + np.array(plan['placement'])[:3,3]
    distance = np.concatenate([geometry.compute_distance(o3d.core.Tensor(chunk.astype('f4'))).numpy()
                               for chunk in np.array_split(aligned, max(1, len(grid)//80000))])
    print(f'Checking {len(grid)} occupied cells and axis samples in {len(plan["train"])} sensor views', flush=True)
    with pr.PolycamExport(archive) as capture:
        votes = ray_votes(grid, capture, plan['train'], np.array(plan['camera_to_splat']), geometry, np.array(plan['placement']))
    np.savez_compressed(out, parent=sha256_file(asset), **votes, distance=distance, centres=inverse[:len(xyz)].astype('i4'),
                        plus=inverse[len(xyz):len(xyz)+len(row)].astype('i4'),
                        minus=inverse[len(xyz)+len(row):].astype('i4'), row=row.astype('i4'), axis=axis.astype('u1'))


def walk_evidence(asset, archive, mesh, plan, package_dir, out):
    """Probe the sight lines from navigable eyes and check distance to actual LiDAR returns."""
    import open3d as o3d
    _, _, fields, xyz = read_model(asset)
    grid, _, _, _ = probe_grid(fields, xyz)
    package = load_strict(package_dir / 'scene_package.json')
    frame = np.array(package['appearance']['splat']['to_model']['matrix_row_major']).reshape(4,4)
    placement = np.array(plan['placement'])
    geometry = scanned_scene(mesh)
    roam = load_strict(package_dir / package['roam'])
    allowed = np.array([np.repeat(np.arange(len(r))%2, r) for r in roam['rows']], bool)
    # Keep the test eyes comfortably inside the permitted walking area.
    allowed = binary_erosion(allowed, iterations=max(1, round(.15 / roam['cell'])))
    rz, cx = np.nonzero(allowed)
    walk_xz = (np.column_stack((cx, rz)) + .5) * roam['cell'] + roam['origin_xz']
    tree = cKDTree(walk_xz)
    model = grid @ frame[:3,:3].T + frame[:3,3]
    xz = model[:,[0,2]]
    distance_to_walk = tree.query(xz, workers=3)[0]
    eligible = np.flatnonzero((model[:,1] > .20) & (model[:,1] < 2.45) & (distance_to_walk < .80))
    target = grid[eligible] @ placement[:3,:3].T + placement[:3,3]
    mesh_from_model = placement @ np.linalg.inv(frame)
    directions = np.zeros(len(grid),'u1')
    for angle in np.arange(8)*np.pi/4:
        wanted = xz[eligible] + 1.05*np.array([np.cos(angle),np.sin(angle)])
        d, idx = tree.query(wanted, workers=3)
        valid = np.flatnonzero(d < .42)
        origin = np.empty((len(valid),3))
        origin[:,[0,2]] = walk_xz[idx[valid]]
        origin[:,1] = package['eye_height_units']
        origin = origin @ mesh_from_model[:3,:3].T + mesh_from_model[:3,3]
        delta = target[valid] - origin
        rays = np.column_stack((origin, delta)).astype('f4')
        hit = geometry.cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        length = np.linalg.norm(delta, axis=1)
        clear = ((length > .35) & np.isfinite(hit) & ((hit-1)*length > .22) & (hit*length < 13))
        directions[eligible[valid[clear]]] += 1
    measured = []
    with pr.PolycamExport(archive) as capture:
        for key in plan['train']:
            depth, conf = capture.raw_depth(key)
            pose = np.array(plan['camera_to_splat']) @ capture.raw_pose(key)
            points, _ = pr.backproject(depth, pr.scaled_K(capture.raw_intrinsics(key),depth.shape), pose,
                                       mask=(conf==2)&(depth>.2)&(depth<4.5), stride=4)
            measured.append(points)
    actual = np.unique(np.rint(np.concatenate(measured)/.025).astype('i4'),axis=0)*.025
    nearest = cKDTree(actual).query(grid, workers=3)[0].astype('f4')
    np.savez_compressed(out, parent=sha256_file(asset), directions=directions, return_distance=nearest,
                        walk_distance=distance_to_walk.astype('f4'))


def classify_air(votes, *, include_distant, use_parallax=False):
    """Require corroboration and give nearby surfaces and photographic silhouettes vetoes."""
    free = votes['free'].astype('i4')
    near = votes['surface']
    mesh = votes['mesh_free'].astype('i4')
    sensor = ((free >= 3) & ((votes['directions'] >= 2) | (votes['blocks'] >= 2))
              & (near <= .18 * free) & (votes['distance'] > .10) & (votes['edge'] <= .6 * free))
    paired = ((free >= 1) & (mesh >= 4) & (votes['mesh_directions'] >= 2)
              & (near == 0) & (votes['distance'] > .15) & (votes['mesh_edges'] < .55 * mesh))
    distant = ((mesh >= 6) & (votes['mesh_directions'] >= 2) & (near == 0)
               & (votes['distance'] > .23) & (votes['mesh_edges'] < .40 * mesh))
    air = sensor | paired | (include_distant & distant)
    if use_parallax:
        # The background changes across camera directions at this putative 3-D point.
        # This allows testing cluttered backgrounds where an edge alone is ambiguous.
        multiple_views = (mesh >= 4) & (votes['mesh_directions'] >= 2)
        unsupported = (near == 0) & (votes['distance'] > .16)
        inconsistent = votes['photo_scatter'] >= .10
        air |= multiple_views & unsupported & (inconsistent | (votes['mesh_edges'] < .42 * mesh))
    return air


def make_edits(asset, observations, output, *, include_distant, use_parallax=False, walk_observations=None,
               walk_clearance=.18, min_walk_radius=0.):
    _, _, fields, _ = read_model(asset)
    parent = sha256_file(asset)
    with np.load(observations, allow_pickle=False) as votes:
        if str(votes['parent']) != parent:
            raise ValueError('Visibility observations belong to another Gaussian model')
        air = classify_air(votes, include_distant=include_distant, use_parallax=use_parallax)
        confirmed_centres = air[votes['centres']]
        if walk_observations is not None:
            with np.load(walk_observations, allow_pickle=False) as walk:
                if str(walk['parent']) != parent:
                    raise ValueError('Walk observations belong to another Gaussian model')
                # A point in the walking footprint needs several clear mesh sight lines,
                # independent sensor clearance and zero neighbourhood surface returns.
                aisle = ((walk['directions'] >= 3) & (walk['return_distance'] > walk_clearance)
                         & (votes['distance'] > walk_clearance) & (votes['surface'] == 0)
                         & (walk['walk_distance'] < .38))
                air |= aisle
        remove = air[votes['centres']]
        if min_walk_radius > 0:
            # Small samples can still carry an incompletely scanned fixture.
            # Apply walking-only removal to the larger, visible obstructions.
            size = np.exp(fields['scale'].max(axis=1).astype('f4') / 16 - 10)
            remove &= confirmed_centres | (size >= min_walk_radius)
        row, axis = votes['row'], votes['axis']
        tails = air[votes['plus']] | air[votes['minus']]
        trim = ~remove[row] & tails
        row, axis = row[trim], axis[trim]
        # Do not translate a supported centre. Shorten only the axis whose outer
        # footprint reaches confirmed empty space. The logarithmic SPZ step is 1/16.
        values = np.maximum(0, fields['scale'][row,axis].astype('i4') - 11).astype('u1')
    np.savez_compressed(output, parent=parent, remove=np.flatnonzero(remove).astype('i4'),
                        rows=row, axes=axis, values=values)


def replay(asset, edits, output):
    if Path(output).resolve() in (Path(asset).resolve(), Path(edits).resolve()):
        raise ValueError('Cleanup requires a separate output file')
    head, _, fields, xyz = read_model(asset)
    with np.load(edits, allow_pickle=False) as edit:
        if sha256_file(asset) != str(edit['parent']):
            raise ValueError('The cleanup belongs to another Gaussian model')
        remove, rows, axes, values = (edit[k] for k in ('remove', 'rows', 'axes', 'values'))
        if any(a.ndim != 1 or a.dtype.kind not in 'ui' for a in (remove, rows, axes, values)):
            raise ValueError('Invalid cleanup table')
        if not (len(axes) == len(rows) == len(values)) or np.any(axes > 2) or np.any(values > 255):
            raise ValueError('Invalid Gaussian axis edits')
        if any(np.any(a < 0) or np.any(a >= len(xyz)) for a in (remove, rows)) or np.any(axes < 0) or np.any(values < 0):
            raise ValueError('Invalid Gaussian index or scale')
        if np.any(values > fields['scale'][rows, axes]) or np.intersect1d(rows, remove).size:
            raise ValueError('Cleanup must only shorten surviving Gaussian axes')
        if len(np.unique(remove)) != len(remove) or len(np.unique(rows.astype('int64') * 3 + axes)) != len(rows):
            raise ValueError('Duplicate Gaussian edit')
        keep = np.ones(len(xyz), bool)
        keep[remove] = False
        if not np.any(keep):
            raise ValueError('Cannot remove the entire appearance')
        fields['scale'][rows, axes] = values
        header = bytearray(head)
        struct.pack_into('<I', header, 8, int(keep.sum()))
        write_combined(output, header, {k:v[keep] for k,v in fields.items()}, [])
        return dict(gaussians=int(keep.sum()), removed=len(remove), shortened_axes=len(rows),
                    shortened_gaussians=len(np.unique(rows)), parent=sha256_file(asset))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='operation', required=True)
    analyze = sub.add_parser('measure')
    for key in ('asset','archive','mesh','plan','output'):
        analyze.add_argument(key,type=Path)
    walk = sub.add_parser('walk')
    for key in ('asset','archive','mesh','plan','package','output'):
        walk.add_argument(key,type=Path)
    select = sub.add_parser('select')
    for key in ('asset','observations','output'):
        select.add_argument(key,type=Path)
    select.add_argument('--include-distant', action='store_true')
    select.add_argument('--use-parallax', action='store_true')
    select.add_argument('--walk-observations', type=Path)
    select.add_argument('--walk-clearance', type=float, default=.18)
    select.add_argument('--min-walk-radius', type=float, default=0.)
    apply = sub.add_parser('replay')
    for key in ('asset','edits','output'):
        apply.add_argument(key,type=Path)
    args = cli.parse_args()
    if args.operation == 'measure':
        measure(args.asset, args.archive, args.mesh, load_strict(args.plan), args.output)
    elif args.operation == 'walk':
        walk_evidence(args.asset, args.archive, args.mesh, load_strict(args.plan), args.package, args.output)
    elif args.operation == 'select':
        make_edits(args.asset, args.observations, args.output, include_distant=args.include_distant,
                   use_parallax=args.use_parallax, walk_observations=args.walk_observations,
                   walk_clearance=args.walk_clearance, min_walk_radius=args.min_walk_radius)
    else:
        write_json(args.output.with_suffix('.json'), replay(args.asset, args.edits, args.output))
