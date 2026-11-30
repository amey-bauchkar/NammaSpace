"""Transfer registered photographic detail to a Gaussian model in its original frame.

The private NPZ contains surface samples and visibility-checked training-photo
observations. Its coordinates and quaternions are in the scanned mesh frame.
Source harmonics and opacity stay in the original Gaussian coordinate system.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from namma.core.jsonio import load_strict, write_json
from namma.studio.splat_spz import ply_to_spz, read_spz

C0 = .28209479177


def write_gaussians(path, base, detail):
    fields = [k for k, array in base.items() if isinstance(array, np.ndarray)]
    count = len(base['x']) + len(detail['x'])
    with path.open('wb') as stream:
        props = ''.join(f'property float {key}\n' for key in fields)
        stream.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {count}\n{props}end_header\n'.encode('ascii'))
        for model in (base, detail):
            for start in range(0, len(model['x']), 4096):
                size = min(4096, len(model['x']) - start)
                block = np.zeros((size, len(fields)), dtype='<f4')
                for col, key in enumerate(fields):
                    if key in model:
                        block[:, col] = model[key][start:start + size]
                stream.write(block.tobytes())


def interpolate_radiance(base, detail, surface, ids, colors, labels, counts, variation, mesh_centers, opacity):
    # Use the coarse Gaussian field for exposure and directional lighting. Carry
    # high frequencies from the original scan and from corroborated observations.
    texture = surface['texture']
    block_mean = np.column_stack([np.bincount(labels, texture[:, c]) / counts for c in range(3)])
    tree = cKDTree(mesh_centers)
    dc = np.stack([base[f'f_dc_{c}'] for c in range(3)], axis=1)
    names = [f'f_rest_{j}' for j in range(3 * ((base['sh_degree'] + 1) ** 2 - 1))]
    if names:
        harmonics = np.stack([base[key] for key in names], axis=1)
        interpolated = np.zeros((len(ids), len(names)), np.float32)
    for start in range(0, len(ids), 12000):
        batch = ids[start:start + 12000]
        dest = slice(start, start + len(batch))
        distances, neighbours = tree.query(surface['xyz'][batch], k=list(range(1, min(12, len(mesh_centers)) + 1)), workers=3)
        weights = (opacity[neighbours] + .03) * np.exp(-((distances - distances[:, :1]) / .055) ** 2)
        weights /= weights.sum(axis=1, keepdims=True)
        prior = (dc[neighbours] * weights[:, :, None]).sum(1)
        high = texture[batch] - block_mean[labels[batch]]
        trust = np.where(surface['supported'][batch], .2 + .54 * np.clip(surface['saliency'][batch] / 7, 0, 1),
                         .08 + .26 * np.clip(variation[batch] / .065, 0, 1))[:, None]
        corrected = trust * (colors[dest] - .5) / C0 + (1 - trust) * (prior + 1.05 * high / C0)
        for c in range(3):
            detail[f'f_dc_{c}'][dest] = corrected[:, c]
        if names:
            interpolated[dest] = np.einsum('nk,nkj->nj', weights, harmonics[neighbours]) * (1 - trust)
    if names:
        detail.update(zip(names, interpolated.T))


def corner_strength(xyz, quats):
    """Normal dispersion across two overlapping grids highlights corners and thin trim."""
    normals = Rotation.from_quat(quats[:, [1, 2, 3, 0]]).apply([0, 0, 1])
    result = np.zeros(len(xyz))
    for shift in (0, .5):
        coords = np.floor((xyz - xyz.min(0)) / .16 + shift).astype(np.int32)
        keys = np.ravel_multi_index(coords.T, tuple(coords.max(0) + 1))
        _, index = np.unique(keys, return_inverse=True)
        count = np.bincount(index)
        energy = np.zeros(len(count))
        for j in range(3):
            for k in range(j, 3):
                moment = np.bincount(index, normals[:, j] * normals[:, k]) / count
                energy += moment ** 2 * (1 if j == k else 2)
        result = np.maximum(result, np.clip((1 - energy[index] - .07) / .25, 0, 1))
    return result


def refine(parent, samples, transform, out, *, strength, radiance=False, edge_support=False, corners=False):
    if not 0 < strength <= 1:
        raise ValueError('detail strength must be in (0, 1]')
    base = read_spz(parent)
    with np.load(samples, allow_pickle=False) as data:
        surface = {key: data[key] for key in data.files}
    xyz, texture = surface['xyz'], surface['texture']
    T = np.asarray(transform, float)
    if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1]) or not np.allclose(T[:3,:3].T @ T[:3,:3], np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(T[:3,:3]), 1):
        raise ValueError('detail requires a rigid transform into the mesh frame')
    cells = np.floor((xyz - xyz.min(0)) / .07).astype(np.int32)
    indices = np.ravel_multi_index(cells.T, tuple(cells.max(0) + 1))
    _, labels = np.unique(indices, return_inverse=True)
    counts = np.bincount(labels)
    luminance = texture @ np.array([.299, .587, .114])
    local_mean = np.bincount(labels, luminance) / counts
    variation = np.sqrt(np.maximum(0, np.bincount(labels, luminance ** 2) / counts - local_mean ** 2))[labels]
    contrast = np.maximum(variation, np.minimum(surface['saliency'], 18) / 160)
    signal = np.clip((contrast - .012) / .058, 0, 1) * np.clip(surface['support'] / 3, 0, 1) * surface['supported']
    if radiance:
        shell = .35 + .65 * np.clip(variation / .048, 0, 1)
        if edge_support:
            shell = np.clip((variation - .012) / .042, 0, 1) * (.3 + .7 * np.clip(surface['support'] / 3, 0, 1))
            if corners:
                shell = np.maximum(shell, corner_strength(xyz, surface['quat']))
        signal = np.where(surface['observed_surface'], np.maximum(signal, shell), signal)
    centers = np.column_stack([base[k] for k in ('x', 'y', 'z')]) @ T[:3, :3].T + T[:3, 3]
    distances, nearest = cKDTree(xyz).query(centers, k=list(range(1, min(len(xyz), 7) + 1)), workers=3)
    nearby = np.mean(signal[nearest] * np.exp(-np.maximum(0, distances - .025) / .065), axis=1)
    old_alpha = 1 / (1 + np.exp(-base['opacity']))
    alpha = old_alpha * (1 - strength * (.98 if radiance else .88) * nearby)
    base['opacity'] = np.log(np.clip(alpha, 1e-6, 1 - 1e-6) / np.clip(1 - alpha, 1e-6, 1))
    opacity = strength * signal * .98
    ids = np.flatnonzero(opacity > .025)
    if not len(ids):
        raise ValueError('no supported Gaussian detail samples')
    colors = surface['rgb'][ids] * .87 + texture[ids] * .13
    inv = np.linalg.inv(T)
    positions = xyz[ids] @ inv[:3, :3].T + inv[:3, 3]
    rotation = Rotation.from_matrix(inv[:3, :3]) * Rotation.from_quat(surface['quat'][ids][:, [1, 2, 3, 0]])
    detail = dict(zip(('x', 'y', 'z'), positions.T))
    detail['opacity'] = np.log(opacity[ids] / (1 - opacity[ids]))
    for prefix, values in [('rot', rotation.as_quat()[:, [3, 0, 1, 2]]),
                           ('scale', np.log(surface['scales'][ids] * np.array([.82, .82, .9]))), ('f_dc', (colors - .5) / C0)]:
        detail.update({f'{prefix}_{j}': v for j, v in enumerate(values.T)})
    if radiance:
        interpolate_radiance(base, detail, surface, ids, colors, labels, counts, variation, centers, old_alpha)
    write_gaussians(out, base, detail)
    return ply_to_spz(out, out.with_suffix('.spz'), min_opacity=.01)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'samples', 'transform', 'out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--radiance', action='store_true')
    parser.add_argument('--edge-support', action='store_true')
    parser.add_argument('--corners', action='store_true')
    parser.add_argument('--strength', type=float, required=True)
    args = parser.parse_args()
    placement = load_strict(args.transform)['T_mesh_from_splat']
    result = refine(args.parent, args.samples, placement, args.out, strength=args.strength, radiance=args.radiance,
                    edge_support=args.edge_support, corners=args.corners)
    write_json(args.out.with_suffix('.json'), result)
