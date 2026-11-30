"""Build a private Gaussian appearance layer from registered RGB and measured LiDAR.

Measured surfels and interpolated backing surfaces are kept in separate tables.
The parent SPZ is immutable. Existing Gaussian attributes are copied directly
from the quantized parent unless an explicit appearance correction is supplied.
"""
import argparse
import gzip
from pathlib import Path
import struct
import sys

import numpy as np

from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from namma.capture import polycam_raw as pr
from namma.core.jsonio import load_strict, sha256_file, write_json

from scan_challenger import read_model


def encode_surface(points, normals, rgb, alpha, width, thickness, bits):
    fixed = np.rint(points * (1 << bits)).astype(np.int32)
    if np.any(np.abs(fixed) >= (1 << 23)):
        raise ValueError('Gaussian coordinates exceed the SPZ fixed-point extent')
    position = ((fixed[:, :, None] >> np.array([0, 8, 16])) & 255).astype(np.uint8).reshape(-1, 9)
    # The short local Z axis follows the surface normal. Rotation about Z does not affect a circular footprint.
    angle = np.arccos(np.clip(normals[:, 2], -1, 1))
    axis = np.stack((-normals[:, 1], normals[:, 0], np.zeros(len(points))), axis=1)
    length = np.linalg.norm(axis, axis=1)
    axis /= np.maximum(length[:, None], 1e-7)
    axis[length < 1e-7] = [1, 0, 0]
    rotation = axis * np.sin(angle / 2)[:, None]
    sizes = np.broadcast_to(np.stack(np.broadcast_arrays(width, width, thickness), axis=-1), (len(points), 3))
    return {
        'position': position,
        'rotation': np.clip(np.rint(rotation * 127.5 + 127.5), 0, 255).astype('u1'),
        'alpha': np.broadcast_to(np.rint(np.asarray(alpha) * 255).astype('u1'), (len(points),))[:, None],
        'scale': np.clip(np.rint((np.log(sizes) + 10) * 16), 0, 255).astype('u1'),
        'color': np.clip(np.rint(((rgb - .5) / .28209479177 * .15 + .5) * 255), 0, 255).astype('u1'),
    }


def write_combined(path, header, fields, additions):
    magic, version, n, degree, bits, flags, reserved = struct.unpack('<IIIBBBB', header)
    count = n + sum(len(layer['alpha']) for layer in additions)
    with Path(path).open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=5, mtime=0) as out:
        out.write(struct.pack('<IIIBBBB', magic, version, count, degree, bits, flags, reserved))
        for name, value in fields.items():
            if not value.shape[1]:
                continue
            if len(value):
                out.write(memoryview(value).cast('B'))
            for layer in additions:
                if name == 'sh':
                    # Zero higher harmonics for the measured or interpolated diffuse colour.
                    for start in range(0, len(layer['alpha']), 16000):
                        chunk = min(16000, len(layer['alpha']) - start)
                        out.write(bytes([128]) * chunk * value.shape[1])
                else:
                    out.write(np.ascontiguousarray(layer[name]).tobytes())
    return count


def opening_mask(points, inferred_normals, roomplan, camera_to_splat):
    """Discard inferred wall samples inside a documented door or window footprint."""
    clear = np.zeros(len(points), dtype=bool)
    for obj in [*roomplan.get('doors', []), *roomplan.get('windows', []), *roomplan.get('openings', [])]:
        transform = camera_to_splat @ pr.column_major(obj['transform'])
        local = (points-transform[:3,3]) @ transform[:3,:3]
        width, height = obj['dimensions'][:2]
        clear |= ((np.abs(inferred_normals @ transform[:3,2]) > .75) & (np.abs(local[:,0]) < width/2+.045)
                  & (np.abs(local[:,1]) < height/2+.045) & (np.abs(local[:,2]) < .32))
    return clear


def stabilize_chroma(fields, xyz, obs, fit, neutral):
    """Shrink hue variations toward nearby neutral RGB observations while keeping the original luminance."""
    reliable = np.clip(fit['weight'] / 4, 0, 1) * np.clip(1 - fit['std'] / .18, 0, 1)
    tree = cKDTree(obs['xyz'])
    luma = np.array([.299, .587, .114])
    for start in range(0, len(xyz), 80000):
        section = slice(start, start + 80000)
        distance, neighbours = tree.query(xyz[section], k=5, workers=3)
        weight = np.exp(-(distance / .105) ** 2) * reliable[neighbours]
        total = weight.sum(1)
        local = np.sum(weight[:, :, None] * obs['rgb'][neighbours], axis=1) / np.maximum(total, 1e-7)[:, None]
        chroma = local - (local @ luma)[:, None]
        strength = neutral * np.clip(total / 2.1, 0, 1) * np.clip((.14 - np.ptp(local, axis=1)) / .09, 0, 1)
        color = fields['color'][section].astype('f4')
        target = (color @ luma.astype('f4'))[:, None] + chroma * (255 * .15 / .28209479177)
        fields['color'][section] = np.clip(np.rint(color + strength[:, None] * (target - color)), 0, 255).astype('u1')
        if fields['sh'].shape[1]:
            directional = fields['sh'][section].reshape(len(color), -1, 3)
            original = directional.astype('f4')
            brightness = original @ luma.astype('f4')
            delta = .85 * strength[:, None, None] * (brightness[:, :, None] - original)
            directional[:] = np.clip(np.rint(original + delta), 0, 255).astype('u1')


def build(parent, observation, backing, evidence, roomplan, transform, out, *, visibility, denoise, neutral):
    head, _, fields, xyz = read_model(parent)
    bits = head[13]
    with np.load(observation, allow_pickle=False) as data:
        obs = dict(data)
    with np.load(backing, allow_pickle=False) as data:
        inferred = dict(data)
    with np.load(evidence, allow_pickle=False) as data:
        fit = dict(data)

    if denoise:
        smooth_radiance(fields, xyz, obs, fit, denoise)
    if neutral:
        stabilize_chroma(fields, xyz, obs, fit, neutral)

    # Use measured geometry only where several confident observations share a voxel.
    normal = obs['normals']
    opacity = np.clip(.78 * np.clip(fit['gap'] * 2.6, 0, 1), 0, .80)
    measured = (opacity > .023) & (obs['votes'] >= 2)
    color = np.where((fit['weight'] > 1.5)[:, None], .7 * obs['rgb'] + .3 * fit['mean_rgb'], obs['rgb'])
    anchors = encode_surface(obs['xyz'][measured] - normal[measured] * .022, normal[measured], color[measured],
                             opacity[measured], float(obs['cell']) * .94, .0045, bits)

    # Inferred fill belongs behind the scanned room. Recorded openings, measured free space and opaque
    # foreground seen during training each veto a proposed background sample independently.
    pts, n = inferred['xyz'], inferred['normals']
    openings = opening_mask(pts, n, roomplan, transform)
    free_space = (fit['free'] >= 2) & (fit['free'] > .3 * (fit['near'] + 1))
    with np.load(visibility, allow_pickle=False) as validated:
        keep = ~openings & ~free_space & validated['keep']
        offset = float(validated['offset'])
    _, nearest = cKDTree(fit['centers']).query(pts, workers=3)
    towards = ((fit['centers'][nearest] - pts) * n).sum(1) > 0
    face = n * np.where(towards, 1, -1)[:, None]
    back = encode_surface(pts[keep] - face[keep] * offset, face[keep], inferred['rgb'][keep], .96,
                          float(inferred['spacing']) * .91, .007, bits)
    count = write_combined(out, head, fields, [anchors, back])
    return {'parent': sha256_file(parent), 'gaussians': count, 'source_gaussians': len(xyz),
            'measured_added': int(measured.sum()), 'inferred_added': int(keep.sum()),
            'opening_samples_excluded': int(openings.sum()), 'free_space_samples_excluded': int((free_space & ~openings).sum())}


def smooth_radiance(fields, xyz, obs, fit, strength):
    """Edge-aware spatial filtering of a trained Gaussian's colour and directional coefficients.

    The nearby photographs control the filter strength. Quantized opacity, geometry,
    orientations and positions are untouched by this filter.
    """
    tree = cKDTree(obs['xyz'])
    flat = np.clip(1 - fit['texture'] / .036, 0, 1) * np.clip(1 - obs['scatter'] / .16, 0, 1)
    flat *= np.clip(fit['weight'] / 2, 0, 1)
    trust = np.zeros(len(xyz), np.float32)
    for start in range(0, len(xyz), 90000):
        section = slice(start, start + 90000)
        distance, neighbours = tree.query(xyz[section], k=4, workers=3)
        weight = np.exp(-(distance / .18) ** 2)
        trust[section] = (flat[neighbours] * weight).sum(1) / np.maximum(weight.sum(1), 1)
    mass = (fields['alpha'][:, 0].astype('f4') / 255) ** .75 + .015
    luminance = fields['color'].astype('f4') @ np.array([.299, .587, .114], dtype='f4')
    # Stagger the cell and luminance bins to avoid an abrupt transition at their boundaries.
    groups = []
    radius = .145 + .27 * max(0, strength - 1)
    origin = xyz.min(0)
    for shift in (0., .5):
        cells = np.floor((xyz - origin) / radius + shift).astype('i4')
        intensity = np.floor(luminance / 38 + shift).astype('i4')
        shape = (*tuple(cells.max(0) + 1), int(intensity.max() + 1))
        keys = np.ravel_multi_index((*cells.T, intensity), shape)
        _, index = np.unique(keys, return_inverse=True)
        groups.append((index, np.bincount(index, mass)))
    blend = np.clip(strength * (.23 + .77 * trust), 0, 1)
    for source in (fields['color'], fields['sh']):
        for channel in range(source.shape[1]):
            raw = source[:, channel].astype('f4')
            target = np.zeros(len(raw), dtype='f4')
            for index, total_mass in groups:
                average = np.bincount(index, raw * mass) / total_mass
                target += .5 * average[index]
            source[:, channel] = np.clip(np.rint(raw + blend * (target - raw)), 0, 255).astype('u1')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    recipe=load_strict(args.recipe)
    bundle=args.recipe.parent
    inputs={k:bundle/(k+'.npz') for k in ('observed','backing','evidence','visibility')}
    report=build(bundle/'parent.spz',inputs['observed'],inputs['backing'],inputs['evidence'],
                 load_strict(bundle/'openings.json'),np.asarray(recipe['camera_to_splat']),args.output,
                 visibility=inputs['visibility'],**recipe['settings'])
    write_json(args.output.with_suffix('.json'),report)

