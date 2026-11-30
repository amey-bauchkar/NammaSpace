"""Replay a surface-constrained Gaussian appearance while preserving the input model."""
import argparse
from pathlib import Path
import struct

import numpy as np

from complete_room import write_combined
from scan_challenger import read_model
from namma.core.jsonio import sha256_file, write_json


def rebuild(parent, patch, output):
    if Path(output).resolve() in {Path(parent).resolve(), Path(patch).resolve()}:
        raise ValueError('A separate output file is required')
    header, _, fields, _ = read_model(parent)
    with np.load(patch, allow_pickle=False) as data:
        if str(data['parent']) != sha256_file(parent):
            raise ValueError('Surface evidence belongs to a different parent SPZ')
        opacity = data['parent_alpha']
        if opacity.dtype != np.uint8 or opacity.shape != (len(fields['alpha']),):
            raise ValueError('Invalid parent opacity table')
        if np.any(opacity > fields['alpha'][:, 0]):
            raise ValueError('Surface repair cannot increase the original foreground opacity')
        if 'moved_rows' in data:
            rows = data['moved_rows']
            if (rows.ndim != 1 or rows.dtype.kind not in 'iu' or np.any(rows < 0)
                    or np.any(rows >= len(opacity)) or np.any(rows[1:] <= rows[:-1])
                    or np.any(opacity[rows] == 0)):
                raise ValueError('Invalid surface-bound source indices')
            for name in ('position', 'rotation', 'scale', 'color', 'sh'):
                value = data['moved_' + name]
                if value.dtype != np.uint8 or value.shape != (len(rows), fields[name].shape[1]):
                    raise ValueError(f'Invalid reprojected attribute {name}')
                fields[name][rows] = value
        atlas_count, depth_count = int(data['atlas_count']), int(data['depth_count'])
        if min(atlas_count, depth_count) < 0:
            raise ValueError('Invalid surface sample counts')
        n = atlas_count + depth_count
        layer = {}
        for name in ('position', 'rotation', 'scale', 'color', 'alpha'):
            attribute = data[name]
            if attribute.shape != (n, fields[name].shape[1]) or attribute.dtype != np.uint8:
                raise ValueError(f'Invalid surface attribute {name}')
            layer[name] = attribute
        keep = opacity > 0
        retained = int(keep.sum())
        if not 0 < retained + n <= 5_000_000:
            raise ValueError('Gaussian count exceeds the supported range')
        fields['alpha'][:, 0] = opacity
        remaining = {name: value[keep] for name, value in fields.items()}
        updated = bytearray(header)
        struct.pack_into('<I', updated, 8, retained)
        count = write_combined(output, updated, remaining, [layer])
    return {'gaussians': count, 'retained': retained, 'atlas_samples': atlas_count, 'depth_samples': depth_count}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ('parent', 'patch', 'output'):
        cli.add_argument(argument, type=Path)
    args = cli.parse_args()
    write_json(args.output.with_suffix('.json'), rebuild(args.parent, args.patch, args.output))
