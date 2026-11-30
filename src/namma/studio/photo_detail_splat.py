"""Rebuild an opted-in photoreal appearance from its private, registered photo samples."""
import re
import sys
import tempfile
import time
from pathlib import Path

from namma import PROJECT_ROOT
from namma.capture.polycam_report import find_raw_zip
from namma.core import timefmt
from namma.core.jsonio import load_strict, sha256_file
from namma.recon.runner import run_step
from namma.studio.pipeline import RunContext
from namma.studio.registered_photo_splat import _active, _check_transform, install_registered, placement_check
from namma.studio.splat_baseline import MIN_WITHIN_5CM, SplatError

PROFILE = 'registered_photo_detail'
METHOD = '3D Gaussian splats with detail from registered capture photographs'
SCRIPT = PROJECT_ROOT / 'scripts/splat/refine_photo_detail.py'


def run_detail(project, run_id, digest, *, timeout_s, progress, cancel_file=None):
    run = Path(project) / 'runs' / run_id
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
        raise SplatError('Invalid photoreal detail recipe identifier.')
    directory = run / 'appearance_versions/evidence/photo-detail' / digest
    manifest = directory / 'recipe.json'
    _active(cancel_file)
    progress('Checking the registered photo observations and original capture', .03)
    if not manifest.is_file() or sha256_file(manifest) != digest:
        raise SplatError('The selected photoreal recipe is missing or has changed.')
    recipe = load_strict(manifest)
    if recipe['version'] != 1 or recipe['run'] != run_id:
        raise SplatError('The selected detail recipe belongs to a different run or version.')
    T = _check_transform(recipe['T_mesh_from_splat']).tolist()
    archive = find_raw_zip(project)
    inputs = {'mesh': run / '60_texture/lod0.glb', 'archive': archive, 'parent': directory / 'parent.spz',
              'samples': directory / 'samples.npz'}
    for key, path in inputs.items():
        if not path or not path.is_file() or sha256_file(path) != recipe['inputs'][key]:
            raise SplatError(f'The photoreal recipe failed its input check for {key}.')
    ctx = RunContext(project, run_id, load_strict(run / 'config.json')['config'])
    jobs = run / '65_splat'
    jobs.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=jobs, prefix='photo-detail-'))
    ply = work / 'room.ply'
    argv = [sys.executable, '-u', SCRIPT, inputs['parent'], inputs['samples'], manifest, ply,
            '--strength', str(recipe['strength'])]
    if recipe['radiance']:
        argv.append('--radiance')
    if recipe['edge_support']:
        argv.append('--edge-support')
    if recipe.get('corners'):
        argv.append('--corners')
    _active(cancel_file)
    start = time.monotonic()
    progress('Reconstructing Gaussian detail from the cached photographic observations', .18)
    run_step('photo_detail', argv, work / 'logs', timeout_s=timeout_s, cancel_file=cancel_file)
    spz = ply.with_suffix('.spz')
    _active(cancel_file)
    if sha256_file(spz) != recipe['accepted_spz_sha256']:
        raise SplatError('The rebuilt Gaussian appearance differs from the evaluated version.')
    progress('Checking the rebuilt model against the scanned surface', .9)
    compression = load_strict(ply.with_suffix('.json'))
    fit = placement_check(spz, inputs['mesh'].read_bytes(), T)
    if fit['within_5cm'] < MIN_WITHIN_5CM:
        raise SplatError('The rebuilt Gaussian appearance failed its placement check.')
    metadata = {'file': f'splat-{work.name}.spz', 'profile': PROFILE, 'method': METHOD, 'created_at': timefmt.now_iso(),
                'T_mesh_from_splat': T, 'fit': fit, 'splats': compression['splats_out'], 'compression': compression,
                'inputs': {'train': recipe['photos'], 'depth_loss': 0}, 'recipe_sha256': digest}
    package = install_registered(ctx, spz, metadata, work, cancel_file)
    progress('Done', 1)
    return {'package_id': package, 'splats': metadata['splats'], 'bytes': spz.stat().st_size, 'fit': fit,
            'profile': PROFILE, 'keyframes': recipe['photos'], 'poses': 'registered capture photographs',
            'train_seconds': round(time.monotonic() - start, 1)}
