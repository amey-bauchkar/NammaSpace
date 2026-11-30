"""Replay a selected Gaussian room repair from its private, content-addressed observations."""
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
from namma.studio.registered_photo_splat import _active, _check_transform, install_registered
from namma.studio.splat_baseline import SplatError

PROFILE = 'measured_room_completion'
FILES = ('parent.spz', 'observed.npz', 'backing.npz', 'evidence.npz', 'visibility.npz', 'openings.json')
SCRIPT = PROJECT_ROOT / 'scripts/splat/complete_room.py'
CLEANUP_SCRIPT = PROJECT_ROOT / 'scripts/splat/clean_floaters.py'
CLEANUP_FILES = ('parent.spz', 'cleanup.npz')
SURFACE_SCRIPT = PROJECT_ROOT / 'scripts/splat/surface_appearance.py'
RECIPE_FILES = {1: FILES, 2: CLEANUP_FILES, 3: ('parent.spz', 'surface.npz')}


def verified_recipe(run, digest):
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
        raise SplatError('Invalid room completion recipe identifier.')
    bundle = run / 'appearance_versions/evidence/room-completion' / digest
    path = bundle / 'recipe.json'
    if not path.is_file() or sha256_file(path) != digest:
        raise SplatError('The selected Gaussian room repair recipe is missing or has changed.')
    recipe = load_strict(path)
    if recipe['version'] not in RECIPE_FILES or recipe['run_id'] != run.name:
        raise SplatError('The Gaussian room repair belongs to a different run or version.')
    _check_transform(recipe['camera_to_splat'])
    _check_transform(recipe['placement'])
    for filename in RECIPE_FILES[recipe['version']]:
        source = bundle / filename
        if not source.is_file() or sha256_file(source) != recipe['files'][filename]:
            raise SplatError(f'The room repair input failed verification: {filename}')
    return path, recipe


def rebuild(project, run_id, digest, *, timeout_s, progress, cancel_file=None):
    run = Path(project) / 'runs' / run_id
    _active(cancel_file)
    progress('Checking the capture, measured surfaces and selected appearance', .03)
    path, recipe = verified_recipe(run, digest)
    archive = find_raw_zip(project)
    if not archive or sha256_file(archive) != recipe['archive_sha256'] or sha256_file(run/'60_texture/lod0.glb') != recipe['mesh_sha256']:
        raise SplatError('The source capture or mesh differs from the evaluated room repair.')
    ctx = RunContext(project, run_id, load_strict(run / 'config.json')['config'])
    jobs = run / '65_splat'
    jobs.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=jobs, prefix='room-completion-'))
    model = work / 'room.spz'
    _active(cancel_file)
    cleanup = recipe['version'] == 2
    surface = recipe['version'] == 3
    if surface:
        progress('Rebuilding the Gaussian appearance on captured surfaces', .15)
        command = [SURFACE_SCRIPT, path.parent / 'parent.spz', path.parent / 'surface.npz', model]
    elif cleanup:
        progress('Removing floating splats from the verified appearance', .15)
        command = [CLEANUP_SCRIPT, 'replay', path.parent / 'parent.spz', path.parent / 'cleanup.npz', model]
    else:
        progress('Rebuilding the photoreal view and its gap fills', .15)
        command = [SCRIPT, path, model]
    start = time.monotonic()
    run_step('complete_room', [sys.executable, '-u', *command], work / 'logs',
             timeout_s=timeout_s, cancel_file=cancel_file)
    _active(cancel_file)
    if sha256_file(model) != recipe['selected_sha256']:
        raise SplatError('The rebuilt Gaussian view differs from the evaluated release.')
    stats = load_strict(model.with_suffix('.json'))
    meta = {'file': f'splat-{work.name}.spz', 'profile': PROFILE, 'method': 'Photo-trained 3D Gaussians with LiDAR-supported samples and estimated gap fills',
            'created_at': timefmt.now_iso(), 'T_mesh_from_splat': recipe['placement'], 'fit': recipe['fit'],
            'splats': stats['gaussians'], 'recipe_sha256': digest, 'training': recipe['parent_training'],
            'inputs': {'source_photos': recipe['source_photos'], 'repair_photos': recipe['repair_photos'],
                       'sensor': 'high-confidence ARKit LiDAR',
                       'measured_added': recipe['fit']['measured_gap_splats'] if cleanup or surface else stats['measured_added'],
                       'estimated_added': recipe['fit']['inferred_gap_splats'] if cleanup or surface else stats['inferred_added']}}
    if surface:
        meta['method'] = 'Photo-trained Gaussians anchored to scanned surfaces and repeated LiDAR returns'
        meta['inputs']['textured_mesh_samples'] = stats['atlas_samples']
        meta['inputs']['repeated_lidar_samples'] = stats['depth_samples']
        meta['inputs']['surface_fit_views'] = recipe['surface_fit_views']
    if cleanup:
        meta['inputs']['free_space_cleanup'] = {key: stats[key] for key in ('removed', 'shortened_gaussians', 'shortened_axes')}
        meta['inputs']['cleanup_views'] = recipe['cleanup_views']
    progress('Installing the verified Gaussian appearance', .95)
    package = install_registered(ctx, model, meta, work, cancel_file)
    progress('Done', 1.)
    return {'package_id': package, 'profile': PROFILE, 'splats': stats['gaussians'], 'bytes': model.stat().st_size,
            'keyframes': recipe['source_photos'], 'repair_photos': recipe['repair_photos'], 'fit': recipe['fit'],
            'poses': 'registered iPhone capture', 'train_seconds': round(time.monotonic()-start, 1)}
