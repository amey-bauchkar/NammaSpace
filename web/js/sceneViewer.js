// Namma Space walkthrough viewer for IF-13 scene packages (Phase 13).
// URL parameters:
//   ?package=<url>            scene package (default data/scene_package.json)
//   &project=<id>&run=<id>    Studio mode (local Studio server): POI editing, scale calibration, routes
//   &photoreal=1              open the installed Gaussian appearance and wait for it to be visible
//   &lod=<n>                  force one level of detail;   &bench=1[&seconds=20]  frame-time benchmark
//   &selftest=1               in-page functional checks (used by the browser test harness)
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { createMinimap } from './minimap.js';
import { canOccupyGrid, decodeRoamGrid, isAllowed } from './roam.js';
import { planRoute, pointAlong, polylineLength, remainingFrom } from './routePlan.js';
import { arUnavailableReason, startArWalk, startChoices } from './arNav.js';
import { formatLength, loadScenePackage } from './scenePackage.js';
import { search } from './search.js';
import { levelStartTarget, Walker } from './walker.js';
import { applySplatBudget } from './adaptiveSplatBudget.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const pkgUrl = new URL(params.get('package') || 'data/scene_package.json', location.href).href;
let studio = params.get('project') && params.get('run') ? { project: params.get('project'), run: params.get('run') } : null;
let apiBase = studio ? `/api/projects/${encodeURIComponent(studio.project)}/runs/${encodeURIComponent(studio.run)}` : null;
const forcedLod = params.has('lod') ? Number(params.get('lod')) : null;
const T0 = performance.now();
const AUTO_FULL_DETAIL_MAX_BYTES = 160 * 2 ** 20;
const state = { phase: 'loading', timing: {}, errors: [], lodShown: null, triangles: 0, notices: [] };
window.__nammaScene = state;

function toast(msg, ms = 2600) {
  const t = $('toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.h);
  toast.h = setTimeout(() => { t.hidden = true; }, ms);
}

function fatal(kind, message, detail = '') {
  $('loading').hidden = true;
  $('error').hidden = false;
  $('error-message').textContent = message;
  $('error-detail').textContent = `${kind}${detail ? ': ' + detail : ''}`;
  state.phase = 'error';
  state.errors.push({ kind, message });
}

function setLoading(step, frac = null, bytes = '') {
  $('loading-step').textContent = step;
  if (frac !== null) $('loading-bar').style.width = `${Math.round(frac * 100)}%`;
  $('loading-bytes').textContent = bytes;
}

const mb = (b) => `${(b / 2 ** 20).toFixed(1)} MB`;

const QUALITY = { default: { pixelRatio: 2, anisotropy: 4 }, high: { pixelRatio: Infinity, anisotropy: 16 },
  low: { pixelRatio: 1, anisotropy: 4 } };

// Spark renderer settings for our splats (trained in gsplat's antialiased mode, which Spark's default blur matches).
// accumExtSplats: the per-frame buffers Spark gathers every splat into for sorting and drawing keep the meshes'
// extended precision (without it, extSplats on the mesh is packed back to 16-bit centres for drawing).
// maxPixelRadius 1024 (default 512): splats just in front of the camera (a corridor wall half a metre away on a HiDPI
// screen) are drawn at full size instead of shrunk, with gaps. maxStdDev 3 (default sqrt 8): nearer gsplat's 3.33-sigma
// extent, so splat edges are not cut hard.
const SPARK_OPTIONS = { accumExtSplats: true, maxPixelRadius: 1024, maxStdDev: 3.0 };

class SceneApp {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    // Default: the screen's own pixel ratio up to 2 (a canvas below it is upscaled by the browser, which blurs the
    // splats on HiDPI screens; 1.75 before 2026-12-02). ?quality=high: the full device pixel ratio (3 on most phones)
    // and 16x anisotropic filtering (sharper mesh textures at glancing angles); ?quality=low: pixel ratio 1 for weak
    // integrated graphics.
    this.quality = QUALITY[params.get('quality')] || QUALITY.default;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, this.quality.pixelRatio));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x10151f);
    this.camera = new THREE.PerspectiveCamera(70, 1, 0.01, 1000);
    this.markers = new THREE.Group();
    this.routeGroup = new THREE.Group();
    this.measureGroup = new THREE.Group();
    this.scene.add(this.markers, this.routeGroup, this.measureGroup);
    this.appearance = null;
    this.frameTimes = [];
    this.raycaster = new THREE.Raycaster();
    this.resize();
  }

  resize() {
    const w = this.canvas.clientWidth || 800, h = this.canvas.clientHeight || 600;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  async setAppearance(buf, toModel) {
    const gltf = await new GLTFLoader().parseAsync(buf, '');
    let tris = 0;
    gltf.scene.traverse((o) => {
      if (!o.isMesh) return;
      const old = o.material;
      const map = old && old.map ? old.map : null;
      if (map) map.anisotropy = Math.min(this.quality.anisotropy, this.renderer.capabilities.getMaxAnisotropy());
      // photo textures already contain the room's lighting: show them unlit (no double shading)
      o.material = new THREE.MeshBasicMaterial({ map, side: THREE.DoubleSide, vertexColors: !map && !!o.geometry.attributes.color,
        color: map || o.geometry.attributes.color ? 0xffffff : 0xb8c2d0 });
      // with a photoreal splat shown, the mesh stays for walking and picking but is not drawn (raycasts still hit it)
      o.material.visible = !this.meshHidden;
      if (old) old.dispose();
      tris += o.geometry.index ? o.geometry.index.count / 3 : o.geometry.attributes.position.count / 3;
    });
    const root = new THREE.Group();
    root.name = 'appearance:to_model';
    root.matrixAutoUpdate = false;
    root.matrix.set(...toModel);          // row-major arguments; applied exactly once (ARCH-020 rule)
    root.add(gltf.scene);
    root.updateMatrixWorld(true);
    if (this.appearance) {
      this.scene.remove(this.appearance);
      this.appearance.traverse((o) => {
        if (o.isMesh) {
          o.geometry.dispose();
          if (o.material.map) o.material.map.dispose();
          o.material.dispose();
        }
      });
    }
    this.appearance = root;
    this.scene.add(root);
    this.onAppearanceChange?.();
    return tris;
  }

  pick(clientX, clientY, objects) {
    const r = this.canvas.getBoundingClientRect();
    const ndc = new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    return this.raycaster.intersectObjects(objects, true)[0] || null;
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }
}

function labelSprite(text, eye) {
  const c = document.createElement('canvas');
  const g = c.getContext('2d');
  g.font = 'bold 44px system-ui, sans-serif';
  const w = Math.ceil(g.measureText(text).width) + 36;
  c.width = w; c.height = 72;
  g.font = 'bold 44px system-ui, sans-serif';
  g.fillStyle = 'rgba(15,26,42,0.85)';
  g.beginPath(); g.roundRect(0, 0, w, 72, 18); g.fill();
  g.fillStyle = '#ffffff';
  g.fillText(text, 18, 51);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  const h = 0.1 * eye;
  s.scale.set((h * w) / 72, h, 1);
  s.renderOrder = 10;
  return s;
}

async function api(path, opts = {}) {
  const r = await fetch(apiBase + path, { headers: { 'Content-Type': 'application/json', 'X-Namma-Studio': '1' }, ...opts });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.message || `HTTP ${r.status}`);
  return body;
}

async function openStudioSplat(app, projectId) {
  if (!/^[a-z0-9-]+$/.test(projectId)) throw new Error('Invalid Studio project ID');
  const projectPath = encodeURIComponent(projectId);
  const response = await fetch(`/api/projects/${projectPath}`);
  if (!response.ok) throw new Error(`Could not open Studio project (HTTP ${response.status})`);
  const project = await response.json();
  const view = project.splat_preview;
  const worldUp = view?.world_up ?? view?.up;
  const validVector = (v) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
  if (!view || !/^run-\d{8}-\d{6}(?:-[a-z0-9]+)?$/.test(view.run_id)
      || ![view.center, view.forward, worldUp].every(validVector)
      || !Math.hypot(...worldUp) || !Math.hypot(...view.forward)) {
    throw new Error('This project has no usable splat viewpoint');
  }
  $('title').textContent = project.title;
  document.title = `${project.title} – 3D walkthrough`;
  $('studio-link').href = `studio.html#/project/${projectPath}`;
  $('studio-link').hidden = false;
  $('error-retry').onclick = () => location.reload();
  for (const id of ['search-form', 'cam-prev', 'measure-btn']) {
    const element = $(id);
    if (id === 'search-form') element.closest('section').hidden = true;
    else element.hidden = true;
  }
  for (const id of ['cam-next', 'cam-label', 'mode-toggle']) $(id).hidden = true;
  $('mode-toggle').closest('section').querySelector('h2').textContent = 'View controls';
  $('inspect-estimates').closest('section').hidden = true;
  $('hint').querySelectorAll('span').forEach((item) => {
    const key = item.querySelector('kbd')?.textContent;
    if (['F', 'M', 'N'].includes(key)) item.hidden = true;
    if (key === 'W') item.lastChild.textContent = ' move';
  });
  for (const term of $('help').querySelectorAll('dt')) {
    if (['Fly / walk', 'Measure', 'Photo viewpoints'].includes(term.textContent)) {
      term.hidden = true;
      term.nextElementSibling.hidden = true;
    } else if (term.textContent === 'Walk') term.textContent = 'Move';
  }
  $('help').querySelector('p').textContent = 'Move freely through the scene. Use E or Space to rise, and Q or C to descend.';
  const rotation = new THREE.Quaternion().setFromUnitVectors(
    new THREE.Vector3(...worldUp).normalize(), new THREE.Vector3(0, 1, 0));
  const transform = new THREE.Matrix4().makeRotationFromQuaternion(rotation);
  const position = new THREE.Vector3(...view.center).applyQuaternion(rotation);
  const heading = new THREE.Vector3(...view.forward).applyQuaternion(rotation);
  if (view.world_up && Math.hypot(heading.x, heading.z) > 1e-6) heading.y = 0;
  const target = heading.add(position);
  const modelUrl = `/files/${projectPath}/runs/${view.run_id}/90_package/model.spz`;
  setLoading('Loading the Gaussian splat…', 0.2);
  const { SparkRenderer, SplatMesh } = await import('../vendor/spark/spark.module.js');
  app.spark = new SparkRenderer({ renderer: app.renderer, ...SPARK_OPTIONS });
  app.scene.add(app.spark);
  // extSplats: Spark's default packing stores centres as 16-bit floats (4-8 mm steps a few metres from the origin),
  // which jitters fine detail and thin objects; the extended packing keeps 32-bit centres and finer SH / rotations
  const splat = new SplatMesh({ url: modelUrl, extSplats: true });
  await splat.initialized;
  splat.matrixAutoUpdate = false;
  splat.matrix.copy(transform);
  app.scene.add(splat);
  app.splat = splat;
  const count = splat.packedSplats.numSplats;
  if (!count) throw new Error('The model has no Gaussian splats');
  for (const [label, value] of [
    ['Representation', 'Gaussian splat'], ['Splats', count.toLocaleString()],
    ['Scale', 'Unknown'], ['Navigation', 'Free movement'],
  ]) {
    const dt = document.createElement('dt'), dd = document.createElement('dd');
    dt.textContent = label;
    dd.textContent = value;
    $('about').append(dt, dd);
  }
  const walker = new Walker(app.camera, { eyeHeight: 0.65 });
  state.walker = walker;
  const startPose = () => {
    walker.setMode('fly');
    walker.setPose(position.toArray(), target.toArray());
    $('hud-mode').textContent = 'fly';
  };
  startPose();
  wireControls(app, walker, startPose, { freeFlight: true });
  wireSceneCeiling(app, () => splat, position.y);
  const estimate = view.estimated_ceiling;
  if (estimate?.run_id === view.run_id && /^[a-f0-9]{64}$/.test(estimate.sha256) && validVector(estimate.target)) {
    const row = $('reset-view').parentElement;
    const button = document.createElement('button');
    button.className = 'secondary';
    button.type = 'button';
    button.textContent = 'Show estimated ceiling';
    button.setAttribute('aria-pressed', 'false');
    row.append(button);
    let layer;
    let framed = false;
    let station = 0;
    const next = document.createElement('button');
    next.className = 'secondary';
    next.type = 'button';
    next.textContent = 'Next ceiling angle';
    next.hidden = true;
    row.append(next);
    const visit = () => {
      const stations = layer.userData.ceilingStations;
      const { center, target } = stations[station];
      const point = v => new THREE.Vector3(...v).applyMatrix4(transform).toArray();
      walker.setPose(point(center), point(target));
      toast(`Ceiling region ${Math.floor(station / 2) + 1} of ${stations.length / 2} · angle ${station % 2 + 1} of 2`);
    };
    next.onclick = () => {
      station = (station + 1) % layer.userData.ceilingStations.length;
      visit();
    };
    button.onclick = async () => {
      button.disabled = true;
      try {
        if (!layer) {
          const url = `/files/${projectPath}/published/${view.run_id}/ceiling-${estimate.sha256}.json`;
          const response = await fetch(url);
          if (!response.ok) throw new Error('Ceiling asset unavailable');
          const bytes = await response.arrayBuffer();
          const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
          const hex = Array.from(digest, n => n.toString(16).padStart(2, '0')).join('');
          if (hex !== estimate.sha256) throw new Error('Ceiling version mismatch');
          const { ceilingPatch } = await import('./ceilingPatch.js');
          layer = ceilingPatch(JSON.parse(new TextDecoder().decode(bytes)), transform);
          layer.visible = false;
          app.scene.add(layer);
        }
        layer.visible = !layer.visible;
        next.hidden = !(layer.visible && layer.userData.ceilingStations);
        button.textContent = layer.visible ? 'Hide estimated ceiling' : 'Show estimated ceiling';
        button.setAttribute('aria-pressed', String(layer.visible));
        if (layer.visible && !framed) {
          if (layer.userData.ceilingStations) {
            const angle = Number(params.get('ceilingAngle'));
            if (Number.isInteger(angle) && angle >= 1 && angle <= layer.userData.ceilingStations.length) station = angle - 1;
            visit();
          }
          else {
            walker.setPose(position.toArray(), new THREE.Vector3(...estimate.target).applyMatrix4(transform).toArray());
            toast('Estimated ceiling preview near the entrance');
          }
          framed = true;
        }
      } catch (error) {
        toast(error.message);
      } finally {
        button.disabled = false;
      }
    };
    if (params.get('estimatedCeiling') === '1') button.click();
  }
  state.splat = { splats: count, shown: true };
  state.phase = 'ready';
  $('loading').hidden = true;
  $('hud-lod').hidden = false;
  $('hud-lod').textContent = `${(count / 1e6).toFixed(2)} M splats`;
  let last = performance.now();
  app.renderer.setAnimationLoop((now) => {
    walker.update(Math.min(0.1, (now - last) / 1000));
    last = now;
    app.render();
  });
}

async function main() {
  const app = new SceneApp($('view'));
  state.app = app;
  if (params.has('splatProject')) return openStudioSplat(app, params.get('splatProject'));
  if (studio) {
    $('studio-link').hidden = false;
    $('studio-link').href = `studio.html#/project/${encodeURIComponent(studio.project)}`;
    $('studio-tools').hidden = false;
    if ($('brand')) $('brand').href = 'studio.html#/';
    if ($('rename-model-btn')) {
      $('rename-model-btn').hidden = false;
      $('rename-model-btn').onclick = async () => {
        if (document.pointerLockElement) document.exitPointerLock();
        const cur = $('title').textContent;
        const next = window.prompt('Rename this 3D model:', cur);
        if (!next) return;
        const trimmed = next.trim();
        if (!trimmed || trimmed === cur) return;
        try {
          let res = await fetch(`/api/projects/${encodeURIComponent(studio.project)}/rename`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-Namma-Studio': '1' },
            body: JSON.stringify({ title: trimmed })
          });
          if (!res.ok) {
            res = await fetch(`/api/projects/${encodeURIComponent(studio.project)}`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json', 'X-Namma-Studio': '1' },
              body: JSON.stringify({ title: trimmed })
            });
          }
          if (!res.ok) {
            const body = await res.json().catch(() => ({}));
            throw new Error(body.message || `HTTP ${res.status}`);
          }
          $('title').textContent = trimmed;
          document.title = `${trimmed} – 3D walkthrough`;
          toast(`Model renamed to "${trimmed}"`);
        } catch (e) {
          alert('Could not rename: ' + e.message);
        }
      };
    }
  } else if ($('brand')) {
    $('brand').href = 'index.html';
  }
  let data;
  try {
    setLoading('Checking the scene package…', 0.02);
    let activePkgUrl = pkgUrl;
    if (params.get('project') && !params.get('package')) {
      try {
        const projId = params.get('project');
        const projRes = await fetch(`/api/projects/${encodeURIComponent(projId)}`, {
          headers: { 'X-Namma-Studio': '1' }
        });
        if (projRes.ok) {
          const projData = await projRes.json();
          const runs = (projData.runs || []).filter((r) => r.status === 'succeeded' || r.status === 'done');
          const lastRun = runs.length ? runs[runs.length - 1].run_id : (projData.runs && projData.runs[0] ? projData.runs[0].run_id : null);
          if (lastRun) {
            activePkgUrl = new URL(`/files/${encodeURIComponent(projId)}/runs/${encodeURIComponent(lastRun)}/90_package/scene_package.json`, location.href).href;
            if (!studio) {
              studio = { project: projId, run: lastRun };
              apiBase = `/api/projects/${encodeURIComponent(studio.project)}/runs/${encodeURIComponent(studio.run)}`;
              $('studio-link').hidden = false;
              $('studio-link').href = `studio.html#/project/${encodeURIComponent(studio.project)}`;
              $('studio-tools').hidden = false;
              if ($('brand')) $('brand').href = 'studio.html#/';
            }
          }
        }
      } catch (err) {
        console.warn('Could not auto-resolve project package URL:', err);
      }
    }
    data = await loadScenePackage(activePkgUrl, {});
    state.timing.package_ms = Math.round(performance.now() - T0);
  } catch (e) {
    fatal(e.kind || 'error', 'The scene package could not be loaded or failed its integrity check.', e.message);
    return;
  }
  const { pkg } = data;
  const openPhotoreal = !params.has('mesh') && (params.get('photoreal') === '1' || data.splat?.shown_by_default === true);
  if (openPhotoreal && !data.splat) {
    fatal('splat_missing', 'This scan has no installed photoreal view.', 'Open the scan in Studio to build its Gaussian splat.');
    return;
  }
  const eye = pkg.eye_height_units;
  state.pkg = pkg;
  document.title = `${pkg.project ? pkg.project.title : 'Namma Space'} – 3D walkthrough`;
  $('title').textContent = pkg.project ? pkg.project.title : pkg.package_id;
  renderAbout(pkg, data.quality);

  // ---- appearance: lightest level first
  const lods = forcedLod !== null ? data.lods.filter((l) => l.lod === forcedLod) : data.lods;
  if (!lods.length) { fatal('lod_missing', `Level of detail ${forcedLod} is not in this package.`); return; }
  const first = lods[0];
  try {
    setLoading(`Downloading the 3D model (${mb(first.bytes)})…`, 0.05);
    const buf = await data.fetchLod(first, (got, total) => setLoading(`Downloading the 3D model…`, 0.05 + 0.8 * (got / (total || first.bytes)),
      `${mb(got)} of ${mb(total || first.bytes)}`));
    state.timing.first_lod_downloaded_ms = Math.round(performance.now() - T0);
    setLoading('Preparing the 3D model…', 0.9);
    state.triangles = await app.setAppearance(buf, pkg.appearance.to_model.matrix_row_major);
    state.lodShown = first.lod;
  } catch (e) {
    const integrity = ['hash_mismatch', 'size_mismatch'].includes(e.kind);
    fatal(e.kind || 'model_error', integrity
      ? 'The 3D model file is damaged or was changed after publishing (integrity check failed). Re-publish or re-download it.'
      : 'The 3D model file could not be read.', e.message);
    return;
  }

  // ---- navigation helpers
  let grid = null;
  try { grid = decodeRoamGrid(data.roam); } catch (e) { state.errors.push({ kind: 'roam_grid', message: e.message }); }
  app.pkgWarnings = (pkg.quality && pkg.quality.warnings) || [];
  if (grid) addFloorGuide(app, grid, eye);
  const walker = new Walker(app.camera, { eyeHeight: eye, grid, bounds: [pkg.bounds.min, pkg.bounds.max] });
  state.walker = walker;
  app.camera.near = 0.02 * eye;
  app.camera.far = 400 * eye;
  app.camera.updateProjectionMatrix();
  const start = pkg.start_view;
  const startTarget = levelStartTarget(start.position, start.target, eye);
  const startPose = () => {
    walker.setMode('walk');
    walker.setPose([start.position[0], eye, start.position[2]], startTarget);
    if (grid && !isAllowed(grid, start.position[0], start.position[2])) walker.recover();
    $('mode-toggle').textContent = 'Fly mode';
    $('hud-mode').textContent = 'walk';
  };
  startPose();
  app.render();
  state.timing.first_view_ms = Math.round(performance.now() - T0);
  if (openPhotoreal) {
    setLoading('Opening the photoreal view…', 0.9);
  } else {
    $('loading').hidden = true;
    state.phase = 'ready';
  }
  $('hud-lod').hidden = false;
  showLayer();

  // ---- render loop
  let last = performance.now(), fpsAcc = 0, fpsN = 0;
  const tick = (now) => {
    if (app.paused) { last = now; app.raf = requestAnimationFrame(tick); return; }      // AR Walk is showing
    const dt = Math.min(0.1, (now - last) / 1000);
    applySplatBudget(app, now-last);
    app.frameTimes.push(now - last);
    if (app.frameTimes.length > 600) app.frameTimes.shift();
    last = now;
    fpsAcc += dt; fpsN += 1;
    if (fpsAcc > 0.5) { $('hud-fps').textContent = `${Math.round(fpsN / fpsAcc)} fps`; fpsAcc = 0; fpsN = 0; }
    if (app.tween) app.tween(now); else walker.update(dt);
    if (app.minimap && ++app.frameNo % 4 === 0) {
      if (state.measure) app.minimap.setMeasures(state.measure.chains.map((c) => (c.closed ? [...c.points, c.points[0]] : c.points)));
      app.minimap.update();
    }
    app.render();
    app.raf = requestAnimationFrame(tick);
  };
  app.frameNo = 0;
  app.raf = requestAnimationFrame(tick);
  wireControls(app, walker, startPose);
  wireMeasure({ app, pkg, eye });

  // ---- POIs
  const ctx = { app, walker, data, pkg, eye, pois: data.pois, selected: null };
  state.ctx = ctx;
  if (studio) {
    try { ctx.pois = (await api('/pois')).pois; } catch (e) { toast(`Could not load live labels: ${e.message}`); }
  }
  renderPois(ctx);
  wirePlaces(ctx);
  wireViewpoints(ctx, startPose);
  wireMinimap(ctx);
  if (studio) wireStudioTools(ctx);
  wireMeshCeilings(ctx);
  wireSceneCeiling(app, () => app.appearance, eye);

  // ---- estimated surfaces (holes in walls / floor / ceiling closed with flat planes; never scanned geometry)
  if (data.estimated) {
    loadEstimated(ctx).catch((e) => { state.errors.push({ kind: 'estimated_surfaces', message: e.message }); toast(`Estimated surfaces not shown: ${e.message}`); });
  }

  // ---- photoreal splat (IF-13 1.3.0): drawn instead of the mesh, which stays for walking, picking and routes
  let defaultSplatLoad = null;
  if (data.splat) {
    // shown by default (held-out photos: 26.3 dB, SSIM 0.86 on "New room"); ?mesh starts on the mesh and downloads
    // the splat (~150 MB) only when asked for
    const go = (requested = false) => loadSplat(ctx, requested).catch((e) => {
      state.errors.push({ kind: 'splat', message: e.message });
      const button = $('splat-toggle');
      button.disabled = false;
      button.textContent = 'Retry photoreal view';
      button.onclick = go;
      toast(`Photoreal view not available; mesh remains visible: ${e.message}`);
    });
    const limit = splatLimit(app);
    if (openPhotoreal) {
      try {
        defaultSplatLoad = loadSplat(ctx, true);
        await defaultSplatLoad;
        app.render();
        $('loading').hidden = true;
        state.phase = 'ready';
      } catch (error) {
        fatal('splat', 'The photoreal view could not be loaded.', error.message);
        return;
      }
    } else if (!params.has('mesh') && data.splat.splats > limit) {
      // integrated graphics: a very large splat (block-wise training) is not loaded by default; the mesh is shown
      $('splat-toggle').hidden = false;
      $('splat-toggle').textContent = `Show photoreal (${(data.splat.splats / 1e6).toFixed(1)} M splats – may be slow here)`;
      $('splat-toggle').onclick = () => go(true);
      state.splatDeferred = { splats: data.splat.splats, limit };
    } else if (!params.has('mesh') && data.splat.shown_by_default !== false) defaultSplatLoad = go();
    else {
      $('splat-toggle').hidden = false;
      $('splat-toggle').textContent = `Show photoreal (${mb(data.splat.bytes)})`;
      $('splat-toggle').onclick = () => { params.delete('mesh'); go(true); };
    }
  }

  // ---- full detail in the background
  const full = data.lods.find((l) => l.lod === 0);
  const canUpgrade = forcedLod === null && full && full !== first;
  if (canUpgrade) {
    $('detail-toggle').hidden = false;
    $('detail-toggle').onclick = () => upgrade(ctx, full);
    if (full.bytes <= AUTO_FULL_DETAIL_MAX_BYTES && !params.has('light')) upgrade(ctx, full);
  }
  if (params.has('bench')) {
    // Measure a fully initialised renderer, including optional in-memory LOD generation.
    await defaultSplatLoad;
    if (state.errors.some((error) => error.kind === 'splat')) throw new Error('Splat failed to initialise before benchmark');
    if (canUpgrade && full.bytes <= AUTO_FULL_DETAIL_MAX_BYTES && !params.has('light')) await ctx.upgrading;
    await runBenchmark(ctx, Number(params.get('seconds') || 20), Boolean(defaultSplatLoad));
  }
  if (params.has('selftest')) await runSelftest(ctx, startPose);
}

/** The HUD badge names what is on screen: the mesh is hidden while the photoreal splat is drawn. */
function showLayer() {
  $('hud-lod').textContent = state.splat?.shown ? `photoreal · ${(state.splat.splats / 1e6).toFixed(2)} M splats`
    : `LOD ${state.lodShown} · ${(state.triangles / 1e6).toFixed(2)} M tris`;
}

function wireSceneCeiling(app, source, eyeY) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'secondary';
  button.textContent = 'Estimate all ceilings';
  button.setAttribute('aria-pressed', 'false');
  $('reset-view').parentElement.append(button);
  let layer;
  button.onclick = async () => {
    button.disabled = true;
    try {
      if (!layer) {
        button.textContent = 'Estimating ceilings…';
        const { buildSceneCeiling } = await import('./sceneCeiling.js');
        let root;
        do {
          root = source();
          layer = await buildSceneCeiling(root, eyeY);
          if (root !== source() && layer) {
            layer.geometry.dispose(); layer.material.dispose(); layer = null;
          }
        } while (root !== source());
        if (!layer) {
          button.textContent = 'Estimate all ceilings';
          toast('Insufficient overhead geometry for a ceiling estimate');
          return;
        }
        layer.visible = false;
        app.scene.add(layer);
      }
      layer.visible = !layer.visible;
      button.textContent = layer.visible ? 'Hide all estimated ceilings' : 'Show all estimated ceilings';
      button.setAttribute('aria-pressed', String(layer.visible));
    } catch (error) {
      button.textContent = 'Retry ceiling estimate';
      toast(error.message);
    } finally {
      button.disabled = false;
    }
  };
  if (params.get('allCeilings') === '1') button.click();
}

function wireMeshCeilings({ app, eye }) {
  const btn = document.createElement('button');
  btn.className = 'secondary';
  btn.type = 'button';
  btn.textContent = 'Estimate enclosed mesh holes';
  btn.setAttribute('aria-pressed', 'false');
  $('reset-view').parentElement.append(btn);
  let layer, requested = false, generation = 0;
  const discard = obj => {
    app.scene.remove(obj);
    obj.traverse(m => { m.geometry?.dispose(); m.material?.dispose(); });
  };
  const build = async () => {
    const version = ++generation;
    btn.disabled = true;
    btn.textContent = 'Checking ceiling openings…';
    try {
      const { estimateMeshCeilings } = await import('./meshCeilings.js');
      const result = await estimateMeshCeilings(app.appearance, eye);
      if (version !== generation) { discard(result); return; }
      layer = result;
      layer.visible = !app.meshHidden;
      app.scene.add(layer);
      btn.textContent = layer.children.length ? 'Hide estimated ceilings' : 'No supported ceiling openings';
      btn.disabled = !layer.children.length;
      btn.setAttribute('aria-pressed', String(!!layer.children.length));
      toast(`${layer.children.length} enclosed ceiling openings estimated`);
    } catch (err) {
      if (version !== generation) return;
      requested = false;
      btn.disabled = false;
      btn.textContent = 'Retry ceiling estimate';
      toast(err.message);
    }
  };
  app.onAppearanceChange = () => {
    if (layer) { discard(layer); layer = null; }
    if (requested) build();
  };
  app.onMeshVisibility = hidden => {
    btn.hidden = hidden;
    if (layer) layer.visible = requested && !hidden;
  };
  btn.onclick = () => {
    if (!layer) { requested = true; build(); return; }
    requested = layer.visible = !layer.visible;
    btn.setAttribute('aria-pressed', String(requested));
    btn.textContent = requested ? 'Hide estimated ceilings' : 'Show estimated ceilings';
  };
}

/** Estimated surfaces: a separate, clearly labelled layer, already in the model frame (no to_model). */
function setMeshHidden(app, hidden) {
  app.meshHidden = hidden;
  app.onMeshVisibility?.(hidden);
  if (app.appearance) app.appearance.traverse((o) => { if (o.isMesh) o.material.visible = !hidden; });
}

/** Splats loaded automatically: ?maxsplats=N, else 1.5 M on integrated / mobile graphics (or ?quality=low), else
 * no limit. Today's single splats (<= 600 k) always load; only merged block-wise splats can exceed it. */
function splatLimit(app) {
  const forced = Number(params.get('maxsplats'));
  if (forced > 0) return forced;
  let weak = params.get('quality') === 'low';
  try {
    const gl = app.renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const name = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : '';
    if (/intel|uhd|iris|mali|adreno|powervr|apple gpu|swiftshader|llvmpipe/i.test(name)) weak = true;
  } catch { /* unknown GPU: no limit */ }
  return weak ? 1_500_000 : Infinity;
}

async function loadSplat(ctx, requested = false) {
  const loadStarted = performance.now();
  const { app, data } = ctx;
  const s = data.splat;
  const btn = $('splat-toggle');
  btn.hidden = false;
  btn.disabled = true;
  btn.textContent = `Loading photoreal view (${mb(s.bytes)})…`;
  const [bytes, spark] = await Promise.all([
    data.fetchSplat((got, total) => {
      const progress = got / (total || s.bytes);
      btn.textContent = `Loading photoreal view… ${Math.round(100 * progress)}%`;
      if (!$('loading').hidden) setLoading('Opening the photoreal view…', progress, `${mb(got)} of ${mb(total || s.bytes)}`);
    }),
    import('../vendor/spark/spark.module.js')]);
  if (!app.spark) {
    app.spark = new spark.SparkRenderer({ renderer: app.renderer, ...SPARK_OPTIONS });
    app.scene.add(app.spark);
  }
  const type = s.format === 'spz' ? 'spz' : 'ply';
  // extSplats: full-precision centres, SH and rotations on the GPU (default packing: 16-bit centres, 6-bit SH 3)
  const mesh = new spark.SplatMesh({ fileBytes: bytes, fileType: spark.SplatFileType ? spark.SplatFileType[type.toUpperCase()] : type,
    extSplats: true });
  await mesh.initialized;
  if (params.get('adaptiveSplats') === '1') {
    await mesh.createLodSplats({ quality: true });
    mesh.enableLod = true;
    const maximum = Math.min(s.splats, Number.isFinite(splatLimit(app)) ? splatLimit(app) : 2_500_000);
    app.splatBudget = { min: Math.min(250_000, maximum), max: maximum, budget: maximum };
    app.spark.lodSplatCount = maximum;
  }
  mesh.matrixAutoUpdate = false;
  mesh.matrix.set(...s.to_model.matrix_row_major);             // splat frame -> model frame, applied once
  mesh.matrixWorldNeedsUpdate = true;
  app.scene.add(mesh);
  app.splat = mesh;
  // ?mesh, or a package that marks its splat as not shown by default (project.json "photoreal_default": false):
  // start on the mesh; the photoreal view is one click away
  const startSplat = requested || (!params.has('mesh') && s.shown_by_default !== false);
  mesh.visible = startSplat;
  setMeshHidden(app, startSplat);
  state.splat = { splats: s.splats, bytes: s.bytes, shown: startSplat };
  // photoreal views fall apart far from where the photos were taken: walk mode stays near those spots
  const limitWalk = (on) => ctx.walker.setPhotoArea(on ? s.capture_xz : null);
  limitWalk(startSplat);
  state.timing.splat_load_ms = Math.round(performance.now() - loadStarted);
  btn.disabled = false;
  btn.textContent = startSplat ? 'Show mesh' : 'Show photoreal';
  showLayer();
  btn.onclick = () => {
    const show = !state.splat.shown;
    mesh.visible = show;
    setMeshHidden(app, show);
    state.splat.shown = show;
    limitWalk(show);
    btn.textContent = show ? 'Show mesh' : 'Show photoreal';
    showLayer();
  };
}

async function loadEstimated(ctx) {
  const buf = await ctx.data.fetchEstimated();
  const gltf = await new GLTFLoader().parseAsync(buf, '');
  const group = new THREE.Group();
  group.name = 'estimated_surfaces';
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    const old = o.material;
    // front faces point into the room: seen from outside (overview) the estimate is see-through
    o.material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.FrontSide });
    if (old) old.dispose();
  });
  group.add(gltf.scene);
  group.visible = false;
  ctx.app.scene.add(group);
  ctx.estimated = group;
  window.__nammaScene.estimatedShown = false;
  const btn = $('estimated-toggle');
  btn.hidden = false;
  btn.textContent = 'Show estimated surfaces';
  btn.onclick = () => {
    group.visible = !group.visible;
    window.__nammaScene.estimatedShown = group.visible;
    btn.textContent = group.visible ? 'Hide estimated surfaces' : 'Show estimated surfaces';
  };
  const inspect = $('inspect-estimates');
  inspect.hidden = false;
  let highlighted = false;
  inspect.onclick = () => {
    highlighted = !highlighted;
    group.traverse((o) => {
      if (!o.isMesh) return;
      o.material.vertexColors = !highlighted;
      o.material.color.set(highlighted ? 0xff8c00 : 0xffffff);
      o.material.needsUpdate = true;
    });
    if (highlighted) {
      group.visible = true;
      window.__nammaScene.estimatedShown = true;
      btn.textContent = 'Hide estimated surfaces';
    }
    inspect.setAttribute('aria-pressed', String(highlighted));
    inspect.textContent = highlighted ? 'Restore estimated surface colours' : 'Highlight estimated surfaces';
    $('estimate-legend').hidden = !highlighted;
  };
  const est = ctx.data.estimated;
  const filled = (est.planes || []).filter((p) => p.filled_cells > 0).map((p) => p.plane.replace('_', ' '));
  const about = $('about');
  const dt = document.createElement('dt'); dt.textContent = 'Estimated surfaces';
  const dd = document.createElement('dd');
  dd.textContent = `holes in ${filled.join(', ') || 'none'} closed with flat surfaces coloured from your photos – an estimate, not a scan`;
  about.append(dt, dd);
}

/** Floor guide: a faint grid at the detected floor height inside the walkable footprint. It sits BELOW y = 0
 * (2.5 % of the eye height, 4 cm for a standing eye), so reconstructed floor always covers it - scanned floors dip a
 * centimetre or two, and at 1 cm the guide showed through real floor - and it is visible only where the photos did
 * not reconstruct the floor. It is labelled as a guide (not geometry) in the panel and can be switched off. */
function addFloorGuide(app, g, eye) {
  const ppc = Math.max(1, Math.min(6, Math.floor(4096 / Math.max(g.width, g.height))));
  const c = document.createElement('canvas');
  c.width = g.width * ppc; c.height = g.height * ppc;
  const x = c.getContext('2d');
  const img = x.createImageData(c.width, c.height);
  const major = Math.max(2, Math.round(eye / 2 / g.cell));          // grid line about every half eye height
  for (let r = 0; r < g.height; r++) {
    for (let col = 0; col < g.width; col++) {
      if (!g.allowed[r * g.width + col]) continue;
      for (let dy = 0; dy < ppc; dy++) {
        for (let dx = 0; dx < ppc; dx++) {
          const line = (r % major === 0 && dy === 0) || (col % major === 0 && dx === 0);
          const i = ((r * ppc + dy) * c.width + (col * ppc + dx)) * 4;
          img.data[i] = line ? 185 : 128; img.data[i + 1] = line ? 200 : 140; img.data[i + 2] = line ? 228 : 160;
          img.data[i + 3] = line ? 200 : 105;
        }
      }
    }
  }
  x.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = Math.min(app.quality.anisotropy, app.renderer.capabilities.getMaxAnisotropy());
  const w = g.width * g.cell, h = g.height * g.cell;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, side: THREE.DoubleSide }));
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.set(g.ox + w / 2, -0.025 * eye, g.oz + h / 2);
  mesh.name = 'floor-guide';
  mesh.renderOrder = -1;
  app.scene.add(mesh);
  app.floorGuide = mesh;
  // a suspect floor (probably a table top) would make the guide float in the air: start hidden, say why
  const suspect = (app.pkgWarnings || []).includes('FLOOR-SUSPECT');
  mesh.visible = !suspect;
  const btn = document.getElementById('guide-toggle');
  if (btn) {
    btn.hidden = false;
    btn.textContent = mesh.visible ? 'Hide floor guide' : 'Show floor guide (floor uncertain)';
    btn.onclick = () => { mesh.visible = !mesh.visible; btn.textContent = mesh.visible ? 'Hide floor guide' : 'Show floor guide'; };
  }
}

async function upgrade(ctx, lod) {
  if (ctx.upgrading) return ctx.upgrading;
  $('detail-toggle').disabled = true;
  $('hud-lod').textContent = `loading full detail…`;
  ctx.upgrading = (async () => {
    try {
      const t = performance.now();
      const buf = await ctx.data.fetchLod(lod, (got, total) => { $('hud-lod').textContent = `full detail ${Math.round(100 * got / (total || lod.bytes))}%`; });
      state.triangles = await ctx.app.setAppearance(buf, ctx.pkg.appearance.to_model.matrix_row_major);
      state.lodShown = lod.lod;
      state.timing.full_detail_ms = Math.round(performance.now() - T0);
      state.timing.full_detail_load_ms = Math.round(performance.now() - t);
      showLayer();
      $('detail-toggle').textContent = 'Full detail ✓';
    } catch (e) {
      state.errors.push({ kind: 'full_detail', message: e.message });
      toast(`Full detail unavailable: ${e.message}`);
      $('detail-toggle').disabled = false;
    }
  })();
  return ctx.upgrading;
}

function renderAbout(pkg, quality) {
  const about = $('about');
  const add = (k, v) => { const dt = document.createElement('dt'); dt.textContent = k; const dd = document.createElement('dd'); dd.textContent = v; about.append(dt, dd); };
  const s = pkg.scale;
  add('Scale', s.status === 'unknown' ? 'unknown (photos only)' : `${s.metres_per_unit.toPrecision(4)} m per unit (${s.status.replace('_', ' ')}${s.evaluation_only ? ', evaluation only' : ''})`);
  const suspect = Boolean(quality && quality.facts && quality.facts.floor_suspect);
  add('Floor', !pkg.model_frame.floor_detected ? 'not detected (orientation from photos)'
    : suspect ? 'uncertain (may be a table or desk top)' : 'detected');
  if (quality) {
    const f = quality.facts;
    if (f.source === 'imported_mesh') add('Source', 'Imported 3D model');
    else add('Photos placed', `${f.images_registered} of ${f.images_input}`);
    add('Surface', `${(f.mesh_faces / 1e6).toFixed(2)} M triangles`);
    const filteredWarnings = (quality.warnings || []).filter((w) =>
      !['IMPORTED-MESH', 'EYE-HEIGHT-ASSUMED', 'NO-PHOTO-VIEWPOINTS'].includes(w.code)
      && !w.message.includes('Geometry and textures')
      && !w.message.includes('Walking eye height is an assumed')
      && !w.message.includes('photo positions')
    );
    const b = $('quality-badge');
    b.hidden = false;
    const verdictKey = quality.verdict;
    b.textContent = { good: 'Checks: good', usable_with_warnings: 'Checks: warnings', poor: 'Checks: poor', failed: 'Checks: failed' }[verdictKey] || 'Checks: unavailable';
    b.className = `badge ${{ good: 'ok', usable_with_warnings: 'warn', poor: 'bad', failed: 'bad' }[verdictKey] || 'warn'}`;
    const ul = $('warnings');
    ul.innerHTML = '';
    for (const w of filteredWarnings) {
      const li = document.createElement('li'); li.className = w.severity; li.textContent = w.message; ul.appendChild(li);
    }
    const warnCount = filteredWarnings.filter((w) => w.severity !== 'info').length;
    $('warn-count').textContent = warnCount;
    $('quality-details').hidden = filteredWarnings.length === 0;
  }
  add('Navigation', { unavailable: 'not available', unverified: 'unverified (automatic)', accepted: 'verified' }[pkg.navigation.status]);
  add('Coverage', 'Completeness and per-surface confidence have not been measured; missing areas may not be visible.');
  if (pkg.appearance.splat?.to_model?.fit?.inferred_gap_splats > 0) {
    add('Photoreal repairs', 'Capture photos and LiDAR support the surface colors. Where coverage was missing, the view estimates a continuation of the surrounding surface.');
  }
  add('Floor guide', 'faint grid = floor area the photos did not reconstruct (a guide, not a scan)');
  const nl = $('notices');
  nl.innerHTML = '';
  for (const n of (pkg.notices || [])) {
    if (n.includes('Polycam') || n.includes('geometry and textures') || n.includes('tracking') || n.includes('Reconstruction quality') || n.includes('usable with warnings')) continue;
    const li = document.createElement('li'); li.className = 'info'; li.textContent = n; nl.appendChild(li);
  }
}

function wireControls(app, walker, startPose, { freeFlight = false } = {}) {
  const canvas = app.canvas;
  const stage = $('stage');
  const typing = (e) => ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target && e.target.tagName);
  window.addEventListener('keydown', (e) => {
    if (typing(e) || !$('help').hidden || !$('poi-form').hidden) return;
    if (['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) e.preventDefault();
    if (e.code === 'KeyF') { if (!freeFlight) toggleMode(walker); }
    else if (e.code === 'KeyR') { startPose(); toast('Back at the starting view'); }
    else if (e.code === 'BracketRight') $('cam-next').click();
    else if (e.code === 'BracketLeft') $('cam-prev').click();
    else walker.keys.add(e.code);
  });
  window.addEventListener('keyup', (e) => walker.keys.delete(e.code));
  window.addEventListener('blur', () => walker.keys.clear());
  // mouse look: pointer lock when available, drag-to-look otherwise
  let drag = null, downAt = null;
  canvas.addEventListener('pointerdown', (e) => {
    downAt = [e.clientX, e.clientY, performance.now()];
    if (document.pointerLockElement !== canvas) { drag = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); }
  });
  canvas.addEventListener('pointermove', (e) => {
    if (document.pointerLockElement === canvas) { walker.look(e.movementX, e.movementY); return; }
    if (!drag) return;
    walker.look(e.clientX - drag[0], e.clientY - drag[1]);
    drag = [e.clientX, e.clientY];
  });
  canvas.addEventListener('pointerup', (e) => {
    drag = null;
    const click = downAt && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) < 5 && performance.now() - downAt[2] < 400;
    if (!click) return;
    if (app.onPick) { app.onPick(e); return; }
    if (state.ctx && pickMarker(state.ctx, e)) return;
    if (e.pointerType === 'mouse' && canvas.requestPointerLock && document.pointerLockElement !== canvas) {
      const r = canvas.requestPointerLock();
      if (r && r.catch) r.catch(() => {});
    }
  });
  document.addEventListener('pointerlockchange', () => {
    const locked = document.pointerLockElement === canvas;
    stage.classList.toggle('locked', locked);
    $('crosshair').hidden = !locked;
  });
  window.addEventListener('resize', () => app.resize());
  $('help-btn').onclick = () => { $('help').hidden = false; $('help-close').focus(); };
  $('help-close').onclick = () => { $('help').hidden = true; canvas.focus(); };
  $('reset-view').onclick = () => { startPose(); canvas.focus(); };
  $('mode-toggle').onclick = () => { toggleMode(walker); canvas.focus(); };
  $('error-retry').onclick = () => location.reload();
  for (const b of document.querySelectorAll('#touchpad button')) {
    b.addEventListener('pointerdown', (e) => { e.preventDefault(); walker.keys.add(b.dataset.key); });
    for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) b.addEventListener(ev, () => walker.keys.delete(b.dataset.key));
  }
  setTimeout(() => { $('hint').style.opacity = '0.75'; }, 8000);
}

function toggleMode(walker) {
  walker.setMode(walker.mode === 'walk' ? 'fly' : 'walk');
  $('hud-mode').textContent = walker.mode;
  $('mode-toggle').textContent = walker.mode === 'walk' ? 'Fly mode' : 'Walk mode';
  toast(walker.mode === 'fly' ? 'Fly mode: free movement (E / Q for up / down)' : 'Walk mode');
}

// ------------------------------------------------------------------ places (POIs)
const asSearchable = (p) => ({ poi_id: p.poi_id, display_name: p.name, aliases: p.aliases || [], verification: { status: 'verified' } });

function renderPois(ctx) {
  const { app, eye } = ctx;
  if (app.minimap) app.minimap.setPois(ctx.pois);
  app.markers.clear();
  for (const p of ctx.pois) {
    const g = new THREE.Group();
    g.name = `poi:${p.poi_id}`;
    g.userData = { poiId: p.poi_id };
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.05 * eye, 16, 10), new THREE.MeshBasicMaterial({ color: 0x2563eb, depthTest: false }));
    dot.renderOrder = 9;
    const lbl = labelSprite(p.name, eye);
    lbl.position.y = 0.12 * eye;
    g.add(dot, lbl);
    g.position.set(...p.position);
    g.traverse((o) => { o.userData.poiId = p.poi_id; });
    app.markers.add(g);
  }
}

function pickMarker(ctx, e) {
  if (!ctx.pois.length) return false;
  const hit = ctx.app.pick(e.clientX, e.clientY, [ctx.app.markers]);
  if (!hit) return false;
  selectPoi(ctx, hit.object.userData.poiId);
  toast(`This is: ${ctx.pois.find((p) => p.poi_id === hit.object.userData.poiId).name}`);
  return true;
}

function selectPoi(ctx, id) {
  const p = ctx.pois.find((x) => x.poi_id === id);
  if (!p) return;
  ctx.selected = p;
  $('poi-card').hidden = false;
  $('poi-title').textContent = p.name;
  $('poi-meta').textContent = [p.category, (p.aliases || []).join(', ')].filter(Boolean).join(' · ') || 'Place label';
  $('route-status').hidden = true;
  // Studio: routes from the server (planner + independent validator). Published site: planned in the browser on the
  // package's conservative route grid, when the package has one.
  $('poi-route').hidden = ctx.pkg.navigation.status === 'unavailable' || !(studio || routeGridOf(ctx));
  stopGuidance(ctx);
  $('poi-ar').hidden = true;                             // shown once a path is drawn
  ctx.app.routeGroup.clear();
  if (ctx.app.minimap) { ctx.app.minimap.setRoute(null); ctx.app.minimap.setSelected(p.poi_id); }
}

function flyTo(ctx, pos, target, ms = 900) {
  const { app, walker } = ctx;
  const p0 = app.camera.position.clone();
  const y0 = walker.yaw, x0 = walker.pitch;
  walker.setMode('fly');
  $('hud-mode').textContent = 'fly';
  $('mode-toggle').textContent = 'Walk mode';
  const tmp = { yaw: 0, pitch: 0 };
  const d = [target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]];
  const n = Math.hypot(...d) || 1;
  tmp.yaw = Math.atan2(-d[0], -d[2]);
  tmp.pitch = Math.asin(d[1] / n);
  let dy = tmp.yaw - y0;
  dy = Math.atan2(Math.sin(dy), Math.cos(dy));
  const t0 = performance.now();
  return new Promise((resolve) => {
    app.tween = (now) => {
      const t = Math.min(1, (now - t0) / ms);
      const s = t * t * (3 - 2 * t);
      app.camera.position.set(p0.x + (pos[0] - p0.x) * s, p0.y + (pos[1] - p0.y) * s, p0.z + (pos[2] - p0.z) * s);
      walker.yaw = y0 + dy * s;
      walker.pitch = x0 + (tmp.pitch - x0) * s;
      walker.apply();
      if (t >= 1) { app.tween = null; resolve(); }
    };
  });
}

/** Where to look at a label from: a walkable floor spot at eye height, 0.5-2 eye heights away, with a clear line of
 * sight to it (nearest to ~0.9 eye heights first). A fixed diagonal offset put the camera in the air or behind walls -
 * and a photoreal splat only looks right near where people stand (where the photos were taken).
 * -> [position, target, onFloor] */
function poiView(ctx, p) {
  if (p.view) return [p.view.position, p.view.target, false];
  const e = ctx.eye, g = ctx.walker.grid, P = p.position;
  const fallback = [[P[0] + 1.2 * e, e, P[2] + 1.2 * e], P, false];
  if (!g) return fallback;
  const cands = [];
  for (let r = 0; r < g.height; r++) {
    for (let c = 0; c < g.width; c++) {
      if (g.allowed[r * g.width + c] !== 1) continue;
      const x = g.ox + (c + 0.5) * g.cell, z = g.oz + (r + 0.5) * g.cell;
      const d = Math.hypot(x - P[0], z - P[2]);
      if (d >= 0.5 * e && d <= 2 * e) cands.push([Math.abs(d - 0.9 * e), x, z]);
    }
  }
  cands.sort((a, b) => a[0] - b[0]);
  const ray = new THREE.Raycaster();
  const target = new THREE.Vector3(...P);
  for (const [, x, z] of cands.slice(0, 300)) {
    const from = new THREE.Vector3(x, e, z);
    const dir = target.clone().sub(from);
    const len = dir.length();
    ray.set(from, dir.normalize());
    ray.far = Math.max(0, len - 0.08 * e);
    if (!ctx.app.appearance || !ray.intersectObject(ctx.app.appearance, true).length) return [[x, e, z], P, true];
  }
  return fallback;
}

/** Route start: the camera's floor spot, or the nearest walkable spot with room around it (the planner never moves a
 * blocked start, by design; after a jump or while flying the camera is often not on clear floor). */
function routeStart(ctx) {
  const p = ctx.app.camera.position, g = ctx.walker.grid, room = 0.16 * ctx.eye;
  if (!g || canOccupyGrid(g, p.x, p.z, room)) return [[p.x, p.z], false];
  let best = null, bestD = Infinity;
  for (let r = 0; r < g.height; r++) {
    for (let c = 0; c < g.width; c++) {
      if (g.allowed[r * g.width + c] !== 1) continue;
      const x = g.ox + (c + 0.5) * g.cell, z = g.oz + (r + 0.5) * g.cell;
      const d = Math.hypot(x - p.x, z - p.z);
      if (d < bestD && canOccupyGrid(g, x, z, room)) { best = [x, z]; bestD = d; }
    }
  }
  return best ? [best, true] : [[p.x, p.z], false];
}

/** Places panel: results update as the visitor types; category buttons (built from the categories the labels
 * actually use) narrow the list; with nothing typed every place in the chosen category is listed. Choosing a place
 * (a click, or Enter / Search with exactly one match) SELECTS it and turns the view towards it without moving, so
 * "Show walking path" starts from where the visitor stands; "Go there" flies there. */
function wirePlaces(ctx) {
  const norm = (s) => (s || '').trim().toLowerCase();
  const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
  let cat = '';                                             // '' = all categories
  const catsBox = $('place-cats');
  const drawCats = () => {
    const names = new Map();                                // normalised -> first spelling seen
    for (const p of ctx.pois) if (norm(p.category) && !names.has(norm(p.category))) names.set(norm(p.category), p.category.trim());
    if (cat && !names.has(cat)) cat = '';
    catsBox.innerHTML = '';
    catsBox.hidden = names.size === 0;
    for (const [key, label] of [['', 'All'], ...[...names].sort((a, b) => cmp(a[0], b[0]))]) {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = label;
      b.dataset.cat = key;
      b.className = key === cat ? '' : 'secondary';
      b.setAttribute('aria-pressed', String(key === cat));
      b.onclick = () => { cat = key; drawCats(); run(false); };
      catsBox.appendChild(b);
    }
  };
  const choose = (id) => {
    selectPoi(ctx, id);
    faceSelected(ctx);
    $('search-msg').textContent = `${ctx.selected.name}: choose "Go there" or "Show walking path".`;
    state.lastChosen = id;
  };
  const run = (jump) => {
    const q = $('search').value;
    const pool = ctx.pois.filter((p) => !cat || norm(p.category) === cat);
    const res = search(pool.map(asSearchable), q);
    const browsing = res.status === 'empty_query';
    const hits = browsing ? pool.map((p) => ({ poi_id: p.poi_id, display_name: p.name }))
      .sort((a, b) => cmp(a.display_name.toLowerCase(), b.display_name.toLowerCase()) || cmp(a.poi_id, b.poi_id)) : res.hits;
    const where = cat ? ` in "${cat}"` : '';
    const empty = studio ? 'No places labelled yet – use "Add a place label".' : 'No places are labelled in this model.';
    $('search-msg').textContent = {
      empty_query: !ctx.pois.length ? empty : `${hits.length} place${hits.length === 1 ? '' : 's'}${where} – type to search, or choose one:`,
      not_found: `No place${where} matches "${q}".`, ambiguous: `${hits.length} matches${where} – choose one:`,
      unique: `1 match${where}${jump ? '' : ' – press Enter to go there'}` }[res.status];
    const list = $('results');
    list.innerHTML = '';
    for (const h of hits) {
      const li = document.createElement('li');
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = h.display_name;
      b.onclick = () => choose(h.poi_id);
      li.appendChild(b);
      list.appendChild(li);
    }
    if (jump && res.status === 'unique') choose(res.hits[0].poi_id);
    state.lastSearch = { ...res, category: cat, listed: hits.length };
    return res;
  };
  $('search-form').addEventListener('submit', (e) => { e.preventDefault(); run(true); });
  $('search').addEventListener('input', () => run(false));
  $('poi-jump').onclick = () => goToSelected(ctx);
  $('poi-route').onclick = () => requestRoute(ctx);
  $('poi-ar').onclick = () => openArWalk(ctx);
  ctx.search = () => run(true);
  ctx.refreshPlaces = () => { drawCats(); run(false); };
  ctx.refreshPlaces();
}

/** AR Walk on the drawn path (web/js/arNav.js). Called straight from the tap: iOS asks for sensor access only then. */
function openArWalk(ctx) {
  const r = state.lastRoute;
  const why = arUnavailableReason();
  const nav = ctx.pkg.navigation;
  const mpu = nav.metres_per_unit || 1.6 / ctx.eye;                 // unknown scale: a typical standing eye height
  const poly = r && r.polyline_model;
  ctx.app.paused = true;                                            // the 3D view stops drawing while AR runs
  const resume = () => { ctx.app.paused = false; state.lastAr = window.__nammaAr || null; };
  if (why || !poly) {
    startArWalk({ poly, mpu, onExit: resume });                     // shows the explanation and comes back
    return;
  }
  startArWalk({ poly, mpu, scaleAssumed: !nav.metres_per_unit || nav.scale_basis === 'assumed_capture_height',
    destName: ctx.selected ? ctx.selected.name : 'the destination',
    starts: startChoices(poly, ctx.pois.filter((p) => !ctx.selected || p.poi_id !== ctx.selected.poi_id), mpu),
    onExit: resume });
}

/** Turn the view towards the selected place without moving (0.5 s). */
function faceSelected(ctx) {
  if (!ctx.selected) return;
  const { app, walker } = ctx;
  const p = app.camera.position, P = ctx.selected.position;
  const dx = P[0] - p.x, dy = P[1] - p.y, dz = P[2] - p.z, len = Math.hypot(dx, dy, dz) || 1;
  const y0 = walker.yaw, x0 = walker.pitch;
  let dyaw = Math.atan2(-dx, -dz) - y0;
  dyaw = Math.atan2(Math.sin(dyaw), Math.cos(dyaw));
  const pitch = Math.max(-0.6, Math.min(0.6, Math.asin(dy / len)));
  const t0 = performance.now();
  app.tween = (now) => {
    const t = Math.min(1, (now - t0) / 500), s = t * t * (3 - 2 * t);
    walker.yaw = y0 + dyaw * s;
    walker.pitch = x0 + (pitch - x0) * s;
    walker.apply();
    if (t >= 1) app.tween = null;
  };
}

async function goToSelected(ctx) {
  if (!ctx.selected) return;
  const [pos, target, onFloor] = poiView(ctx, ctx.selected);
  await flyTo(ctx, pos, target);
  if (onFloor) {                                         // standing on the floor: carry on walking from here
    ctx.walker.setMode('walk');
    $('hud-mode').textContent = 'walk';
    $('mode-toggle').textContent = 'Fly mode';
  }
  state.lastJump = { poi_id: ctx.selected.poi_id, position: pos, on_floor: onFloor };
}

/** The package's route grid, decoded once (null when the package has none or it is unreadable). */
function routeGridOf(ctx) {
  if (ctx.routeGrid === undefined) {
    ctx.routeGrid = null;
    if (ctx.data.routeGrid) {
      try { ctx.routeGrid = decodeRoamGrid(ctx.data.routeGrid); } catch (e) { state.errors.push({ kind: 'route_grid', message: e.message }); }
    }
  }
  return ctx.routeGrid;
}

/** Walking path planned in the browser (published sites). Same display contract as the Studio's /route reply.
 * Always "unverified": the floor / obstacle map is automatic and the independent validator runs only in the Studio. */
function localRoute(ctx, start) {
  const g = routeGridOf(ctx), nav = ctx.pkg.navigation, mpu = nav.metres_per_unit || null;
  const metres = (u) => (mpu ? `${nav.scale_basis === 'assumed_capture_height' ? '≈ ' : ''}${(u * mpu).toFixed(1)} m` : `${u.toFixed(1)} model units`);
  const oneMetre = mpu ? 1 / mpu : 0.7 * ctx.eye;              // goal snap / start move limit: 1 m (policy), in model units
  const p = ctx.selected.position;
  // comfort: paths are pushed away from obstacles nearer than 0.5 m beyond body clearance (corridor centring)
  // a grid exported at the minimum body radius also carries the preferred one: keep it wherever possible
  const rg = ctx.data.routeGrid || {};
  const preferExtra = rg.preferred_radius_m && rg.agent_radius_m && mpu
    ? (rg.preferred_radius_m - rg.agent_radius_m) / mpu : 0;
  const r = planRoute(g, start, [p[0], p[2]], { maxGoalSnap: oneMetre, maxStartMove: oneMetre, comfort: 0.5 * oneMetre, preferExtra });
  const out = { status: r.status, polyline_model: [], planner: 'browser', scale_basis: nav.scale_basis };
  if (r.status === 'start_blocked') {
    return { ...out, title: 'Your position is not on confirmed open floor',
      message: 'Paths start only from floor that was reconstructed and is clear of obstacles. Walk to an open area (or jump to a photo viewpoint) and try again.' };
  }
  if (r.status === 'goal_not_snappable') {
    return { ...out, title: 'No reachable floor next to this place', message: 'There is no reconstructed open floor within 1 m of the label.' };
  }
  if (r.status === 'unreachable') {
    return { ...out, title: 'Destination unreachable on the reconstructed floor',
      message: 'The reconstructed open floor does not connect your position to this place. Parts of the floor may simply be missing from the reconstruction.' };
  }
  return { ...out, status: 'unverified', polyline_model: r.polyline, length_units: r.length,
    title: `Walking path – ${metres(r.length)}${r.tight ? ' (tight passage)' : ''}`,      // status stays 'unverified'
    tight_passage: !!r.tight,
    message: (r.tight ? 'The only way there passes a narrow gap (a door or doorway is often scanned narrower than it is). ' : '')
      + 'This path stays on reconstructed floor and keeps body clearance from every obstacle that was reconstructed. '
      + 'It is NOT verified: objects missing from the reconstruction cannot be ruled out'
      + (nav.scale_basis === 'assumed_capture_height' ? ', and the scale is assumed from a typical phone height.' : '.')
      + (r.startMoved > 0.01 ? ` (Started from the nearest clear floor, ${metres(r.startMoved)} from where you stand.)` : '') };
}

async function requestRoute(ctx) {
  const box = $('route-status');
  box.hidden = false;
  box.dataset.state = 'pending';
  box.textContent = 'Computing a walking path…';
  stopGuidance(ctx);
  const [start, moved] = routeStart(ctx);
  try {
    const r = studio ? await api('/route', { method: 'POST', body: JSON.stringify({ start, poi_id: ctx.selected.poi_id }) })
      : localRoute(ctx, start);
    r.start_moved = moved;
    state.lastRoute = r;
    box.dataset.state = r.status;
    box.innerHTML = '';
    const strong = document.createElement('strong');
    strong.textContent = r.title;
    const det = document.createElement('div');
    det.className = 'small';
    det.textContent = r.message + (moved ? ' (Starting from the nearest clear floor.)' : '');
    box.append(strong, det);
    ctx.app.routeGroup.clear();
    if (r.polyline_model && r.polyline_model.length > 1) {
      drawRoute(ctx, r.polyline_model, r.status);
      startGuidance(ctx, r.polyline_model, box);
      $('poi-ar').hidden = false;
    }
  } catch (e) {
    box.dataset.state = 'error';
    box.textContent = `Route request failed: ${e.message}`;
  }
}

function drawRoute(ctx, poly, status) {
  const y = 0.04 * ctx.eye;
  const pts = poly.map(([x, z]) => new THREE.Vector3(x, y, z));
  const color = status === 'validated' ? 0x16a34a : 0xf59e0b;
  const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts),
    new THREE.LineDashedMaterial({ color, dashSize: 0.12 * ctx.eye, gapSize: status === 'validated' ? 0.0001 : 0.08 * ctx.eye, depthTest: false,
      transparent: true }));                              // late pass: over the photoreal splat
  line.computeLineDistances();
  line.renderOrder = 8;
  ctx.app.routeGroup.add(line);
  // direction chevrons on the floor every ~0.6 eye heights, and a pin at the destination
  const total = polylineLength(poly), stepLen = 0.6 * ctx.eye;
  const chevron = new THREE.Shape();
  const s = 0.09 * ctx.eye;
  chevron.moveTo(0, s); chevron.lineTo(s * 0.8, -s * 0.6); chevron.lineTo(0, -s * 0.15); chevron.lineTo(-s * 0.8, -s * 0.6); chevron.closePath();
  const geo = new THREE.ShapeGeometry(chevron);
  geo.rotateX(-Math.PI / 2);                              // flat on the floor, tip towards -Z
  const mat = new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true, side: THREE.DoubleSide });
  for (let d = stepLen * 0.5; d < total - stepLen * 0.25; d += stepLen) {
    const { point, heading } = pointAlong(poly, d);
    const m = new THREE.Mesh(geo, mat);
    m.position.set(point[0], y, point[1]);
    m.rotation.y = Math.atan2(-heading[0], -heading[1]);
    m.renderOrder = 8;
    ctx.app.routeGroup.add(m);
  }
  const end = poly[poly.length - 1];
  const pin = new THREE.Mesh(new THREE.CylinderGeometry(0.02 * ctx.eye, 0.02 * ctx.eye, 0.9 * ctx.eye, 10),
    new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true, opacity: 0.9 }));
  pin.position.set(end[0], 0.45 * ctx.eye, end[1]);
  pin.renderOrder = 8;
  ctx.app.routeGroup.add(pin);
  if (ctx.app.minimap) ctx.app.minimap.setRoute(poly);
}

/** Guidance along a drawn path: live distance remaining while the visitor walks, arrival notice, and an optional
 * "Walk me there" that moves the camera along the path at walking pace (any movement key takes control back). */
function startGuidance(ctx, poly, box) {
  const nav = ctx.pkg.navigation, mpu = nav.metres_per_unit || null;
  const fmt = (u) => (mpu ? `${(u * mpu).toFixed(1)} m` : `${u.toFixed(1)} units`);
  const row = document.createElement('div');
  row.className = 'row';
  row.style.marginTop = '8px';
  const follow = document.createElement('button');
  follow.type = 'button';
  follow.id = 'route-follow';
  follow.textContent = 'Walk me there';
  const left = document.createElement('span');
  left.className = 'small';
  left.id = 'route-remaining';
  row.append(follow, left);
  box.append(row);
  const total = polylineLength(poly);
  const g = { poly, total, arrived: false, following: false, timer: 0 };
  ctx.guidance = g;
  const refresh = () => {
    const p = ctx.app.camera.position;
    const { remaining, offPath } = remainingFrom(poly, p.x, p.z);
    const end = poly[poly.length - 1];
    if (!g.arrived && Math.hypot(end[0] - p.x, end[1] - p.z) < 0.35 * ctx.eye) {
      g.arrived = true;
      left.textContent = `You have arrived at ${ctx.selected ? ctx.selected.name : 'the destination'}.`;
      toast(left.textContent);
    } else if (!g.arrived) {
      left.textContent = offPath > 1.2 * ctx.eye ? `${fmt(remaining)} left – you are off the path (press the path button to re-plan)` : `${fmt(remaining)} left`;
    }
    state.lastGuidance = { remaining, offPath, arrived: g.arrived, following: g.following };
  };
  g.timer = setInterval(refresh, 250);
  refresh();
  follow.onclick = () => {
    if (g.following) { g.following = false; ctx.app.tween = null; follow.textContent = 'Walk me there'; return; }
    const p = ctx.app.camera.position;
    let d = total - remainingFrom(poly, p.x, p.z).remaining;          // start from the nearest point on the path
    const speed = 1.1 * ctx.eye;                                       // about a comfortable walking pace
    let prev = performance.now();
    g.following = true;
    follow.textContent = 'Stop';
    ctx.walker.setMode('walk');
    ctx.app.tween = (now) => {
      const dt = Math.min(0.25, Math.max(0, (now - prev) / 1000));     // weak GPUs: keep walking pace at ~4 fps
      prev = now;
      const moving = ['forward', 'back', 'left', 'right'].some((k) => ctx.walker.has(k));
      d = Math.min(total, d + speed * dt);
      const { point } = pointAlong(poly, d), ahead = pointAlong(poly, Math.min(total, d + 0.8 * ctx.eye)).point;
      ctx.app.camera.position.set(point[0], ctx.eye, point[1]);
      if (Math.hypot(ahead[0] - point[0], ahead[1] - point[1]) > 1e-6) {
        let dy = Math.atan2(-(ahead[0] - point[0]), -(ahead[1] - point[1])) - ctx.walker.yaw;
        dy = Math.atan2(Math.sin(dy), Math.cos(dy));
        ctx.walker.yaw += dy * Math.min(1, 4 * dt);                     // turn smoothly into each corner
        ctx.walker.pitch += (0 - ctx.walker.pitch) * Math.min(1, 3 * dt);
      }
      ctx.walker.apply();
      if (d >= total || moving) { ctx.app.tween = null; g.following = false; follow.textContent = 'Walk me there'; }
    };
  };
}

function stopGuidance(ctx) {
  const g = ctx.guidance;
  if (!g) return;
  clearInterval(g.timer);
  if (g.following) ctx.app.tween = null;
  ctx.guidance = null;
}

// ------------------------------------------------------------------ mini-map
function wireMinimap(ctx) {
  const { app, walker, eye } = ctx;
  if (!app.appearance) return;
  try {
    app.minimap = createMinimap({ app, walker, eye, canvas: $('minimap-canvas'), onGo: (x, z) => {
      const g = walker.grid;
      if (walker.mode === 'walk' && g && !isAllowed(g, x, z)) { toast('Not a walking spot – click on open floor (or switch to fly mode).'); return; }
      const dir = new THREE.Vector3();
      app.camera.getWorldDirection(dir);
      const y = walker.mode === 'walk' ? eye : app.camera.position.y;
      flyTo(ctx, [x, y, z], [x + dir.x, y + dir.y, z + dir.z], 600);
    } });
  } catch (e) {
    state.errors.push({ kind: 'minimap', message: e.message });
    return;
  }
  app.minimap.setPois(ctx.pois);
  const box = $('minimap'), btn = $('map-toggle');
  const compact = window.matchMedia('(max-width: 840px)').matches;
  const preference = compact ? 'namma.map.compact' : 'namma.map';
  let shown = !compact;
  try {
    const stored = localStorage.getItem(preference);
    if (stored !== null) shown = stored === 'on';
  } catch { /* no storage */ }
  const show = (on, remember = true) => {
    shown = on;
    box.hidden = !on;
    btn.textContent = on ? 'Hide map' : 'Show map';
    if (remember) {
      try { localStorage.setItem(preference, on ? 'on' : 'off'); } catch { /* no storage */ }
    }
  };
  btn.hidden = false;
  btn.onclick = () => show(!shown);
  $('minimap-close').onclick = () => show(false);
  window.addEventListener('keydown', (e) => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target && e.target.tagName)) return;
    if (e.code === 'KeyN') show(!shown);
  });
  show(shown, false);
  state.minimap = true;
}

// ------------------------------------------------------------------ photo viewpoints
function wireViewpoints(ctx, startPose) {
  const cams = ctx.data.cameras;
  $('cam-next').disabled = cams.length === 0;
  $('cam-prev').disabled = cams.length === 0;
  let i = -1;
  const show = (k) => {
    if (!cams.length) return;
    i = (k + cams.length) % cams.length;
    const c = cams[i];
    const t = [c.position[0] + c.forward[0], c.position[1] + c.forward[1], c.position[2] + c.forward[2]];
    flyTo(ctx, c.position, t, 600);
    $('cam-label').textContent = `${i + 1} / ${cams.length} · ${c.name}`;
  };
  $('cam-next').onclick = () => show(i + 1);
  $('cam-prev').onclick = () => show(i - 1);
  $('cam-label').textContent = cams.length ? `${cams.length} photo positions` : 'none';
  ctx.showCamera = show;
  ctx.startPose = startPose;
}

// ------------------------------------------------------------------ studio tools
// ---- length measuring: click points in a chain; each segment shows its length in the view. A live line follows the
// pointer; Shift makes the next segment exactly level or upright; clicking the first point again closes a shape (area);
// Backspace removes the last point; Esc starts a new chain. Points are picked on the mesh, which stays under the
// photoreal splat (lined up to a few centimetres).
const UNITS = {
  m: { len: (m) => `${m.toFixed(2)} m`, area: (m2) => `${m2.toFixed(2)} m²` },
  cm: { len: (m) => `${(m * 100).toFixed(1)} cm`, area: (m2) => `${m2.toFixed(2)} m²` },
  ft: {
    len: (m) => { const inch = m / 0.0254, ft = Math.floor(inch / 12); return `${ft} ft ${(inch - 12 * ft).toFixed(1)} in`; },
    area: (m2) => `${(m2 / 0.09290304).toFixed(1)} ft²`,
  },
};

function polygonArea(pts) {                     // planar polygon in 3D: half the length of its Newell normal
  const n = new THREE.Vector3();
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i], b = pts[(i + 1) % pts.length];
    n.x += (a.y - b.y) * (a.z + b.z); n.y += (a.z - b.z) * (a.x + b.x); n.z += (a.x - b.x) * (a.y + b.y);
  }
  return n.length() / 2;
}

function wireMeasure(ctx) {
  const { app, pkg, eye } = ctx;
  const group = new THREE.Group();
  group.name = 'measurements';
  app.scene.add(group);
  // transparent: drawn in the late pass, after the photoreal splat (opaque lines were painted over by it)
  const dotMat = new THREE.MeshBasicMaterial({ color: 0xfacc15, depthTest: false, transparent: true });
  const lineMat = new THREE.LineBasicMaterial({ color: 0xfacc15, depthTest: false, transparent: true });
  const previewMat = new THREE.LineDashedMaterial({ color: 0xfacc15, dashSize: 0.03 * eye, gapSize: 0.02 * eye, depthTest: false,
    transparent: true });
  const m = { on: false, chains: [], current: null, shift: false };
  state.measure = m;
  const mpu = pkg.scale && pkg.scale.metres_per_unit;
  let unit = 'm';
  try { const u = localStorage.getItem('namma.measureUnit'); if (UNITS[u]) unit = u; } catch { /* no storage */ }
  $('measure-unit').value = unit;
  const fmt = (u) => (mpu ? UNITS[unit].len(u * mpu) : formatLength(u, pkg.scale));
  const fmtArea = (u2) => (mpu ? UNITS[unit].area(u2 * mpu * mpu) : `${u2.toFixed(2)} model units²`);
  const btn = $('measure-btn');
  const hint = (t) => { $('measure-hint').textContent = t; };
  const segs = (c) => {
    const s = c.points.slice(1).map((b, i) => [c.points[i], b]);
    if (c.closed) s.push([c.points[c.points.length - 1], c.points[0]]);
    return s;
  };
  const total = (c) => segs(c).reduce((t, [a, b]) => t + a.distanceTo(b), 0);

  // ---- live preview from the last point to the pointer
  const preview = {
    line: new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), previewMat),
    label: labelSprite(' ', eye * 0.6), text: '',
  };
  preview.line.renderOrder = 9;
  const hidePreview = () => { preview.line.visible = false; preview.label.visible = false; };
  hidePreview();

  // ---- scene objects, rebuilt from the chains on every change (a handful of points: cheap)
  const redraw = () => {
    group.clear();
    for (const c of m.chains) {
      for (const p of c.points) {
        const dot = new THREE.Mesh(new THREE.SphereGeometry(0.012 * eye, 12, 8), dotMat);
        dot.position.copy(p);
        dot.renderOrder = 9;
        group.add(dot);
      }
      for (const [a, b] of segs(c)) {
        const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), lineMat);
        line.renderOrder = 9;
        group.add(line);
        const label = labelSprite(fmt(a.distanceTo(b)), eye * 0.6);
        label.position.copy(a).add(b).multiplyScalar(0.5);
        group.add(label);
      }
      if (c.closed) {
        const centre = c.points.reduce((s, p) => s.add(p), new THREE.Vector3()).multiplyScalar(1 / c.points.length);
        const label = labelSprite(`area ${fmtArea(polygonArea(c.points))}`, eye * 0.7);
        label.position.copy(centre);
        group.add(label);
      }
    }
    group.add(preview.line, preview.label);
  };

  // ---- the list in the side panel
  const list = () => {
    const ol = $('measure-list');
    ol.innerHTML = '';
    m.chains.forEach((c, k) => {
      const head = document.createElement('li');
      const t = document.createElement('strong');
      t.textContent = `#${k + 1}` + (segs(c).length > 1 ? ` · total ${fmt(total(c))}` : '')
        + (c.closed ? ` · area ${fmtArea(polygonArea(c.points))}` : '');
      const del = document.createElement('button');
      del.type = 'button'; del.className = 'secondary'; del.textContent = '×';
      del.setAttribute('aria-label', `Delete measurement ${k + 1}`);
      del.onclick = () => { m.chains.splice(k, 1); if (m.current === c) m.current = null; hidePreview(); redraw(); list(); };
      head.append(t, del);
      ol.append(head);
      for (const [a, b] of segs(c)) {
        const li = document.createElement('li');
        const flat = Math.hypot(b.x - a.x, b.z - a.z), up = Math.abs(b.y - a.y);
        li.textContent = `${fmt(a.distanceTo(b))}  (across ${fmt(flat)}, height ${fmt(up)})`;
        ol.append(li);
      }
    });
    $('measure-panel').hidden = !m.on && !m.chains.length;
  };

  // ---- picking
  const screenXY = (e) => {
    if (document.pointerLockElement === app.canvas) {           // looking around: measure at the crosshair
      const r = app.canvas.getBoundingClientRect();
      return [r.left + r.width / 2, r.top + r.height / 2];
    }
    return [e.clientX, e.clientY];
  };
  const constrain = (a, p) => {                                 // Shift: exactly level, or exactly upright
    const flat = Math.hypot(p.x - a.x, p.z - a.z), up = Math.abs(p.y - a.y);
    return up > flat ? new THREE.Vector3(a.x, p.y, a.z) : new THREE.Vector3(p.x, a.y, p.z);
  };
  const hitAt = (x, y) => {
    const hit = app.pick(x, y, app.appearance ? [app.appearance] : []);
    return hit ? hit.point.clone() : null;
  };
  const nearFirst = (c, x, y) => {                              // within 14 px of the chain's first point on screen
    if (!c || c.points.length < 3) return false;
    const r = app.canvas.getBoundingClientRect();
    const s = c.points[0].clone().project(app.camera);
    return Math.hypot((s.x + 1) / 2 * r.width + r.left - x, (1 - s.y) / 2 * r.height + r.top - y) < 14;
  };
  const pick = (e) => {
    const [x, y] = screenXY(e);
    if (nearFirst(m.current, x, y)) {                           // close the shape
      m.current.closed = true;
      m.current = null;
      hidePreview();
      hint('Shape closed: its area is shown. Click to start a new measurement.');
      redraw(); list();
      return;
    }
    let p = hitAt(x, y);
    if (!p) { toast('No surface there – click on the room.'); return; }
    if (!m.current) { m.current = { points: [], closed: false }; m.chains.push(m.current); }
    const c = m.current;
    if (c.points.length && (e.shiftKey || m.shift)) p = constrain(c.points[c.points.length - 1], p);
    c.points.push(p);
    hint(c.points.length === 1 ? 'Click the next point (hold Shift: level / upright).'
      : 'Click to continue, the first point to close the shape, Esc for a new measurement.');
    redraw(); list();
  };

  let pending = null;
  const updatePreview = () => {
    const e = pending;
    pending = null;
    const c = m.current;
    if (!m.on || !c || !c.points.length || !e) { hidePreview(); return; }
    const [x, y] = screenXY(e);
    let p = hitAt(x, y);
    if (!p) { hidePreview(); return; }
    const a = c.points[c.points.length - 1];
    if (m.shift) p = constrain(a, p);
    if (nearFirst(c, x, y)) p = c.points[0].clone();
    preview.line.geometry.setFromPoints([a, p]);
    preview.line.computeLineDistances();
    const text = fmt(a.distanceTo(p));
    if (text !== preview.text) {
      group.remove(preview.label);
      preview.label = labelSprite(text, eye * 0.6);
      preview.text = text;
      group.add(preview.label);
    }
    preview.label.position.copy(a).add(p).multiplyScalar(0.5);
    preview.line.visible = preview.label.visible = true;
  };
  app.canvas.addEventListener('mousemove', (e) => {
    if (!m.on) return;
    if (!pending) requestAnimationFrame(updatePreview);
    pending = e;
  });

  // ---- actions
  const undo = () => {
    const c = m.current || m.chains[m.chains.length - 1];
    if (!c) return;
    if (c.closed) c.closed = false;
    else c.points.pop();
    if (!c.points.length) { m.chains.splice(m.chains.indexOf(c), 1); m.current = null; } else m.current = c;
    hidePreview(); redraw(); list();
  };
  const setOn = (on) => {
    m.on = on;
    if (on && document.pointerLockElement) document.exitPointerLock();
    app.onPick = on ? pick : (app.onPick === pick ? null : app.onPick);
    btn.textContent = on ? 'Stop measuring' : 'Measure';
    btn.classList.toggle('active', on);
    if (!on) { m.current = null; hidePreview(); }
    hint(on ? 'Click two or more points on the room to measure between them.' : '');
    list();
  };
  btn.onclick = () => setOn(!m.on);
  $('measure-clear').onclick = () => {
    m.chains = [];
    m.current = null;
    hidePreview(); redraw();
    if (m.on) hint('Click two or more points on the room to measure between them.');
    list();
  };
  $('measure-undo').onclick = undo;
  $('measure-unit').onchange = (e) => {
    unit = e.target.value;
    try { localStorage.setItem('namma.measureUnit', unit); } catch { /* no storage */ }
    preview.text = '';
    redraw(); list();
  };
  $('measure-copy').onclick = async () => {
    const lines = [...$('measure-list').children].map((li) => {
      const head = li.querySelector('strong');
      return head ? head.textContent : `  ${li.textContent}`;
    });
    try { await navigator.clipboard.writeText(lines.join('\n')); toast('Measurements copied.'); } catch { toast('Could not copy (clipboard not allowed here).'); }
  };
  window.addEventListener('keydown', (e) => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target && e.target.tagName)) return;
    if (e.key === 'Shift') m.shift = true;
    if (e.code === 'KeyM') setOn(!m.on);
    else if (e.code === 'Escape' && m.on && m.current) { m.current = null; hidePreview(); hint('New measurement: click its first point.'); }
    else if (e.code === 'Backspace' && m.on) { e.preventDefault(); undo(); }
  });
  window.addEventListener('keyup', (e) => { if (e.key === 'Shift') m.shift = false; });
  redraw();
  if (!mpu) hint('The scale of this model is unknown: lengths are in model units.');
}

/** Studio: mark mirrors (corners clicked on the wall), list / delete them, apply them to the model
 * (namma.studio.mirrors). Automatic suggestions are only shown as a count: a person decides. */
function wireMirrorTool(ctx, meshTargets) {
  const { app } = ctx;
  const group = new THREE.Group();
  app.measureGroup.parent.add(group);
  let pts = [];
  const msg = (s) => { $('mirror-msg').textContent = s; };
  const draw = () => {
    group.clear();
    const mat = new THREE.MeshBasicMaterial({ color: 0x3b82f6, depthTest: false });
    for (const p of pts) {
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.02 * ctx.eye, 10, 8), mat);
      dot.position.copy(p);
      dot.renderOrder = 9;
      group.add(dot);
    }
    if (pts.length > 1) {
      const line = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x3b82f6, depthTest: false }));
      line.renderOrder = 9;
      group.add(line);
    }
    $('mirror-save').disabled = pts.length < 3;
  };
  const list = (r) => {
    const ul = $('mirror-list');
    ul.innerHTML = '';
    for (const m of r.mirrors) {
      const li = document.createElement('li');
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = `Remove ${m.name}`;
      b.onclick = async () => { try { list(await api(`/mirrors/${encodeURIComponent(m.mirror_id)}`, { method: 'DELETE' })); } catch (e) { msg(e.message); } };
      li.appendChild(b);
      ul.appendChild(li);
    }
    const sug = (r.suggestions || []).length;
    const applied = r.applied ? ` Applied: ${r.applied.regions} mirror(s), ${r.applied.geometry_removed_m2} m² removed, ${r.applied.inferred_area_m2} m² inferred.` : '';
    msg(`${r.mirrors.length} mirror(s) marked.${sug ? ` ${sug} possible mirror area(s) suggested in the quality report (check them: they may be windows or doors).` : ''}${applied}`);
    state.mirrors = r;
  };
  const pick = (e) => {
    const hit = app.pick(e.clientX, e.clientY, meshTargets());
    if (!hit) { msg('No surface there – click on the wall at a corner of the mirror.'); return; }
    pts.push(hit.point.clone());
    draw();
    msg(`${pts.length} corner(s). Click the next corner${pts.length >= 3 ? ', or Save mirror' : ''}.`);
  };
  $('tool-mirror').onclick = async () => {
    if (document.pointerLockElement) document.exitPointerLock();
    $('mirror-box').hidden = false;
    pts = [];
    draw();
    try { list(await api('/mirrors')); } catch (e) { msg(e.message); }
    msg('Click the corners of the mirror on the wall, in order (at least 3).');
    app.onPick = pick;
  };
  $('mirror-undo').onclick = () => { pts.pop(); draw(); };
  $('mirror-cancel').onclick = () => { pts = []; draw(); app.onPick = null; $('mirror-box').hidden = true; };
  $('mirror-save').onclick = async () => {
    try {
      list(await api('/mirrors', { method: 'POST', body: JSON.stringify({ corners: pts.map((p) => [p.x, p.y, p.z]) }) }));
      pts = [];
      draw();
      app.onPick = pick;
    } catch (e) { msg(`Could not save: ${e.message}`); }
  };
  $('mirror-apply').onclick = async () => {
    $('mirror-apply').disabled = true;
    msg('Applying the mirrors (cutting the model, rebuilding the walking maps)…');
    try {
      await api('/mirrors/apply', { method: 'POST', body: '{}' });
      msg('Done. Reloading the model…');
      setTimeout(() => location.reload(), 600);
    } catch (e) { msg(`Could not apply: ${e.message}`); $('mirror-apply').disabled = false; }
  };
}

function wireStudioTools(ctx) {
  const { app } = ctx;
  const meshTargets = () => (app.appearance ? [app.appearance] : []);
  $('tool-poi').onclick = () => {
    if (document.pointerLockElement) document.exitPointerLock();
    $('tool-msg').textContent = 'Click on the object or spot you want to label.';
    app.onPick = (e) => {
      const hit = app.pick(e.clientX, e.clientY, meshTargets());
      if (!hit) { $('tool-msg').textContent = 'No surface there – click on the model.'; return; }
      app.onPick = null;
      openPoiForm(ctx, hit.point);
    };
  };
  $('poi-cancel').onclick = () => { $('poi-form').hidden = true; $('tool-msg').textContent = ''; };
  wireMirrorTool(ctx, meshTargets);
  $('poi-form-el').onsubmit = async (e) => {
    e.preventDefault();
    const pt = ctx.pendingPoint;
    const cam = app.camera.position;
    const body = { name: $('poi-name').value.trim(), category: $('poi-cat').value.trim(),
      aliases: $('poi-alias').value.split(',').map((s) => s.trim()).filter(Boolean),
      position: [pt.x, pt.y, pt.z], view: { position: [cam.x, cam.y, cam.z], target: [pt.x, pt.y, pt.z] } };
    try {
      const r = await api('/pois', { method: 'POST', body: JSON.stringify(body) });
      ctx.pois = r.pois;
      renderPois(ctx);
      if (ctx.refreshPlaces) ctx.refreshPlaces();     // list + category buttons follow label edits
      $('poi-form').hidden = true;
      $('tool-msg').textContent = `Saved "${body.name}".`;
      toast(`Label saved: ${body.name}`);
    } catch (err) {
      $('tool-msg').textContent = `Could not save: ${err.message}`;
    }
  };
  // measuring / scale
  $('tool-measure').onclick = () => {
    if (document.pointerLockElement) document.exitPointerLock();
    app.measureGroup.clear();
    ctx.measure = [];
    $('measure-box').hidden = false;
    $('measure-value').textContent = '–';
    $('tool-msg').textContent = 'Click the first point of a distance you know (e.g. a door width).';
    app.onPick = (e) => {
      const hit = app.pick(e.clientX, e.clientY, meshTargets());
      if (!hit) return;
      ctx.measure.push(hit.point.clone());
      const dot = new THREE.Mesh(new THREE.SphereGeometry(0.025 * ctx.eye, 12, 8), new THREE.MeshBasicMaterial({ color: 0xef4444, depthTest: false }));
      dot.position.copy(hit.point);
      dot.renderOrder = 9;
      app.measureGroup.add(dot);
      if (ctx.measure.length === 2) {
        app.onPick = null;
        const [a, b] = ctx.measure;
        app.measureGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), new THREE.LineBasicMaterial({ color: 0xef4444, depthTest: false })));
        ctx.measureUnits = a.distanceTo(b);
        $('measure-value').textContent = formatLength(ctx.measureUnits, ctx.pkg.scale);
        $('tool-msg').textContent = 'Distance measured.';
      } else {
        $('tool-msg').textContent = 'Now click the second point.';
      }
    };
  };
  $('measure-apply').onclick = async () => {
    const metres = Number($('measure-real').value);
    if (!(metres > 0) || !ctx.measure || ctx.measure.length !== 2) { $('tool-msg').textContent = 'Measure two points and enter a length first.'; return; }
    const [a, b] = ctx.measure;
    $('tool-msg').textContent = 'Saving the scale and rebuilding the package…';
    try {
      await api('/calibration', { method: 'POST', body: JSON.stringify({ p1: a.toArray(), p2: b.toArray(), metres }) });
      $('tool-msg').textContent = 'Scale saved. Reloading…';
      setTimeout(() => location.reload(), 600);
    } catch (err) {
      $('tool-msg').textContent = `Could not set the scale: ${err.message}`;
    }
  };
  if ($('tool-rename')) {
    $('tool-rename').onclick = () => {
      if ($('rename-model-btn')) $('rename-model-btn').click();
    };
  }
}

function openPoiForm(ctx, point) {
  ctx.pendingPoint = point;
  $('poi-name').value = '';
  $('poi-cat').value = '';
  $('poi-alias').value = '';
  $('poi-form').hidden = false;
  $('poi-name').focus();
}

// ------------------------------------------------------------------ benchmark + self-test
const pct = (arr, p) => { const s = [...arr].sort((a, b) => a - b); return s.length ? s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))] : null; };

async function runBenchmark(ctx, seconds, expectSplat) {
  if (!Number.isFinite(seconds) || seconds <= 0 || seconds > 120) throw new Error('Benchmark duration must be between 0 and 120 seconds');
  const { app, walker, eye } = ctx;
  cancelAnimationFrame(app.raf);
  let hiddenAt = null;
  const onVis = () => { if (document.visibilityState !== 'visible' && hiddenAt === null) hiddenAt = performance.now(); };
  document.addEventListener('visibilitychange', onVis);
  const p0 = app.camera.position.clone();
  const yaw0 = walker.yaw;
  const intervals = [];
  await new Promise((resolve) => {
    const t0 = performance.now();
    let last = t0;
    const step = (now) => {
      intervals.push(now - last);
      applySplatBudget(app, now-last);
      last = now;
      const t = (now - t0) / 1000;
      walker.yaw = yaw0 + t * 0.6;           // deterministic look-around while circling the start point
      walker.pitch = -0.12 + 0.1 * Math.sin(t);
      app.camera.position.set(p0.x + 0.4 * eye * Math.cos(t * 0.3), p0.y, p0.z + 0.4 * eye * Math.sin(t * 0.3));
      walker.apply();
      app.render();
      if (t < seconds) requestAnimationFrame(step); else resolve();
    };
    requestAnimationFrame(step);
  });
  document.removeEventListener('visibilitychange', onVis);
  const frames = intervals.slice(1);
  const visible = hiddenAt === null && document.visibilityState === 'visible';
  const layer = state.splat?.shown ? 'splat' : 'mesh';
  const missingSplat = expectSplat && layer !== 'splat';
  const gl = app.renderer.getContext();
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  const res = {
    valid: visible && !missingSplat && frames.length >= seconds * 10,
    invalid_reason: missingSplat ? 'photoreal view failed to load' : !visible ? 'page not visible during run'
      : frames.length < seconds * 10 ? `only ${frames.length} frames delivered` : null,
    seconds, frames: frames.length,
    frame_ms: { median: pct(frames, 50), p95: pct(frames, 95), max: Math.max(...frames), mean: frames.reduce((a, b) => a + b, 0) / frames.length },
    over_33ms_share: frames.filter((f) => f > 33.4).length / frames.length,
    layer, splats: layer === 'splat' ? state.splat.splats : 0,
    lod: state.lodShown, triangles: state.triangles, draw_calls_last_frame: app.renderer.info.render.calls,
    adaptive_splats: app.splatBudget ? { ...app.splatBudget } : null,
    splat_visible: !!app.splat?.visible,
    canvas_px: [app.renderer.domElement.width, app.renderer.domElement.height], device_pixel_ratio: window.devicePixelRatio,
    gpu: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
    js_heap_mb: performance.memory ? Math.round(performance.memory.usedJSHeapSize / 2 ** 20) : null,
    gpu_memory_textures: app.renderer.info.memory.textures, gpu_memory_geometries: app.renderer.info.memory.geometries,
    user_agent: navigator.userAgent, timing: state.timing, package_id: ctx.pkg.package_id, page_url: location.href,
    at: new Date().toISOString(),
  };
  window.__nammaBench = res;
  $('bench-box').hidden = false;
  $('bench-summary').textContent = res.valid ? `VALID · median ${res.frame_ms.median.toFixed(1)} ms · p95 ${res.frame_ms.p95.toFixed(1)} ms · LOD ${res.lod}`
    : `INVALID: ${res.invalid_reason}`;
  fetch('/__bench', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(res) }).catch(() => {});
  let last = performance.now();
  const tick = (now) => { const dt = Math.min(0.1, (now - last) / 1000); applySplatBudget(app, now-last); last = now; if (app.tween) app.tween(now); else walker.update(dt); app.render(); app.raf = requestAnimationFrame(tick); };
  app.raf = requestAnimationFrame(tick);
  return res;
}

async function runSelftest(ctx, startPose) {
  const { app, walker, eye } = ctx;
  const results = [];
  const check = (id, name, pass, detail) => results.push({ id, name, pass: !!pass, detail: String(detail) });
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  check('ST-01', 'package verified and model shown', state.phase === 'ready' && state.triangles > 0, `${state.triangles} triangles, LOD ${state.lodShown}`);
  startPose();
  const p0 = app.camera.position.clone();
  check('ST-02', 'starts at the start view at eye height', Math.abs(p0.y - eye) < 1e-6, `y=${p0.y.toFixed(3)} eye=${eye.toFixed(3)}`);
  const stepKeys = (code, n) => { walker.keys.add(code); for (let k = 0; k < n; k++) walker.update(1 / 60); walker.keys.delete(code); for (let k = 0; k < 20; k++) walker.update(1 / 60); };
  stepKeys('KeyW', 40);                       // deterministic controller steps (rendering may be throttled)
  const moved = app.camera.position.distanceTo(p0);
  check('ST-03', 'W moves the camera (or is stopped by an obstacle)', moved > 0.05 * eye || walker.blockedMoves > 0, `moved ${moved.toFixed(3)} units, blocked moves ${walker.blockedMoves}`);
  const y0 = walker.yaw; walker.look(120, 0);
  check('ST-04', 'mouse look turns the view', Math.abs(walker.yaw - y0) > 0.1, `yaw change ${(walker.yaw - y0).toFixed(3)} rad`);
  walker.setMode('fly'); const fy = app.camera.position.y; stepKeys('KeyE', 30);
  check('ST-05', 'fly mode moves up', app.camera.position.y > fy + 0.02 * eye, `dy ${(app.camera.position.y - fy).toFixed(3)}`);
  startPose();
  check('ST-06', 'reset returns to start in walk mode', walker.mode === 'walk' && app.camera.position.distanceTo(p0) < 1e-6, `mode ${walker.mode}`);
  const g = walker.grid;
  let blockedTest = g ? 'no free spot next to an obstacle found' : 'no roam grid';
  let blockedOk = false;
  if (g) {
    // a spot where the body fits, with a not-allowed cell a few cells further along +x: walk into it
    const reach = Math.ceil(walker.radius / g.cell) + 4;
    outer: for (let r = 1; r < g.height - 1; r++) for (let c = 1; c < g.width - reach; c++) {
      const x = g.ox + (c + 0.5) * g.cell, z = g.oz + (r + 0.5) * g.cell;
      let wall = -1;
      for (let k = 1; k <= reach; k++) if (!g.allowed[r * g.width + c + k]) { wall = c + k; break; }
      if (wall < 0 || !walker.ok(x, z)) continue;
      walker.setPose([x, eye, z], [x + 1, eye, z]);
      stepKeys('KeyW', 180);
      const cx = app.camera.position.x;
      const wallX = g.ox + wall * g.cell;
      blockedOk = cx < wallX && isAllowed(g, cx, app.camera.position.z);
      blockedTest = `stopped at x=${cx.toFixed(3)}, obstacle cell starts at x=${wallX.toFixed(3)}`;
      break outer;
    }
  }
  check('ST-07', 'walking stops at reconstructed obstacles / edge', blockedOk, blockedTest);
  startPose();
  if (ctx.pois.length) {
    $('search').value = ctx.pois[0].name;
    const res = ctx.search();
    for (let k = 0; k < 120 && app.tween; k++) app.tween(performance.now() + k * 20);
    await wait(50);
    check('ST-08', 'search finds a labelled place and jumps to it', res.status !== 'not_found' && state.lastJump, `${res.status}; jumped to ${state.lastJump && state.lastJump.poi_id}`);
  } else {
    check('ST-08', 'search (no labelled places in this package)', true, 'not measurable: no POIs');
  }
  check('ST-09', 'pointer lock available', typeof app.canvas.requestPointerLock === 'function', 'requestPointerLock present');
  const visible = document.visibilityState === 'visible' && document.hasFocus();
  check('ST-10', 'frames are being rendered', app.frameTimes.length > 10 || !visible,
    app.frameTimes.length > 10 ? `${app.frameTimes.length} frames recorded` : `not measurable: page hidden or unfocused (${app.frameTimes.length} frames)`);
  startPose();
  const passed = results.filter((r) => r.pass).length;
  const out = { passed, total: results.length, allPassed: passed === results.length, results };
  window.__nammaSelftest = out;
  $('bench-box').hidden = false;
  $('bench-summary').textContent = `self-test ${passed}/${results.length}: ` + results.map((r) => `${r.pass ? 'PASS' : 'FAIL'} ${r.id}`).join(', ');
  return out;
}

main().catch((e) => fatal('unexpected', 'Something went wrong while starting the viewer.', e.stack || e.message));
