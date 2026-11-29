/** A private development layer in the reconstruction frame, visible from its checked viewpoints. */
import * as THREE from 'three';

export function ceilingPatch(data, sourceMatrix) {
  const finite = (v, n) => Array.isArray(v) && v.length === n && v.every(Number.isFinite);
  if (data.version === 2) {
    if (!Array.isArray(data.patches) || !data.patches.length || data.patches.length > 256 ||
        !data.patches.every(p => p?.version === 1) || !Array.isArray(data.stations) ||
        data.stations.length !== 2 * data.patches.length ||
        !data.stations.every(s => finite(s?.center, 3) && finite(s?.target, 3))) {
      throw new Error('Invalid automatic ceiling package');
    }
    const group = new THREE.Group();
    for (const patch of data.patches) group.add(ceilingPatch(patch, sourceMatrix));
    if (data.backings) {
      if (!Array.isArray(data.backings) || data.backings.length > data.patches.length ||
          !data.backings.every(p => p?.version === 1)) throw new Error('Invalid ceiling backing');
      for (const patch of data.backings) {
        const backing = ceilingPatch(patch, sourceMatrix);
        // Draw behind transparent splats. Opaque captured features keep their color.
        backing.renderOrder = -10;
        group.add(backing);
      }
    }
    group.userData.ceilingStations = data.stations;
    return group;
  }
  if (data.version !== 1 || !Array.isArray(data.vertices) || data.vertices.length < 3 ||
      data.vertices.length > 8192 || !data.vertices.every(v => finite(v, 7)) ||
      !Array.isArray(data.faces) || !data.faces.length || data.faces.length % 3 ||
      data.faces.length > 49152 || !data.faces.every(i => Number.isInteger(i) && i >= 0 && i < data.vertices.length) ||
      !Array.isArray(data.viewSegment) || data.viewSegment.length !== 2 ||
      !data.viewSegment.every(v => finite(v, 3)) || !(data.viewRadius > 0 && Number.isFinite(data.viewRadius))) {
    throw new Error('Invalid estimated ceiling patch');
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(data.vertices.flatMap(v => v.slice(0, 3)), 3));
  const colors = [];
  for (const v of data.vertices) {
    const color = new THREE.Color().setRGB(v[3], v[4], v[5], THREE.SRGBColorSpace);
    colors.push(color.r, color.g, color.b, v[6]);
  }
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 4));
  let opposite, blend = -1;
  if (data.oppositeRGB) {
    if (data.oppositeRGB.length !== data.vertices.length || !data.oppositeRGB.every(v => finite(v, 3))) {
      throw new Error('Invalid ceiling appearance');
    }
    if (data.oppositeAlpha && (!Array.isArray(data.oppositeAlpha) ||
        data.oppositeAlpha.length !== data.vertices.length ||
        !data.oppositeAlpha.every(v => Number.isFinite(v) && v >= 0 && v <= 1))) {
      throw new Error('Invalid ceiling visibility');
    }
    opposite = new Float32Array(colors.length);
    const c = new THREE.Color();
    data.oppositeRGB.forEach(([r,g,b], i) => {
      c.setRGB(r,g,b,THREE.SRGBColorSpace).toArray(opposite, i * 4);
      opposite[i * 4 + 3] = data.oppositeAlpha?.[i] ?? colors[i * 4 + 3];
    });
  }
  geometry.setIndex(data.faces);
  const material = new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true,
    depthTest: true, depthWrite: false, side: THREE.DoubleSide, toneMapped: false });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.matrixAutoUpdate = false;
  mesh.matrix.copy(sourceMatrix);
  mesh.renderOrder = 5;
  const [a,b] = data.viewSegment.map(p => new THREE.Vector3(...p).applyMatrix4(sourceMatrix));
  const segment = new THREE.Line3(a,b), nearest = new THREE.Vector3();
  mesh.onBeforeRender = (_, __, camera) => {
    segment.closestPointToPoint(camera.position, true, nearest);
    const fraction = camera.position.distanceTo(nearest) / data.viewRadius;
    material.opacity = 1 - THREE.MathUtils.smoothstep(fraction, 0.3, 1);
    if (opposite) {
      const t = THREE.MathUtils.smoothstep(segment.closestPointToPointParameter(camera.position, true), 0, 1);
      if (Math.abs(t-blend) > .001) {
        const attr = geometry.getAttribute('color');
        for (let i = 0; i < attr.count; ++i) {
          for (let j = 4*i; j < 4*i+4; ++j) attr.array[j] = colors[j] + t*(opposite[j]-colors[j]);
        }
        attr.needsUpdate = true;
        blend = t;
      }
    }
  };
  return mesh;
}
