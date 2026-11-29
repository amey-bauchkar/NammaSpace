/** Find interior holes in overhead mesh surfaces in the Studio model frame (+Y up). */
import * as THREE from 'three';

export function sampleColor(mesh, vertex, textures) {
  const { material, geometry } = mesh;
  const color = new THREE.Color();
  if (material.map && geometry.attributes.uv) {
    const map = material.map;
    if (!textures.has(map)) {
      const canvas = document.createElement('canvas');
      const image = map.image;
      const size = Math.min(1, 768 / Math.max(image.width, image.height));
      canvas.width = Math.max(1, Math.round(image.width * size));
      canvas.height = Math.max(1, Math.round(image.height * size));
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      textures.set(map, ctx.getImageData(0, 0, canvas.width, canvas.height));
    }
    const image = textures.get(map);
    const uv = map.transformUv(new THREE.Vector2().fromBufferAttribute(geometry.attributes.uv, vertex));
    const x = THREE.MathUtils.clamp(Math.floor(uv.x * image.width), 0, image.width - 1);
    const y = THREE.MathUtils.clamp(Math.floor(uv.y * image.height), 0, image.height - 1);
    const i = 4 * (y * image.width + x);
    return color.setRGB(image.data[i]/255, image.data[i+1]/255, image.data[i+2]/255, THREE.SRGBColorSpace);
  }
  if (geometry.attributes.color) return color.fromBufferAttribute(geometry.attributes.color, vertex);
  return material.color.clone();
}

export async function estimateMeshCeilings(root, eye) {
  const meshes = [];
  root.updateMatrixWorld(true);
  root.traverse(o => { if (o.isMesh && o.geometry.attributes.position) meshes.push(o); });
  const points = [], origins = [], ids = new Map(), edges = new Map();
  const scratch = new THREE.Vector3();
  const scale = eye * .00005;
  // Weld only overhead vertices, including duplicate UV seam vertices.
  for (const mesh of meshes) {
    const { position } = mesh.geometry.attributes, index = mesh.geometry.index;
    const local = new Int32Array(position.count).fill(-1);
    for (let i = 0; i < position.count; ++i) {
      scratch.fromBufferAttribute(position, i).applyMatrix4(mesh.matrixWorld);
      if (scratch.y < 1.32 * eye) continue;
      const key = [scratch.x,scratch.y,scratch.z].map(x => Math.round(x/scale)).join(',');
      if (!ids.has(key)) {
        ids.set(key, points.length);
        points.push(scratch.clone());
        origins.push([mesh,i]);
      }
      local[i] = ids.get(key);
    }
    const normal = new THREE.Vector3(), side = new THREE.Vector3();
    const count = index ? index.count : position.count;
    for (let k = 0; k < count; k += 3) {
      if (k % 60000 === 0) await new Promise(resolve => setTimeout(resolve, 0));
      const a = local[index ? index.getX(k) : k], b = local[index ? index.getX(k+1) : k+1];
      const c = local[index ? index.getX(k+2) : k+2];
      if (a < 0 && b < 0 && c < 0) continue;
      let facing = 0;
      if (a >= 0 && b >= 0 && c >= 0) {
        normal.subVectors(points[b],points[a]).cross(side.subVectors(points[c],points[a]));
        if (Math.abs(normal.y) > .80 * normal.length()) facing = Math.sign(normal.y);
      }
      for (const [u,v] of [[a,b],[b,c],[c,a]]) {
        if (u < 0 || v < 0 || u === v) continue;
        const key = u < v ? u+','+v : v+','+u;
        // A real opening has exactly one incident face per edge.
        if (edges.has(key)) edges.set(key,null);
        else edges.set(key,[u,v,facing]);
      }
    }
  }
  const next = new Map(), incoming = new Map(), facing = new Map();
  for (const edge of edges.values()) {
    if (!edge) continue;
    const [u,v,sign] = edge;
    next.set(u,next.has(u) ? -1 : v);
    incoming.set(v,(incoming.get(v) ?? 0)+1);
    facing.set(u,sign);
  }
  const visited = new Set(), textures = new Map(), group = new THREE.Group();
  for (const start of next.keys()) {
    if (visited.has(start)) continue;
    const ring = [];
    let id = start;
    while (next.has(id) && incoming.get(id) === 1 && !visited.has(id)) {
      visited.add(id);
      ring.push(id);
      id = next.get(id);
    }
    if (id !== start || ring.length < 3 || ring.length > 500) continue;
    const xyz = ring.map(i => points[i]);
    const outline = xyz.map(p => new THREE.Vector2(p.x,p.z));
    const area = THREE.ShapeUtils.area(outline);
    // Both winding conventions occur in imports. The interior loop has the
    // opposite winding to its surrounding faces projected into XZ.
    const winding = ring.reduce((sum,i) => sum+facing.get(i),0) / ring.length;
    if (Math.abs(winding) < .62 || winding*area <= 0 ||
        Math.abs(area) < .009*eye*eye || Math.abs(area) > 1.8*eye*eye) continue;
    const box = new THREE.Box3().setFromPoints(xyz);
    const size = box.getSize(new THREE.Vector3());
    if (size.y > .065*eye || Math.max(size.x,size.z) > 2.2*eye) continue;
    const tris = THREE.ShapeUtils.triangulateShape(outline,[]);
    if (tris.length !== ring.length-2) continue;
    const shades = ring.map(i => sampleColor(...origins[i],textures));
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position',new THREE.Float32BufferAttribute(xyz.flatMap(v => v.toArray()),3));
    geometry.setAttribute('color',new THREE.Float32BufferAttribute(shades.flatMap(v => v.toArray()),3));
    geometry.setIndex(tris.flat());
    const patch = new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({ vertexColors:true, side:THREE.DoubleSide }));
    group.add(patch);
  }
  group.name = 'estimated ceiling holes';
  return group;
}
