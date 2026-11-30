/** A stationary ceiling backing inferred from the entire indoor capture in its +Y-up frame. */
import * as THREE from 'three';
import { sampleColor } from './meshCeilings.js';

const pause = () => new Promise(resolve => setTimeout(resolve, 0));
const quantile = (sorted, fraction) => sorted[Math.floor((sorted.length - 1) * fraction)];
const median = values => quantile(values.sort((a,b) => a-b), .5);

async function captureSamples(root) {
  const points = [], p = new THREE.Vector3(), textures = new Map();
  const add = (position, color) => {
    if ([position.x, position.y, position.z].every(Number.isFinite))
      points.push({ x: position.x, y: position.y, z: position.z, color });
  };
  root.updateWorldMatrix(true,true);
  if (root.packedSplats) {
    const packed = root.packedSplats, step = Math.max(1, Math.ceil(packed.numSplats/120000));
    for (let i=0; i<packed.numSplats; i+=step) {
      if (i % (step*10000) === 0) await pause();
      const s = packed.getSplat(i);
      if (s.opacity < .12) continue;
      add(p.copy(s.center).applyMatrix4(root.matrixWorld), s.color.clone().convertSRGBToLinear());
    }
  } else {
    const meshes = [];
    root.traverse(m => { if (m.isMesh && m.geometry.attributes.position) meshes.push(m); });
    const total = meshes.reduce((sum,m) => sum+m.geometry.attributes.position.count,0);
    const step = Math.max(1, Math.ceil(total/120000));
    for (const m of meshes) {
      const pos = m.geometry.attributes.position;
      for (let i=0; i<pos.count; i+=step) {
        if (i % (step*10000) === 0) await pause();
        add(p.fromBufferAttribute(pos,i).applyMatrix4(m.matrixWorld), sampleColor(m,i,textures));
      }
    }
  }
  return points;
}

export async function buildSceneCeiling(root, eyeY) {
  const samples = await captureSamples(root);
  if (samples.length < 60) return null;
  const range = key => samples.map(p=>p[key]).sort((a,b)=>a-b);
  const xs=range('x'), zs=range('z'), ys=range('y');
  const lower=quantile(ys,.025), top=quantile(ys,.993);
  const span=top-lower;
  if (!(span>0) || top<=eyeY) return null;
  // Quantile bounds suppress isolated reconstruction floaters. Cells with no nearby
  // captured footprint stay open even when another room lies across the bounding box.
  const resolution=Math.max(span/9,(quantile(xs,.999)-quantile(xs,.001))/150,
    (quantile(zs,.999)-quantile(zs,.001))/150);
  const left=quantile(xs,.001)-2*resolution, front=quantile(zs,.001)-2*resolution;
  const nx=Math.ceil((quantile(xs,.999)-left)/resolution)+4;
  const nz=Math.ceil((quantile(zs,.999)-front)/resolution)+4;
  const bins=Array.from({length:nx*nz},()=>[]);
  for (const p of samples) {
    const x=Math.floor((p.x-left)/resolution), z=Math.floor((p.z-front)/resolution);
    if (x>=0 && x<nx && z>=0 && z<nz && p.y<=top+.08*span) bins[z*nx+x].push(p);
  }
  const seeds=bins.map(bin=>{
    if (bin.length<4) return null;
    bin.sort((a,b)=>a.y-b.y);
    const peak=quantile(bin,.965).y;
    if (peak<Math.max(eyeY+.06*span,lower+.62*span)) return null;
    const ceiling=bin.filter(p=>p.y>=peak-.075*span && p.y<=peak+.075*span);
    if (!ceiling.length) return null;
    return {height:peak, color:['r','g','b'].map(k=>median(ceiling.map(p=>p.color[k])))};
  });
  // Carry wall/floor evidence across narrow sampling gaps. Enclosed voids in this
  // footprint include room interiors whose ceilings were never photographed.
  const size = nx * nz;
  const footprint = new Uint8Array(size);
  function neighbors(i) {
    const result = [];
    if (i % nx > 0) result.push(i - 1);
    if (i % nx < nx - 1) result.push(i + 1);
    if (i >= nx) result.push(i - nx);
    if (i + nx < size) result.push(i + nx);
    return result;
  }
  for (let i = 0; i < size; i++) {
    if (bins[i].length < 3) continue;
    footprint[i] = 1;
    for (const j of neighbors(i)) footprint[j] = 1;
  }
  const exterior = [];
  for (let i = 0; i < size; i++) {
    if (i >= nx && i < size - nx && i % nx !== 0 && i % nx !== nx - 1) continue;
    if (!footprint[i]) { footprint[i] = 2; exterior.push(i); }
  }
  for (let k = 0; k < exterior.length; k++) {
    for (const j of neighbors(exterior[k])) {
      if (!footprint[j]) { footprint[j] = 2; exterior.push(j); }
    }
  }

  // Group contiguous overhead samples at similar elevations. Propagate their
  // region labels across the interior so every tile of a region shares one plane.
  const region = new Int32Array(size).fill(-1);
  const planes = [], frontier = [];
  for (let i = 0; i < size; i++) {
    if (!seeds[i] || region[i] !== -1 || footprint[i] === 2) continue;
    const cells = [i], id = planes.length;
    region[i] = id;
    for (let k = 0; k < cells.length; k++) {
      for (const j of neighbors(cells[k])) {
        if (!seeds[j] || region[j] !== -1 || footprint[j] === 2) continue;
        if (Math.abs(seeds[i].height - seeds[j].height) > .12 * span) continue;
        region[j] = id;
        cells.push(j);
      }
    }
    if (cells.length < 3) {
      for (const j of cells) region[j] = -2;
      continue;
    }
    const finishes = cells.map(j => seeds[j].color);
    const luminance = ([r,g,b]) => .2126*r + .7152*g + .0722*b;
    finishes.sort((a,b) => luminance(a) - luminance(b));
    // Sample a lit midtone. Deep shadows and isolated lamp highlights make poor paint colors.
    planes.push({
      y: median(cells.map(j => seeds[j].height)) + .025 * span,
      paint: quantile(finishes, .7),
    });
    frontier.push(...cells);
  }
  for (let k = 0; k < frontier.length; k++) {
    const i = frontier[k];
    for (const j of neighbors(i)) {
      if (footprint[j] === 2 || region[j] >= 0) continue;
      region[j] = region[i];
      frontier.push(j);
    }
  }

  const vertices = [], colors = [], faces = [];
  for (const i of frontier) {
    const { y, paint } = planes[region[i]];
    const x = left + (i % nx) * resolution, z = front + Math.floor(i / nx) * resolution;
    const first = vertices.length / 3;
    vertices.push(x,y,z, x+resolution,y,z, x,y,z+resolution, x+resolution,y,z+resolution);
    for (let k = 0; k < 4; k++) colors.push(...paint);
    faces.push(first,first+1,first+2, first+1,first+3,first+2);
    // Close vertical steps between neighboring ceiling heights.
    for (const j of neighbors(i)) {
      if (region[j] < 0 || planes[region[j]].y >= y) continue;
      const low = planes[region[j]].y;
      const edge = j === i-1 ? [0,2] : j === i+1 ? [1,3] : j < i ? [0,1] : [2,3];
      const [a,b] = edge.map(corner => first + corner);
      const bottom = vertices.length / 3;
      vertices.push(vertices[3*a],low,vertices[3*a+2],vertices[3*b],low,vertices[3*b+2]);
      colors.push(...paint,...paint);
      faces.push(a,b,bottom, b,bottom+1,bottom);
    }
  }
  if (!faces.length) return null;
  const geo=new THREE.BufferGeometry();
  geo.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
  geo.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
  geo.setIndex(faces);
  const mat=new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,transparent:false,
    depthWrite:true,depthTest:true,toneMapped:false});
  const mesh=new THREE.Mesh(geo,mat);
  mesh.name='Scene-wide estimated ceiling';
  mesh.renderOrder=-20;
  return mesh;
}
