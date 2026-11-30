"""Fit and export one NYC development ceiling estimate from a masked photo and registered trim."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial.transform import Rotation

from nyc_ceiling_visibility import training_views, digest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from namma.studio.splat_blocks import write_splat_ply
from namma.studio.splat_spz import ply_to_spz

ROOT = REPO / "scratch/kaggle-nyc-prep"
IMAGES = ROOT / "local-bounded-diagnostic/images"
OUTPUT = REPO / "scratch/nyc-ceiling-estimate-v2"
# Development annotations, in the resized reference photo. Edges follow the upper molding.
TRIM = np.array([[8, 141], [302, 291], [602, 208], [723, 3]])
REFERENCE = "indoor_DSC02508.JPG"
IDS = [2508, 2509, 2542, 2541, 2532, 2531, 2543, 2506]
SIZE = (800, 455)


def estimate():
    preview = json.loads((REPO/"projects/nyc-verified-model/project.json").read_text())["splat_preview"]
    up = np.array(preview["world_up"])
    up /= np.linalg.norm(up)
    names = {f"indoor_DSC{i:05d}.JPG" for i in IDS}
    excluded = set((IMAGES.parent/"exclude.txt").read_text().splitlines())
    if names & excluded:
        raise ValueError("Ineligible photo")
    views = {n: (R, t, -R.T@t) for n, cid, R, t, _ in training_views(ROOT/"official-binary/images.bin", names) if cid == 1}
    if views.keys() != names:
        raise ValueError("Missing calibrated view")
    camera = (ROOT/"official-model/cameras.txt").read_text().split()
    if camera[:2] != ["1", "PINHOLE"]:
        raise ValueError("Expected undistorted NYC camera")
    w,h,fx,fy,cx,cy = map(float, camera[2:])
    focal = np.array([fx, fy])*SIZE/[w,h]
    principal = np.array([cx,cy])*SIZE/[w,h]
    R, t, centre = views[REFERENCE]
    def plane(uv, height):
        rays = np.column_stack(((uv-principal)/focal, np.ones(len(uv))))@R
        denom = rays@up
        if np.any(denom <= 0):
            raise ValueError("Plane lies outside upward rays")
        return centre + rays*((height-centre@up)/denom)[:,None]

    photos = {}
    gradients = {}
    for name in views:
        with Image.open(IMAGES/name) as image:
            rgb = np.asarray(image.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS),float)
        photos[name] = rgb
        gy,gx = np.gradient(ndimage.gaussian_filter(rgb.mean(axis=2), 1))
        gradients[name] = np.hypot(gx,gy)
    trim_pixels = np.concatenate([np.linspace(a,b,60)[4:-4] for a,b in zip(TRIM,TRIM[1:])])
    def score(height):
        xyz = plane(trim_pixels, height)
        scores = []
        for name,(rot,trans,_) in views.items():
            if name == REFERENCE:
                continue
            cam = xyz@rot.T+trans
            uv = cam[:,:2]/cam[:,2,None]*focal+principal
            valid = (cam[:,2]>0)&np.all((uv>2)&(uv<np.array(SIZE)-2),axis=1)
            if valid.sum()>=25:
                scores.append(np.mean(ndimage.map_coordinates(gradients[name],uv[valid].T[::-1],order=1)))
        return np.median(scores) if len(scores)>=3 else 0
    heights = centre@up + np.linspace(.35,2.5,216)
    scores = np.array([score(h) for h in heights])
    k = int(np.argmax(scores))
    if k in (0,len(scores)-1) or scores[k] < 1.5*np.median(scores):
        raise ValueError("Ambiguous trim height")
    height = heights[k]
    rgb = photos[REFERENCE]
    y,x = np.mgrid[:SIZE[1],:SIZE[0]]
    def fit(cx,cy,rx,ry):
        xx,yy=(x-cx)/rx,(y-cy)/ry
        radius = np.hypot(xx,yy)
        ring = (radius>=1)&(radius<=1.18)
        design = np.stack([np.ones_like(xx),xx,yy],axis=-1)
        coef = np.linalg.lstsq(design[ring],rgb[ring],rcond=None)[0]
        inside = radius<.8
        return coef, float(np.abs((design[inside]@coef)-rgb[inside]).mean()), float(np.abs(np.median(rgb[ring],axis=0)-rgb[inside]).mean())
    trials = [fit(cx,cy,32,21)[1:] for cx,cy in [(125,170),(325,200),(557,99)]]
    cx,cy,rx,ry = 53,49,38,25
    coef, err, flat = fit(cx,cy,rx,ry)
    linear = np.mean(trials,axis=0)[0] < np.mean(trials,axis=0)[1]
    uv = np.array([[i,j] for j in range(cy-ry,cy+ry,3) for i in range(cx-rx,cx+rx,3)])
    normalized=(uv-[cx,cy])/[rx,ry]
    r=np.linalg.norm(normalized,axis=1)
    uv, normalized, r = uv[r<1], normalized[r<1], r[r<1]
    xyz=plane(uv,height)
    design=np.column_stack([np.ones(len(r)),normalized])
    colors=design@coef if linear else np.broadcast_to(np.median(rgb[(np.hypot((x-cx)/rx,(y-cy)/ry)>=1)&(np.hypot((x-cx)/rx,(y-cy)/ry)<=1.18)],axis=0),(len(r),3))
    scales = np.linalg.norm(plane(uv+[3,0],height)-xyz,axis=1)
    alpha=np.clip((1-r)/.24,.005,.94)
    cols=dict(zip("xyz",xyz.T))
    for i in range(3):
        cols[f"f_dc_{i}"]=(colors[:,i]/255-.5)/.2820947918
        cols[f"scale_{i}"]=np.log(scales*(1.25 if i<2 else .08))
    rot, _ = Rotation.align_vectors(up[None,:],[[0,0,1]])
    for i,val in enumerate(np.roll(rot.as_quat(),1)):
        cols[f"rot_{i}"]=val
    cols["opacity"]=np.log(alpha/(1-alpha))
    OUTPUT.mkdir(parents=True,exist_ok=True)
    write_splat_ply(OUTPUT/"candidate.ply",cols,list(cols))
    ply_to_spz(OUTPUT/"candidate.ply",OUTPUT/"candidate.spz")
    # The overlay is a triangulated disk. Fit its interior from the annulus and fade its rim.
    vertices = []
    faces = []
    for ring in range(9):
        for sector in range(48):
            angle = sector * 2*np.pi/48
            local = ring/8*np.array([np.cos(angle),np.sin(angle)])
            position = plane(np.array([[cx,cy] + local*[rx,ry]]),height)[0]
            color = np.r_[1.,local]@coef if linear else colors[0]
            opacity = .70 * (1-(ring/8)**2)**2
            vertices.append([*position,*np.clip(color/255,0,1),opacity])
            if ring:
                a = (ring-1)*48+sector
                b = (ring-1)*48+(sector+1)%48
                faces.extend([a,a+48,b+48])
                if ring>1:
                    faces.extend([a,b+48,b])
    opening = np.array(preview["center"])
    layer = dict(version=1,vertices=vertices,faces=faces,
                 viewSegment=[(opening-[.12,0,0]).tolist(),(opening+[.12,0,0]).tolist()],viewRadius=.08)
    (OUTPUT/"ceiling-patch.json").write_text(json.dumps(layer,separators=(",",":")))
    report=dict(height=float(height), trim_peak=float(scores[k]),trim_median=float(np.median(scores)),
                source=REFERENCE, source_hashes={n:digest(IMAGES/n) for n in names}, heights=heights.tolist(),scores=scores.tolist(),
                support_pose={n:[rot.tolist(),t.tolist()] for n,(rot,t,c) in views.items()},
                camera=[*focal,*principal], rgb_mae_trials=trials,linear=bool(linear), target_mae=[err,flat],
                target_xyz=plane(np.array([[cx,cy]]),height)[0].tolist(), count=len(xyz), asset_sha256=digest(OUTPUT/"candidate.spz"))
    (OUTPUT/"estimate.json").write_text(json.dumps(report,indent=2))
    print({k:report[k] for k in ['height','trim_peak','trim_median','rgb_mae_trials','linear','target_mae','count']})

if __name__ == "__main__":
    estimate()




