"""Build a multi-view NYC entrance ceiling appearance layer using development trim annotations."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scratch/nyc-ceiling-surface-v3"
INPUT = ROOT / "scratch/kaggle-nyc-prep/local-bounded-diagnostic"
# Polygons at 400x227, just inside the visible upper trim.
PAINT = {
    2508: [(1,1),(360,1),(299,101),(152,142),(2,65)],
    2509: [(1,1),(369,1),(269,94),(116,107),(1,21)],
    2531: [(84,1),(277,1),(296,84),(257,108),(215,97),(88,94),(65,72)],
    2532: [(1,1),(198,1),(193,85),(177,112),(124,99),(1,66)],
    2506: [(1,1),(353,1),(331,106),(175,127),(2,54)],
}
LAMP = np.array([.79475141,-1.57790164,1.4265558])


def build():
    fit = json.loads((ROOT/"scratch/nyc-ceiling-estimate-v2/estimate.json").read_text())
    view = json.loads((ROOT/"projects/nyc-verified-model/project.json").read_text())["splat_preview"]
    up = np.array(view["world_up"])
    up /= np.linalg.norm(up)
    axis = np.cross(up,[1,0,0])
    axis /= np.linalg.norm(axis)
    basis = np.array([axis,np.cross(up,axis)])
    height = fit["height"]
    fx,fy,cx,cy = np.asarray(fit["camera"])/2
    excluded = set((INPUT/"exclude.txt").read_text().splitlines())
    footprints, views = [], []
    for idx, polygon in PAINT.items():
        name = f"indoor_DSC{idx:05d}.JPG"
        if name in excluded:
            raise ValueError("Excluded development view")
        rot,t = map(np.array,fit["support_pose"][name])
        center = -rot.T@t
        uv = np.array(polygon)
        rays = np.column_stack(((uv-[cx,cy])/[fx,fy],np.ones(len(uv))))@rot
        if np.min(rays@up)<=0:
            raise ValueError("Invalid ceiling polygon")
        world = center + rays*((height-center@up)/(rays@up))[:,None]
        footprints.extend(world@basis.T)
        mask = Image.new("L",(400,227))
        ImageDraw.Draw(mask).polygon(polygon,fill=255)
        with Image.open(INPUT/"images"/name) as im:
            rgb = np.asarray(im.convert("RGB").resize((400,227),Image.Resampling.LANCZOS),float)
        views.append((rot,t,np.asarray(mask)>0,ndimage.gaussian_filter(rgb,(1,1,0))))
    footprint = np.asarray(footprints)
    step = np.ptp(footprint,axis=0).max()/77
    grid = np.mgrid[:81,:81].transpose(1,2,0)
    uv = footprint.min(axis=0)+(grid-1)*step
    world = uv@basis + height*up
    sums = np.zeros_like(world)
    weights = np.zeros(world.shape[:2])
    for rot,t,mask,rgb in views:
        cam = world@rot.T+t
        px = cam[...,:2]/np.maximum(cam[...,2:],1e-5)*[fx,fy]+[cx,cy]
        coords = np.moveaxis(px[...,::-1],-1,0)
        weight = np.minimum(12,ndimage.map_coordinates(ndimage.distance_transform_edt(mask),coords,order=1))*(cam[...,2]>0)
        for channel in range(3):
            sums[...,channel] += weight * ndimage.map_coordinates(rgb[...,channel],coords,order=1)
        weights += weight
    known = weights>0.1
    colors = sums/np.maximum(weights[...,None],.1)
    dist, nearest = ndimage.distance_transform_edt(~known,return_indices=True)
    colors = colors[tuple(nearest)]
    hull = ConvexHull(footprint)
    inside = np.all(uv@hull.equations[:,:2].T+hull.equations[:,2] <= 0,axis=-1)
    inside &= dist*step < .35
    fixture_distance = np.linalg.norm(uv-LAMP@basis.T,axis=-1)
    rim = np.clip((ndimage.distance_transform_edt(inside)-1.5)/7,0,1)
    alpha = rim**2*(3-2*rim)*np.clip((fixture_distance-.24)/.18,0,1)
    vertices = np.concatenate([world,colors/255,alpha[...,None]],axis=2)
    faces=[]
    for i,j in np.argwhere(inside[:-1,:-1]&inside[1:,:-1]&inside[:-1,1:]&inside[1:,1:]):
        a=int(i*81+j)
        faces.extend([a,a+81,a+82,a,a+82,a+1])
    used,indices = np.unique(faces,return_inverse=True)
    opening=np.array(view["center"])
    layer=dict(version=1,vertices=vertices.reshape(-1,7)[used].round(6).tolist(),faces=indices.tolist(),
               viewSegment=[(opening-[.18,0,0]).tolist(),(opening+[.18,0,0]).tolist()],viewRadius=.45)
    OUT.mkdir(exist_ok=True)
    (OUT/"ceiling-patch.json").write_text(json.dumps(layer,separators=(",",":")))
    print(len(used),"vertices;",len(faces)//3,"triangles;",round(inside.sum()*step**2,2),"square model units")
if __name__=="__main__":
    build()

