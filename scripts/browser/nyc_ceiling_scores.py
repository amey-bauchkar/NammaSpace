"""Check entrance renders against the development photo via the fitted ceiling plane."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[2]
out = ROOT/"scratch/nyc-ceiling-estimate-v2"
report = json.loads((out/"estimate.json").read_text())
layer = json.loads((out/"ceiling-patch.json").read_text())
project = json.loads((ROOT/"projects/nyc-verified-model/project.json").read_text())["splat_preview"]
up = np.array(project["world_up"])
up /= np.linalg.norm(up)
rotation, translation = map(np.array, report["support_pose"][report["source"]])
centre = -rotation.T@translation
y,x = np.mgrid[24:75,15:92]
fx,fy,cx,cy = report["camera"]
rays = np.stack([(x-cx)/fx,(y-cy)/fy,np.ones_like(x)],axis=-1)@rotation
xyz = centre + rays*((report["height"]-centre@up)/(rays@up))[:,:,None]
mask = np.hypot((x-53)/38,(y-49)/25)<.75
with Image.open(ROOT/"scratch/kaggle-nyc-prep/local-bounded-diagnostic/images"/report["source"]) as image:
    ref = np.array(image.convert("RGB").resize((800,455),Image.Resampling.LANCZOS),float)[y,x]
results = []
for i in range(3):
    folder = out/"overlay"
    camera = json.loads((folder/f"opening-{i}.json").read_text())
    rect = camera["rect"]
    mat = np.array(camera["matrix"]).reshape((4,4)).T
    def project_pixels(world):
        clip = world@mat[:,:3].T+mat[:,3]
        assert np.all(clip[...,3]>0)
        ndc = clip[...,:2]/clip[...,3,None]
        return np.rint([rect["x"],rect["y"]]+(ndc*[1,-1]+1)*[rect["width"]/2,rect["height"]/2]).astype(int)
    u,v = project_pixels(xyz).transpose(2,0,1)
    def frame(label):
        return np.array(Image.open(folder/f"opening-{i}-{label}.png").convert("RGB"),dtype=int)
    before,after = frame("before"),frame("estimate")
    pixels = project_pixels(np.array(layer["vertices"])[:,:3])
    hull = pixels[ConvexHull(pixels).vertices]
    coverage = Image.new("1",(before.shape[1],before.shape[0]))
    ImageDraw.Draw(coverage).polygon([tuple(p) for p in hull.tolist()],fill=1)
    canvas = np.zeros(before.shape[:2],dtype=bool)
    canvas[int(rect["top"])+2:int(rect["bottom"])-2,int(rect["left"])+2:int(rect["right"])-2] = True
    # Exclude the live FPS counter from pixel comparisons.
    canvas[:int(rect["top"])+65,:375] = False
    outside = canvas & ~binary_dilation(np.asarray(coverage),iterations=3)
    diff = abs(after-before)
    lx,ly = project_pixels(np.array([.79475141,-1.57790164,1.4265558]))
    before_error = float(abs(before[v,u]-ref)[mask].mean())
    after_error = float(abs(after[v,u]-ref)[mask].mean())
    lamp_delta = int(diff[ly-22:ly+23,lx-22:lx+23].max())
    outside_max = int(diff[outside].max())
    rollback_max = int(abs(before-frame("restored"))[canvas].max())
    assert after_error < before_error and lamp_delta <= 2 and outside_max <= 2 and rollback_max <= 2
    results.append(dict(view=i,before=before_error,after=after_error,lamp_max=lamp_delta,outside_max=outside_max,rollback_max=rollback_max))
    if i==0:
        margin=46
        box=(max(0,pixels[:,0].min()-margin),max(int(rect["top"]),pixels[:,1].min()-margin),
             pixels[:,0].max()+margin,pixels[:,1].max()+margin)
        panels=[Image.fromarray(f.astype("uint8")).crop(box) for f in (before,after)]
        w,h=panels[0].size
        sheet=Image.new("RGB",(2*w,h+24))
        for j,(panel,label) in enumerate(zip(panels,["Original","Estimated ceiling"])):
            sheet.paste(panel,(j*w,0))
            ImageDraw.Draw(sheet).text((j*w+6,h+4),label,fill="white")
        sheet.save(out/"comparison.png")
print(results)
(out/"overlay/entrance-checks.json").write_text(json.dumps(results,indent=2))



