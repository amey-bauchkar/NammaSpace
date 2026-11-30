"""Capture identical development views of the old NYC preview and proposed entrance ceiling."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts/browser"))
from cdp import Chrome

out=ROOT/"scratch/nyc-ceiling-surface-v3"
view=json.loads((ROOT/"projects/nyc-verified-model/project.json").read_text())["splat_preview"]
old=json.loads((ROOT/"scratch/nyc-ceiling-estimate-v2/ceiling-patch.json").read_text())
new=json.loads((out/"ceiling-patch.json").read_text())
center=np.array(view['center'])
lamp=np.array([.79475141,-1.57790164,1.4265558])
target=np.array(view['estimated_ceiling']['target'])
metrics=[]
with Chrome(width=1320,height=800) as c:
    c.navigate("http://127.0.0.1:8780/viewer.html?splatProject=nyc-verified-model")
    c.wait_for("window.__nammaScene?.phase==='ready'",timeout=120)
    c.eval("""(async()=>{const {app}=window.__nammaScene; document.getElementById('hint').style.display='none';
      const {ceilingPatch}=await import('/js/ceilingPatch.js');
      window.layers=[%s,%s].map(data=>{const mesh=ceilingPatch(data,app.splat.matrix);mesh.visible=false;app.scene.add(mesh);return mesh});
    })()"""%(json.dumps(old),json.dumps(new)))
    for i,(delta,aim) in enumerate([(np.zeros(3),target),([.16,0,0],lamp),([-.16,.02,.04],lamp),([0,0,.1],center+np.array(view['world_up'])),([0,0,1.1],lamp)]):
        rect,lx,ly=c.eval("""(()=>{const {app,walker}=window.__nammaScene,cam=app.camera;
          const point=a=>cam.position.clone().fromArray(a).applyMatrix4(app.splat.matrix);
          walker.setPose(point(%s).toArray(),point(%s).toArray());cam.updateMatrixWorld(true);
          const r=app.canvas.getBoundingClientRect(), l=point(%s).project(cam);
          return [r.toJSON(),Math.round((1+l.x)*r.width/2),Math.round((1-l.y)*r.height/2)];
        })()"""%((center+delta).tolist(),np.asarray(aim).tolist(),lamp.tolist()))
        frames=[]
        for label,index in [('original',-1),('old',0),('new',1),('restored',-1)]:
            c.eval(f"layers.forEach((m,i)=>m.visible=i==={index})")
            c.pump(.7)
            path=out/f"view-{i}-{label}.png"
            c.screenshot(path)
            with Image.open(path) as im:
                frames.append(np.array(im.convert("RGB").crop(tuple(round(rect[k]) for k in ['left','top','right','bottom'])),dtype=int))
        before,oldframe,after,restored=frames
        region=np.ones(before.shape[:2],bool)
        region[:60,:380]=False
        diff=np.abs(before-after).max(axis=2)
        lampdelta=int(diff[ly-16:ly+17,lx-16:lx+17].max()) if 17<ly<len(diff)-17 and 17<lx<diff.shape[1]-17 else None
        row=dict(view=i,old_changed_percent=round(100*np.mean(np.abs(before-oldframe).max(axis=2)[region]>=10),2),
                 new_changed_percent=round(100*np.mean(diff[region]>=10),2),lamp_max=lampdelta,
                 restored_max=int(np.abs(before-restored)[region].max()))
        metrics.append(row)
        if i==0:
            canvas=Image.new('RGB',(1000,425),'#151515')
            for j,(pixels,title) in enumerate([(before,'Original'),(after,'Estimated entrance ceiling')]):
                im=Image.fromarray(pixels.astype('uint8')); im.thumbnail((500,395))
                canvas.paste(im,(j*500,26))
                ImageDraw.Draw(canvas).text((j*500+10,6),title,fill='white')
            canvas.save(out/'comparison.jpg',quality=94)
    assert not c.exceptions,c.exceptions
print(metrics)
(out/'checks.json').write_text(json.dumps(metrics,indent=2))

