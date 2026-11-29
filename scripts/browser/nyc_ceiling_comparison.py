"""Render private ceiling SPZ candidate at three calibrated NYC development viewpoints."""
import base64
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from cdp import Chrome

REPO = Path(__file__).resolve().parents[2]
OUT = REPO/"scratch/nyc-ceiling-estimate-v2"
PHOTOS = REPO/"scratch/kaggle-nyc-prep/local-bounded-diagnostic/images"
project = json.loads((REPO/"projects/nyc-verified-model/project.json").read_text())
report = json.loads((OUT/"estimate.json").read_text())
fx,fy,cx,cy = report["camera"]
overlay = "--overlay" in sys.argv
asset = base64.b64encode((OUT/"candidate.spz").read_bytes()).decode()
results = []
with Chrome(width=1320,height=800) as browser:
    browser.navigate("http://127.0.0.1:8780/viewer.html?splatProject=nyc-verified-model")
    browser.wait_for("window.__nammaScene?.phase==='ready'",timeout=120)
    browser.eval("""(async()=>{
      const {app,walker}=window.__nammaScene;
      walker.update=()=>{};
      const {SplatMesh}=await import('/vendor/spark/spark.module.js');
      const layer=new SplatMesh({fileBytes:Uint8Array.from(atob('%s'), c=>c.charCodeAt(0)), fileName:'candidate.spz'});
      await layer.initialized;layer.matrixAutoUpdate=false;layer.matrix.copy(app.splat.matrix);
      layer.visible=false;app.scene.add(layer);window.testCeiling=layer;
      for(const id of ['hud','hint']) {const el=document.getElementById(id);if(el)el.style.display='none'}
    })()""" % asset)
    if overlay:
        browser.eval('''(async()=>{const {app}=window.__nammaScene;
          const {ceilingPatch}=await import('/js/ceilingPatch.js');
          const mesh=ceilingPatch(%s,app.splat.matrix);mesh.visible=false;
          app.scene.add(mesh);window.testCeiling=mesh;})()''' % (OUT/'ceiling-patch.json').read_text())
        OUT = OUT/'overlay'
        OUT.mkdir(exist_ok=True)
    for name in ['indoor_DSC02508.JPG','indoor_DSC02506.JPG','indoor_DSC02531.JPG','indoor_DSC02532.JPG']:
        R,t=map(np.array,report['support_pose'][name])
        centre=-R.T@t
        rect=browser.eval("""(()=>{
          const {app}=window.__nammaScene,c=app.camera,m=app.splat.matrix;
          const v=a=>c.position.clone().fromArray(a).applyMatrix4(m);
          c.position.copy(v(%s));c.up.copy(v(%s).sub(c.position).normalize());
          c.lookAt(v(%s));c.fov=%s;c.updateProjectionMatrix();c.updateMatrixWorld(true);
          return app.canvas.getBoundingClientRect().toJSON();
        })()"""%(centre.tolist(),(centre-R[1]).tolist(),(centre+R[2]).tolist(),np.degrees(2*np.arctan(350/fy))))
        captures=[]
        for label,enabled in [('before',False),('estimate',True),('restored',False)]:
            browser.eval(f"window.testCeiling.visible={json.dumps(enabled)}")
            browser.pump(1.0)
            file=OUT/f"{name[:-4]}-{label}.png"
            browser.screenshot(file)
            with Image.open(file) as im:
                captures.append(np.array(im.convert('RGB'),dtype=float))
        before,after,restored=captures
        def measure(point):
            q=R@point+t
            u,v=q[:2]/q[2]*[fx,fy]+[cx,cy]
            x=round(rect['x']+rect['width']/2+(u-cx)*rect['height']/700)
            y=round(rect['y']+rect['height']/2+(v-cy)*rect['height']/700)
            if not (rect['x']+15<x<rect['right']-15 and rect['y']+15<y<rect['bottom']-15):
                raise ValueError(f"point outside viewport at {name}: {x},{y}")
            return u,v,x,y
        with Image.open(PHOTOS/name) as im:
            photo=np.array(im.convert('RGB').resize((800,455),Image.Resampling.LANCZOS),dtype=float)
        u,v,x,y=measure(np.array(report['target_xyz']))
        # Sample a small projected square at the patch centre in matching source/image coordinates.
        xx,yy=np.meshgrid(np.arange(x-9,x+10),np.arange(y-9,y+10))
        px=np.rint(u+(xx-x)*700/rect['height']).astype(int)
        py=np.rint(v+(yy-y)*700/rect['height']).astype(int)
        source=photo[py,px]
        _,_,lx,ly=measure(np.array([.79475141,-1.57790164,1.4265558]))
        lamp=np.s_[ly-15:ly+16,lx-15:lx+16]
        results.append(dict(name=name, before_mae=float(abs(before[yy,xx]-source).mean()),
                            after_mae=float(abs(after[yy,xx]-source).mean()),
                            patch_change=float(abs(before[yy,xx]-after[yy,xx]).mean()),
                            lamp_max_change=float(abs(before[lamp]-after[lamp]).max()),
                            rollback_max=float(abs(before[yy,xx]-restored[yy,xx]).max()),xy=[x,y]))
    # Inspect the area from the walkthrough entrance, away from the registered camera path.
    target = np.array(report['target_xyz'])
    opening = np.array(project['splat_preview']['center'])
    lamp = np.array([.79475141,-1.57790164,1.4265558])
    for index,offset in enumerate([[0,0,0], [.12,0,0], [-.12,0,0]]):
        c = opening + offset
        data = browser.eval("""(()=>{
          const {app,walker}=window.__nammaScene, cam=app.camera, mat=app.splat.matrix;
          const v=a=>cam.position.clone().fromArray(a).applyMatrix4(mat);
          cam.up.set(0,1,0);walker.setPose(v(%s).toArray(),v(%s).toArray());
          cam.fov=85;cam.updateProjectionMatrix();cam.updateMatrixWorld(true);
          const m=cam.projectionMatrix.clone().multiply(cam.matrixWorldInverse).multiply(mat);
          return {matrix:m.toArray(),rect:app.canvas.getBoundingClientRect().toJSON()};
        })()"""%(c.tolist(),((lamp+target)/2).tolist()))
        (OUT/f'opening-{index}.json').write_text(json.dumps(data))
        for label,enabled in [('before',False),('estimate',True),('restored',False)]:
            browser.eval(f"window.testCeiling.visible={json.dumps(enabled)}")
            browser.pump(1)
            browser.screenshot(OUT/f'opening-{index}-{label}.png')
    print(results,flush=True)
    if browser.exceptions:
        raise RuntimeError(browser.exceptions)
(OUT/'browser-comparison.json').write_text(json.dumps(results,indent=2))





