"""Fill background-visible gaps near verified ceilings and test the result in Studio."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.parse import urlencode

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from cdp import Chrome


def render(browser, eye, target, color, path):
    rect,mat=browser.eval("""(()=>{const {app,walker}=window.__nammaScene,cam=app.camera;
      const point=a=>cam.position.clone().fromArray(a).applyMatrix4(app.splat.matrix);
      walker.setPose(point(%s).toArray(),point(%s).toArray());
      app.scene.background.setHex(%d);cam.updateMatrixWorld(true);
      return [app.canvas.getBoundingClientRect().toJSON(),
        cam.projectionMatrix.clone().multiply(cam.matrixWorldInverse).multiply(app.splat.matrix).toArray()];
    })()"""%(eye.tolist(),target.tolist(),color))
    browser.pump(.42)
    browser.screenshot(path)
    with Image.open(path) as shot:
        frame=np.array(shot.convert("RGB").crop(tuple(round(rect[k]) for k in ("left","top","right","bottom"))),int)
    return frame,np.array(mat).reshape(4,4)


def propose(browser,patch,stations,up,out):
    vertices=np.array(patch["vertices"])
    center=vertices[:,:3].mean(0)
    _,_,axes=np.linalg.svd(vertices[:,:3]-center,full_matrices=False)
    basis=axes[:2]
    uv=(vertices[:,:3]-center)@basis.T
    ceiling_height=np.median([(center-np.array(s["center"]))@up for s in stations])
    if ceiling_height<=0:return None
    reach=ceiling_height*1.6
    lo=uv.min(0)-reach
    hi=uv.max(0)+reach
    step=max((hi-lo).max()/105,ceiling_height*.035)
    grid=np.stack(np.meshgrid(*(np.arange(a,b,step) for a,b in zip(lo,hi)),indexing="ij"),axis=-1)
    tree=cKDTree(uv)
    dist,neighbors=tree.query(grid,k=min(8,len(vertices)))
    world=grid@basis+center
    votes=np.zeros(grid.shape[:2],int)
    for i,s in enumerate(stations):
        eye,target=map(np.array,(s["center"],s["target"]))
        right=np.cross(target-eye,up)
        right/=np.linalg.norm(right)
        for j,offset in enumerate([-.1,.1]):
            pos=eye+right*offset*ceiling_height
            base,mat=render(browser,pos,target,0x10151f,out/f"detect-{i}-{j}.png")
            light,_=render(browser,pos,target,0xffffff,out/f"probe-{i}-{j}.png")
            trans=(light-base).mean(axis=2)
            # Grow only translucent regions connected to genuinely empty background.
            void=ndimage.binary_propagation(trans>100,mask=trans>12)
            void=ndimage.binary_dilation(void,iterations=12)
            clip=np.concatenate((world,np.ones((*grid.shape[:2],1))),axis=-1)@mat
            pixel=(clip[...,:2]/np.maximum(clip[...,3:],1e-7)*[1,-1]+1)/2
            valid=(clip[...,3]>0)&np.all((pixel>.005)&(pixel<.995),axis=2)
            ray=world-pos
            valid&=(ray@up>.48*np.linalg.norm(ray,axis=2))
            x,y=(np.clip(pixel,0,.999999)*base.shape[1::-1]).astype(int).transpose(2,0,1)
            votes+=valid&void[y,x]
    inside=(votes>=2)&(dist[...,0]<reach)
    inside=ndimage.binary_dilation(inside,iterations=3)&(dist[...,0]<reach)
    quad=inside[:-1,:-1]&inside[1:,:-1]&inside[:-1,1:]&inside[1:,1:]
    if quad.sum()<6:return None
    ix,iy=np.where(quad)
    a=ix*grid.shape[1]+iy
    faces=np.stack((a,a+grid.shape[1],a+1,a+1,a+grid.shape[1],a+grid.shape[1]+1),axis=1)
    used,idx=np.unique(faces,return_inverse=True)
    if len(used)>8192:raise ValueError("Backing exceeds viewer vertex budget")
    weight=1/np.maximum(.08*ceiling_height,dist)**2
    rgb=(vertices[neighbors,3:6]*weight[...,None]).sum(axis=2)/weight.sum(axis=2)[...,None]
    alpha=np.clip((ndimage.distance_transform_edt(inside)-.7)/2,0,1)
    verts=np.concatenate((world,rgb,alpha[...,None]),axis=2).reshape(-1,7)
    return dict(version=1,vertices=verts[used].round(6).tolist(),faces=idx.flatten().tolist(),
                viewSegment=patch["viewSegment"],viewRadius=patch["viewRadius"])


def run(args):
    original=args.project.read_bytes()
    project=json.loads(original)
    view=project["splat_preview"]
    selected=view.get("estimated_ceiling",{})
    folder=args.project.parent/"published"/view["run_id"]
    data=(args.package or folder/f"ceiling-{selected['sha256']}.json").read_bytes()
    if not args.package and hashlib.sha256(data).hexdigest()!=selected["sha256"]:raise ValueError("Invalid selected asset")
    pkg=json.loads(data)
    if pkg["version"]!=2:raise ValueError("A verified automatic ceiling package is required")
    url=args.studio.rstrip("/")+"/viewer.html?"+urlencode(dict(splatProject=project["project_id"]))
    args.output.mkdir(parents=True,exist_ok=True)
    checks=[]
    backings=[]
    with Chrome(width=1320,height=800) as c:
        c.navigate(url)
        c.wait_for("window.__nammaScene?.phase==='ready'",timeout=120)
        c.eval("""(async()=>{const {app}=window.__nammaScene;
          const {ceilingPatch}=await import('/js/ceilingPatch.js');app.scene.add(ceilingPatch(%s,app.splat.matrix));})()""" %
          json.dumps({k:v for k,v in pkg.items() if k!="backings"}))
        c.eval("""(async()=>{for(const e of document.querySelectorAll('#hint,#toast,#stage>*:not(canvas)'))
            if(!e.querySelector('canvas'))e.style.visibility='hidden';
          window.createBacking=async data=>{const {app}=window.__nammaScene;
            const {ceilingPatch}=await import('/js/ceilingPatch.js');
            const m=ceilingPatch(data,app.splat.matrix);m.renderOrder=-10;app.scene.add(m);window.extra=m;
          };
        })()""")
        for n,patch in enumerate(pkg["patches"]):
            out=args.output/f"region-{n+1}"
            out.mkdir(exist_ok=True)
            stations=pkg["stations"][2*n:2*n+2]
            up=np.array(view["world_up"])
            backing=propose(c,patch,stations,up,out)
            if not backing:continue
            c.eval("createBacking(%s)"%json.dumps(backing))
            results=[]
            for i,s in enumerate(stations):
                eye,target=map(np.array,(s["center"],s["target"]))
                right=np.cross(target-eye,up)
                right/=np.linalg.norm(right)
                for j,side in enumerate([0,.045]):
                    pos=eye+right*side*max(.1,(target-eye)@up)
                    c.eval("extra.visible=false")
                    base,_=render(c,pos,target,0x10151f,out/f"before-{i}-{j}.png")
                    probe,_=render(c,pos,target,0xffffff,out/f"validation-probe-{i}-{j}.png")
                    c.eval("extra.visible=true")
                    after,_=render(c,pos,target,0x10151f,out/f"after-{i}-{j}.png")
                    trans=(probe-base).mean(axis=2)
                    holes=trans>100
                    opaque=trans<1
                    changed=abs(after-base).max(axis=2)
                    clear=trans>200
                    results.append(dict(view=i,side=side,holes=int(holes.sum()),clear=int(clear.sum()),
                                        clear_filled=int((clear&((after-base).mean(axis=2)>35)).sum()),
                                        filled=int((holes&(changed>20)).sum()),
                                        brightened=int((holes&((after-base).mean(axis=2)>35)).sum()),
                                        opaque_leak=int((opaque&(changed>8)).sum())))
            c.eval("window.__nammaScene.app.scene.remove(extra);extra.geometry.dispose();extra.material.dispose()")
            eligible=[r for r in results if r["holes"]>=200]
            passed=bool(eligible) and all(r["opaque_leak"]<=5 for r in results) and all(r["brightened"]>.65*r["holes"] for r in eligible)
            checks.append(dict(region=n+1,passed=passed,views=results))
            if passed:backings.append(backing)
        if c.exceptions:raise RuntimeError(c.exceptions)
    (args.output/"checks.json").write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks))
    if not backings:return
    pkg["backings"]=backings
    data=json.dumps(pkg,separators=(",",":")).encode()
    sha=hashlib.sha256(data).hexdigest()
    (args.output/"candidate.json").write_bytes(data)
    if args.install:
        if args.project.read_bytes()!=original:raise ValueError("Active project changed during review")
        (folder/f"ceiling-{sha}.json").write_bytes(data)
        selected["sha256"]=sha
        with tempfile.NamedTemporaryFile(dir=args.project.parent,delete=False) as stream:
            stream.write((json.dumps(project,indent=2,ensure_ascii=False)+"\n").encode())
        os.replace(stream.name,args.project)
        print("Installed",sha)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--studio",default="http://127.0.0.1:8780")
    p.add_argument("--package",type=Path)
    p.add_argument("--install",action="store_true")
    run(p.parse_args())
