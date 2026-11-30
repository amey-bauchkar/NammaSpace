"""Score automatic surface candidates in Studio against separate oblique development photos."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cdp import Chrome


def walking_view(c, region, view, opposite, layer, scale, folder, images, inventory, inv):
    """Compare a sideways step with ceiling pixels reprojected from a separate photo."""
    center=np.asarray(view["center"])
    baseline=np.asarray(opposite["center"])-center
    eye=center+baseline*min(.12,.15*scale/max(np.linalg.norm(baseline),1e-8))
    rect,matrix=c.eval("""(()=>{const {app:a,walker}=window.__nammaScene, cam=a.camera;
      const v=x=>cam.position.clone().fromArray(x).applyMatrix4(a.splat.matrix);
      cam.up.set(0,1,0);walker.setPose(v(%s).toArray(),v(%s).toArray());cam.fov=70;
      cam.updateProjectionMatrix();cam.updateMatrixWorld(true);
      return [a.canvas.getBoundingClientRect().toJSON(),
        cam.projectionMatrix.clone().multiply(cam.matrixWorldInverse).multiply(a.splat.matrix).toArray()];})()"""%(
        eye.tolist(),region["target"]))
    frames=[]
    for label,on in [("original",False),("estimate",True)]:
        c.eval("reviewLayers.forEach(m=>m.visible="+json.dumps(on)+")")
        c.pump(.45)
        path=folder/f"walk-{region['id']}-{Path(view['name']).stem}-{label}.png"
        c.screenshot(path)
        with Image.open(path) as shot:
            frames.append(np.asarray(shot.convert("RGB").crop(tuple(round(rect[k]) for k in
                ["left","top","right","bottom"])),int))
    before,after=frames
    h,w=before.shape[:2]
    verts=np.array(layer["vertices"])[:,:3]
    tris=verts[np.asarray(layer["faces"]).reshape(-1,3)]
    # Multiple interior samples per face avoid scoring only the feathered edges.
    samples=np.concatenate([a*tris[:,0]+b*tris[:,1]+(1-a-b)*tris[:,2]
        for a,b in [(1/3,1/3),(.6,.2),(.2,.6),(.2,.2)]])
    cam=(samples-center)@np.array(view["rotation"]).T
    k=np.array(view["k"])
    uv=cam[:,:2]/np.maximum(cam[:,2:],1e-8)*k[:2]+k[2:]
    clip=np.c_[samples,np.ones(len(samples))]@np.array(matrix).reshape(4,4)
    pos=(clip[:,:2]/np.maximum(clip[:,3:],1e-8)*[1,-1]+1)/2
    valid=(clip[:,3]>0)&(cam[:,2]>0)&np.all((uv>.01)&(uv<.99)&(pos>.01)&(pos<.99),axis=1)
    with np.load(inventory.parent/inv["photos"][view["name"]]) as seg:
        classes=seg["classes"]
    x,y=(uv[valid]*classes.shape[::-1]).astype(int).T
    keep=classes[y,x]==inv["classes"]["ceiling"]
    refuv=uv[valid][keep]
    with Image.open(images/view["name"]) as im:
        thumb=np.array(im.convert("RGB").resize((800,455),Image.Resampling.LANCZOS),int)
    x,y=(refuv*[800,455]).astype(int).T
    refs=thumb[y,x]
    x,y=(pos[valid][keep]*[w,h]).astype(int).T
    mae=lambda im:float(abs(im[y,x]-refs).mean()) if len(x) else None
    changed=float((abs(after-before).max(axis=2)>=8).mean()*100)
    return dict(eye=eye.tolist(),samples=len(x),before=mae(before),after=mae(after),changed_percent=changed)


def review(args):
    data=json.loads((args.output/"report.json").read_text())
    candidates=json.loads((args.output/"candidates.json").read_text())
    inv=json.loads(args.inventory.read_text())
    rows=[]
    sheets=[]
    selected=set(args.combined) if args.combined else None
    folder=args.output/"combined" if selected else args.output
    folder.mkdir(exist_ok=True)
    with Chrome(width=1120,height=720) as c:
        c.navigate(args.url)
        c.wait_for("window.__nammaScene?.phase==='ready'",timeout=180)
        c.eval("""(async()=>{const s=window.__nammaScene;s.walker.update=()=>{};
          const {ceilingPatch}=await import('/js/ceilingPatch.js');
          window.makeLayer=(data)=>{const obj=ceilingPatch(data,s.app.splat.matrix);s.app.scene.add(obj);return obj};
          for(const e of document.querySelectorAll('#hint,#toast,#stage>*:not(canvas)')) {
            if(!e.querySelector('canvas')) e.style.visibility='hidden';
          }
        })()""")
        for region in data["regions"]:
            if region["status"]!="candidate" or (selected and region["layer"] not in selected):
                continue
            models=[candidates[i] for i in sorted(selected)] if selected else [candidates[region["layer"]]]
            c.eval("window.reviewLayers=(%s).map(makeLayer); true"%json.dumps(models))
            scores=[]
            for view in region["review"]:
                r=np.array(view["rotation"])
                center=np.array(view["center"])
                rect=c.eval("""(()=>{const a=window.__nammaScene.app, cam=a.camera;
                  const v=x=>cam.position.clone().fromArray(x).applyMatrix4(a.splat.matrix);
                  cam.position.copy(v(%s));cam.up.copy(v(%s).sub(cam.position).normalize());
                  cam.lookAt(v(%s));cam.updateMatrixWorld(true);cam.updateProjectionMatrix();
                  const [fx,fy,cx,cy]=%s,e=cam.projectionMatrix.elements;
                  e[0]=2*fx;e[5]=2*fy;e[8]=1-2*cx;e[9]=2*cy-1;
                  cam.projectionMatrixInverse.copy(cam.projectionMatrix).invert();
                  return a.canvas.getBoundingClientRect().toJSON()})()"""%(
                    center.tolist(),(center-r[1]).tolist(),(center+r[2]).tolist(),view["k"]))
                frames=[]
                for label,on in [("original",False),("estimate",True),("restored",False)]:
                    c.eval("reviewLayers.forEach(m=>m.visible="+json.dumps(on)+")")
                    c.pump(.45)
                    path=folder/f"angle-{region['id']}-{Path(view['name']).stem}-{label}.png"
                    c.screenshot(path)
                    with Image.open(path) as shot:
                        frames.append(np.asarray(shot.convert("RGB").crop(tuple(round(rect[k]) for k in
                            ["left","top","right","bottom"])),int))
                before,after,restored=frames
                size=before.shape[1::-1]
                with Image.open(args.images/view["name"]) as photo:
                    ref=np.asarray(photo.convert("RGB").resize(size,Image.Resampling.LANCZOS),int)
                with np.load(args.inventory.parent/inv["photos"][view["name"]]) as info:
                    labels=np.asarray(Image.fromarray(info["classes"]).resize(size,Image.Resampling.NEAREST))
                ceiling=labels==inv["classes"]["ceiling"]
                change=abs(after-before).max(axis=2)>=8
                layer=candidates[region["layer"]]
                xyz=np.array(layer["vertices"])[:,:3]
                cam=(xyz-center)@r.T
                k=np.array(view["k"])
                uv=(cam[:,:2]/np.maximum(cam[:,2:],1e-5)*k[:2]+k[2:])*size
                support=Image.new("1",size)
                draw=ImageDraw.Draw(support)
                for tri in np.array(layer["faces"]).reshape(-1,3):
                    if min(cam[tri,2])>0:
                        draw.polygon([tuple(p) for p in uv[tri].tolist()],fill=1)
                mask=ceiling&np.asarray(support)
                leak=int((change&~ceiling).sum())
                error=lambda arr: float(np.abs(arr[mask]-ref[mask]).mean()) if mask.any() else None
                old,new=error(before),error(after)
                rollback=float(np.percentile(abs(before-restored),99.9))
                ok=mask.sum()>=60 and leak<=max(3,.01*(change&ceiling).sum()) and new<=old+.25 and rollback<=2
                scores.append(dict(name=view["name"],pitch=view["pitch"],pixels=int(mask.sum()),outside=leak,
                                   changed=int((change&ceiling).sum()),before=old,after=new,rollback=rollback,passed=bool(ok)))
                if len(sheets)<120:
                    panels=[]
                    for arr in [ref,before,after]:
                        im=Image.fromarray(arr.astype("uint8"))
                        im.thumbnail((230,155))
                        panels.append(im)
                    sheets.append((f"Region {region['id']} | {view['name']} | pitch {view['pitch']:.0f} degrees",panels))
            passed=all(s["passed"] for s in scores) and any(
                s["changed"]>=60 and s["after"]+.5<s["before"] for s in scores)
            walking=[]
            if passed:
                for j,v in enumerate(region["review"]):
                    walking.append(walking_view(c,region,v,region["review"][1-j],layer,data["scale"],
                                                folder,args.images,args.inventory,inv))
                passed=all(s["samples"]>=20 and s["after"]<=s["before"]+1 for s in walking) and any(
                    s["changed_percent"]>=.5 and s["after"]+.5<s["before"] for s in walking)
            c.eval("reviewLayers.forEach(m=>{window.__nammaScene.app.scene.remove(m);m.geometry.dispose();m.material.dispose()})")
            rows.append(dict(id=region["id"],layer=region["layer"],angle=region["angle"],
                             passed=passed,views=scores,walking=walking))
        if c.exceptions:
            raise RuntimeError(c.exceptions)
    (folder/"angle-review.json").write_text(json.dumps(rows,indent=2))
    for start in range(0,len(sheets),10):
        items=sheets[start:start+10]
        sheet=Image.new("RGB",(690,180*len(items)),"#202020")
        draw=ImageDraw.Draw(sheet)
        for i,(label,panels) in enumerate(items):
            draw.text((5,i*180+2),label+"   Photo / Original / Estimate")
            for j,im in enumerate(panels):
                sheet.paste(im,(230*j,180*i+21))
        sheet.save(folder/f"angles-{start//10+1}.jpg",quality=90)
    print("Reviewed",len(rows),"candidates;",sum(r["passed"] for r in rows),"passed both angles")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["output","inventory","images"]:
        p.add_argument(arg,type=Path)
    p.add_argument("--url",required=True)
    p.add_argument("--combined",nargs="+",type=int)
    review(p.parse_args())
