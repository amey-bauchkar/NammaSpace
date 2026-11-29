"""Discover multiple near-horizontal ceilings from semantic agreement and registered tracks."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from colmap_training_views import training_views


def planes(points, scale):
    """Fit multiple mostly horizontal surfaces and split distant islands on each plane."""
    rng = np.random.default_rng(27)
    pending = points.copy()
    while len(pending)>=18:
        best = np.zeros(len(pending),bool)
        for _ in range(360):
            sample = pending[rng.choice(len(pending),3,replace=False)]
            normal = np.cross(sample[1]-sample[0],sample[2]-sample[0])
            if abs(normal[2]) < .96*np.linalg.norm(normal) or abs(normal[2])<1e-10:
                continue
            residual = (pending-sample[0])@(normal/normal[2])
            mask = abs(residual)<.045*scale
            if mask.sum()>best.sum():
                best=mask
        if best.sum()<18:
            break
        cloud,pending=pending[best],pending[~best]
        xy=cloud[:,:2]
        tree=cKDTree(xy)
        unseen=set(range(len(xy)))
        while unseen:
            stack=[unseen.pop()]
            group=[]
            while stack:
                i=stack.pop()
                group.append(i)
                neighbors=unseen.intersection(tree.query_ball_point(xy[i],.72*scale))
                unseen.difference_update(neighbors)
                stack.extend(neighbors)
            if len(group)<14:
                continue
            patch=cloud[group]
            design=np.c_[patch[:,:2],np.ones(len(group))]
            coef=np.linalg.lstsq(design,patch[:,2],rcond=None)[0]
            if np.linalg.norm(coef[:2])<.29 and np.linalg.svd(patch[:,:2]-patch[:,:2].mean(axis=0),compute_uv=False)[1]>.20*scale:
                yield patch,coef


def triangulate_rims(views, up, scale):
    """Search for ceiling heights at which independent ceiling-wall boundaries coincide."""
    fit=[v for v in views if not v["review"]]
    output=[]
    for v in fit:
        v["rim_dist"]=ndimage.distance_transform_edt(~v["rim"])
    for v in fit:
        pixels=np.argwhere(v["rim"])
        if len(pixels)<10:
            continue
        uv=(pixels[::max(1,len(pixels)//64)][:,::-1]+.5)/v["paint"].shape[::-1]
        rays=np.c_[(uv-v["k"][2:])/v["k"][:2],np.ones(len(uv))]@v["R"]
        rays=rays[(rays@up)>.17*np.linalg.norm(rays,axis=1)]
        if len(rays)<8:
            continue
        offsets=np.linspace(.38,2.25,48)*scale
        xyz=v["C"]+offsets[:,None,None]*rays[None,:,:]/(rays@up)[None,:,None]
        scores=np.zeros(xyz.shape[:2])
        support=np.zeros_like(scores)
        chosen=[]
        for other in sorted(fit,key=lambda w:np.linalg.norm(w["C"]-v["C"])):
            distance=np.linalg.norm(other["C"]-v["C"])
            if not .18*scale<distance<3.8*scale or any(np.linalg.norm(other["C"]-c)<.14*scale for c in chosen):
                continue
            cam=xyz@other["R"].T+other["t"]
            pos=cam[...,:2]/np.maximum(cam[...,2:],1e-6)*other["k"][:2]+other["k"][2:]
            visible=(cam[...,2]>0)&np.all((pos>.025)&(pos<.975),axis=2)
            if visible.sum()<20:
                continue
            h,w=other["paint"].shape
            x,y=np.clip((pos*[w,h]).astype(int),0,[w-1,h-1]).transpose(2,0,1)
            error=other["rim_dist"][y,x]
            scores+=np.exp(-.5*(error/2.)**2)*visible
            support+=visible&(error<=3)
            chosen.append(other["C"])
            if len(chosen)>=16:
                break
        # Every returned boundary sample must be explained in at least two other cameras.
        mean=np.mean(scores,axis=1)
        peak=int(mean.argmax())
        if peak in (0,len(offsets)-1) or mean[peak]<.65 or mean[peak]<1.25*np.median(mean):
            continue
        points=xyz[peak,support[peak]>=2]
        if len(points)>=6:
            output.extend(points)
            v["rim_height"]=float(points.mean(axis=0)@up)
    return np.asarray(output).reshape(-1,3)


def painted_planes(views,frame,scale):
    """Grow a room hypothesis from overlapping semantic footprints at corroborated heights."""
    proposals=[]
    for v in views:
        if "rim_height" not in v:
            continue
        y,x=np.where(v["paint"])
        if len(x)<350:
            continue
        h,w=v["paint"].shape
        uv=np.c_[(x[::8]+.5)/w,(y[::8]+.5)/h]
        rays=np.c_[(uv-v["k"][2:])/v["k"][:2],np.ones(len(uv))]@v["R"]
        rays=rays[(rays@frame[2])>.30*np.linalg.norm(rays,axis=1)]
        if len(rays)<20:
            continue
        xyz=v["C"]+rays*((v["rim_height"]-v["C"]@frame[2])/(rays@frame[2]))[:,None]
        proposals.append((len(x),v["rim_height"],xyz@frame.T,v))
    taken=set()
    for _,height,seed,v in sorted(proposals,key=lambda p:-p[0]):
        if v["name"] in taken:
            continue
        tree=cKDTree(seed[:,:2])
        group=[p for p in proposals if abs(p[1]-height)<.14*scale and
               np.mean(tree.query(p[2][:,:2])[0]<.35*scale)>.24]
        if len(group)<2:
            continue
        taken.update(p[3]["name"] for p in group)
        used={p[3]["name"] for p in group}
        yield np.vstack([p[2] for p in group]),np.array([0,0,np.median([p[1] for p in group])]),used


def main(args):
    inv=json.loads(args.inventory.read_text())
    cameras={}
    for line in args.cameras.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            idx,model,*rest=line.split()
            if model!="PINHOLE":
                raise ValueError("Expected undistorted PINHOLE calibration")
            cameras[int(idx)]=np.array(rest,float)
    up=np.array(args.up,float)
    if not np.all(np.isfinite(up)) or np.linalg.norm(up)<1e-8:
        raise ValueError("Invalid world up")
    up/=np.linalg.norm(up)
    a=np.cross(up,np.eye(3)[np.argmin(abs(up))])
    a/=np.linalg.norm(a)
    frame=np.array([a,np.cross(up,a),up])
    pts=np.loadtxt(args.points,usecols=(0,1,2,3))
    pts=pts[pts[:,0].argsort()]
    votes=np.zeros(len(pts),int)
    seen=np.zeros_like(votes)
    views=[]
    # Reserve a full group from each three nearby filename groups. Successive frames
    # of a burst stay together; review coverage spans the entire capture route.
    split={n for i,n in enumerate(sorted(inv["photos"])) if (i//3)%3==2}
    fixture_ids=[v for k,v in inv["classes"].items() if k in ("light","lamp","fan","chandelier","air conditioner")]
    for name,cid,R,t,obs in training_views(args.poses,inv["photos"]):
        w,h,fx,fy,cx,cy=cameras[cid]
        with np.load(args.inventory.parent/inv["photos"][name]) as mask:
            margin=mask["margin"].astype(float)
            rgb=mask["rgb"]
            classes=mask["classes"]
            blocked=ndimage.binary_dilation(np.isin(classes,fixture_ids),iterations=2)
            rim=(classes==inv["classes"]["ceiling"])&ndimage.binary_dilation(classes==inv["classes"]["wall"],iterations=2)
            rim[:3]=rim[-3:]=False
            rim[:,:3]=rim[:,-3:]=False
        hh,ww=margin.shape
        center=-R.T@t
        # Excluded review cameras never vote on planes, color or coverage.
        if name not in split:
            ids=np.searchsorted(pts[:,0],obs["id"])
            matched=(ids<len(pts))&(pts[np.minimum(ids,len(pts)-1),0]==obs["id"])
            ids,obs=ids[matched],obs[matched]
            u,v=np.clip((obs["xy"]/[w,h]*[ww,hh]).astype(int),0,[ww-1,hh-1]).T
            seen[ids]+=1
            votes[ids]+=(margin[v,u]>.7)&~blocked[v,u]&((pts[ids,1:]-center)@up>0)
        if np.sum(margin>.7)>15:
            views.append(dict(name=name,R=R,t=t,C=center,k=np.array([fx/w,fy/h,cx/w,cy/h]),rgb=rgb,
                              paint=(margin>.7)&~blocked,blocked=blocked,rim=rim,review=name in split))
    good=(votes>=2)&(votes>=.55*seen)
    cloud=pts[good,1:]@frame.T
    if not views:
        args.output.mkdir(exist_ok=True,parents=True)
        (args.output/"candidates.json").write_text("[]")
        (args.output/"report.json").write_text(json.dumps(dict(cameras=len(inv["photos"]),regions=[],reason="No semantic ceiling views")))
        return
    scale=(np.median(cloud[:,2]) if len(cloud) else np.percentile(pts[seen>0,1:]@up,95))-np.median([v["C"]@up for v in views if not v["review"]])
    if scale<=0:
        raise ValueError("No ceiling above capture path")
    reports=[]
    layers=[]
    rims=triangulate_rims(views,up,scale)
    cloud=np.vstack([cloud,rims@frame.T])
    proposals=[(p,c,None) for p,c in planes(cloud,scale)]
    proposals.extend(painted_planes(views,frame,scale))
    for patch,coef,source_group in proposals:
        lo,hi=patch[:,:2].min(0)-.8*scale,patch[:,:2].max(0)+.8*scale
        step=max(scale*.12,max(hi-lo)/62)
        xy=np.stack(np.meshgrid(np.arange(lo[0],hi[0],step),np.arange(lo[1],hi[1],step),indexing="ij"),axis=-1)
        shape=xy.shape[:2]
        xy=xy.reshape(-1,2)
        world=np.c_[xy,xy@coef[:2]+coef[2]]@frame
        near=cKDTree(patch[:,:2]).query(xy)[0]<.92*scale
        colors=[]
        samples=[]
        for v in views:
            if source_group and not v["review"] and v["name"] not in source_group:
                continue
            cam=world@v["R"].T+v["t"]
            f=v["k"]
            uv=cam[:,:2]/np.maximum(cam[:,2:],1e-5)*f[:2]+f[2:]
            dist=np.linalg.norm(world-v["C"],axis=1)
            valid=(cam[:,2]>0)&(dist<4.8*scale)&((world-v["C"])@up>.22*dist)&near&np.all((uv>.01)&(uv<.99),axis=1)
            if valid.sum()<8:
                continue
            h,w=v["paint"].shape
            u,y=np.clip((uv*[w,h]).astype(int),0,[w-1,h-1]).T
            paint=valid&v["paint"][y,u]
            samples.append((v,paint,valid&v["blocked"][y,u],valid))
            if not v["review"] and paint.any():
                colors.append(np.where(paint[:,None],v["rgb"][y,u],np.nan).astype(np.float32))
        if len(colors)<3:
            continue
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            color=np.nanmedian(colors,axis=0)
        counts=np.zeros(len(xy))
        agreeing=np.zeros(len(xy))
        veto=np.zeros(len(xy))
        centers=[]
        for v,paint,fixture,valid in samples:
            if v["review"] or paint.sum()<8 or any(np.linalg.norm(v["C"]-c)<.11*scale for c in centers):
                continue
            centers.append(v["C"])
            counts+=valid
            agreeing+=paint
            veto+=fixture
        eligible=(agreeing>=(2 if source_group else 3))&(agreeing>=.68*counts)&(veto==0)&np.isfinite(color[:,0])
        eligible=eligible.reshape(shape)
        # Bridge only a one-cell interior hole with corroborated paint on every side.
        gaps=ndimage.binary_closing(eligible)&~eligible&(veto.reshape(shape)==0)&(counts.reshape(shape)<3)
        if source_group:
            interior=ndimage.binary_fill_holes(ndimage.binary_closing(eligible,iterations=2))
            gaps|=interior&~eligible&(veto.reshape(shape)==0)&(counts.reshape(shape)<2)&(
                ndimage.distance_transform_edt(~eligible)*step<.5*scale)
        surface=eligible|gaps
        labels,n=ndimage.label(surface)
        for component in range(1,n+1):
            region=labels==component
            quads=region[:-1,:-1]&region[1:,:-1]&region[:-1,1:]&region[1:,1:]
            if quads.sum()<9:
                continue
            regionflat=region.ravel()
            target=world[regionflat].mean(0)
            review=[]
            for v,paint,fixture,valid in samples:
                if v["review"] and (paint&regionflat).sum()>=max(8,.22*region.sum()):
                    direction=v["C"]-target
                    elevation=np.degrees(np.arcsin(-direction@up/np.linalg.norm(direction)))
                    if 12<elevation<70:
                        review.append((v,direction/np.linalg.norm(direction),int((paint&regionflat).sum()),elevation))
            review.sort(key=lambda item:-item[2])
            pair=None
            for j,item in enumerate(review):
                for other in review[j+1:]:
                    angle=np.degrees(np.arccos(np.clip(item[1]@other[1],-1,1)))
                    if angle>=35:
                        pair=(item,other,angle)
                        break
                if pair:break
            row=dict(id=len(reports),method="semantic footprint" if source_group else "plane fit",
                     points=len(patch),area=round(float(quads.sum()*step**2),4),target=target.tolist(),
                     gap_cells=int((region&gaps).sum()),status="insufficient distinct oblique views")
            reports.append(row)
            if not pair:
                continue
            known=region&eligible
            _,nearest=ndimage.distance_transform_edt(~known,return_indices=True)
            rgb=color.reshape(*shape,3)[tuple(nearest)]/255
            alpha=np.clip(ndimage.distance_transform_edt(region)/2-.28,0,1)
            vertices=np.concatenate((world.reshape(*shape,3),rgb,alpha[...,None]),axis=2).reshape(-1,7)
            starts=np.flatnonzero(quads.ravel())
            ix,iy=np.unravel_index(starts,quads.shape)
            a=ix*shape[1]+iy
            faces=np.stack([a,a+shape[1],a+1,a+1,a+shape[1],a+shape[1]+1],axis=1)
            used,inds=np.unique(faces,return_inverse=True)
            one,two,angle=pair
            # Estimate appearance and occlusion from other training cameras on each side.
            # Only the review camera pose is used to identify the viewing direction here.
            variants=[]
            for station in (one,two):
                look=station[0]["C"]-target
                look/=np.linalg.norm(look)
                nearby=[]
                for v,paint,fixture,valid in samples:
                    if v["review"] or not valid[used].any():
                        continue
                    ray=v["C"]-target
                    agreement=look@ray/max(np.linalg.norm(ray),1e-8)
                    if agreement<.65:
                        continue
                    distance=np.linalg.norm(v["C"]-station[0]["C"])/scale
                    if distance>2.5:
                        continue
                    nearby.append((distance+2*(1-agreement),v,paint,fixture,valid))
                rgb_sum=np.zeros((len(used),3))
                total=np.zeros(len(used))
                support=np.zeros(len(used))
                exclude=np.zeros(len(used),bool)
                for distance,v,paint,fixture,valid in sorted(nearby,key=lambda item:item[0])[:12]:
                    cam=world[used]@v["R"].T+v["t"]
                    pos=cam[:,:2]/np.maximum(cam[:,2:],1e-6)*v["k"][:2]+v["k"][2:]
                    h,w=v["paint"].shape
                    u,y=np.clip((pos*[w,h]).astype(int),0,[w-1,h-1]).T
                    weight=1/(.12+distance)**2
                    good=paint[used]
                    total+=weight*valid[used]
                    support+=weight*good
                    rgb_sum+=weight*good[:,None]*v["rgb"][y,u]
                    exclude|=fixture[used]
                local=np.where(support[:,None]>0,rgb_sum/np.maximum(support[:,None],1e-8)/255,vertices[used,3:6])
                coverage=np.clip((support/np.maximum(total,1e-8)-.72)/.24,0,1)
                coverage[exclude]=0
                holes=gaps.ravel()[used]&(total==0)&~exclude
                boundary=(coverage>.75)&~holes
                if holes.any() and boundary.sum()>=4:
                    distances,neighbors=cKDTree(world[used[boundary]]).query(world[used[holes]],k=4)
                    reachable=distances[:,-1]<.5*scale
                    fill=np.flatnonzero(holes)[reachable]
                    local[fill]=local[boundary][neighbors[reachable]].mean(axis=1)
                    coverage[fill]=.8
                variants.append((local,coverage))
            visible=np.maximum(variants[0][1],variants[1][1])>.15
            valid_faces=visible[inds.reshape(-1,3)].all(axis=1)
            if valid_faces.sum()<8:
                row["status"]="opposing training views disagree on ceiling boundary"
                continue
            # Derive one surface footprint shared across angles. Blend only the appearance.
            remap,faces=np.unique(inds.reshape(-1,3)[valid_faces],return_inverse=True)
            used=used[remap]
            vertices[used,3:6]=variants[0][0][remap]
            base_alpha=vertices[used,6].copy()
            def feather(coverage):
                footprint=np.zeros(shape,bool)
                footprint.ravel()[used]=coverage>.1
                t=np.clip((ndimage.distance_transform_edt(footprint).ravel()[used]-.9)/2.6,0,1)
                return base_alpha*coverage*t*t*(3-2*t)
            vertices[used,6]=feather(variants[0][1][remap])
            layer=dict(version=1,vertices=vertices[used].round(6).tolist(),faces=faces.flatten().tolist(),
                       viewSegment=[one[0]["C"].tolist(),two[0]["C"].tolist()],viewRadius=.35*scale)
            layer["oppositeRGB"]=variants[1][0][remap].round(6).tolist()
            layer["oppositeAlpha"]=feather(variants[1][1][remap]).round(6).tolist()
            target=world[used].mean(axis=0)
            row["target"]=target.tolist()
            directions=[item[0]["C"]-target for item in (one,two)]
            angle=np.degrees(np.arccos(np.clip(directions[0]@directions[1]/np.prod(
                [np.linalg.norm(d) for d in directions]),-1,1)))
            if angle<35:
                row["status"]="clipped footprint lacks sufficient angle separation"
                continue
            row.update(status="candidate",angle=float(angle),layer=len(layers),review=[
                dict(name=v["name"],center=v["C"].tolist(),rotation=v["R"].tolist(),k=v["k"].tolist(),pitch=float(e))
                for v,_,_,e in [one,two]])
            layers.append(layer)
    args.output.mkdir(exist_ok=True,parents=True)
    for name,data in [("candidates",layers),("report",dict(cameras=len(inv["photos"]),review_inventory=len(split),
             ceiling_views=len(views),tracks=int(good.sum()),rim_samples=len(rims),scale=float(scale),regions=reports))]:
        tmp=args.output/(name+".tmp")
        tmp.write_text(json.dumps(data,separators=(",",":")))
        tmp.replace(args.output/(name+".json"))
    print(len(cloud),"track and boundary samples",len(reports),"regions",len(layers),"angle-qualified candidates")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["inventory","poses","cameras","points","output"]:
        p.add_argument(arg,type=Path)
    p.add_argument("--up",type=float,nargs=3,required=True)
    main(p.parse_args())
