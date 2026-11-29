"""Exercise opt-in ceiling hole completion in a real mesh walkthrough and a two-level fixture."""
import argparse
import json
from pathlib import Path

from cdp import Chrome


def main(url,output):
    output.mkdir(exist_ok=True,parents=True)
    with Chrome(width=1120,height=720) as c:
        c.navigate(url)
        c.wait_for("window.__nammaScene?.phase==='ready' && window.__nammaScene.lodShown===0",timeout=180)
        c.eval("window.holesButton=[...document.querySelectorAll('button')].find(b=>b.textContent==='Estimate enclosed mesh holes');holesButton.click()")
        c.wait_for("window.__nammaScene.app.scene.getObjectByName('estimated ceiling holes')?.isGroup",timeout=180)
        count=c.eval("window.__nammaScene.app.scene.getObjectByName('estimated ceiling holes').children.length")
        synthetic=c.eval("""(async()=>{
          const T=await import('three'), {estimateMeshCeilings}=await import('/js/meshCeilings.js');
          const group=new T.Group();
          for(const [offset,height,reverse] of [[0,2.5,false],[5,3.4,true],[10,.8,false]]) {
            const xyz=[[-2,-2],[2,-2],[2,2],[-2,2],[-.4,-.4],[.4,-.4],[.4,.4],[-.4,.4]].flatMap(([x,z])=>[x+offset,height,z]);
            const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(xyz,3));
            const faces=[];for(let i=0;i<4;i++){const j=(i+1)%4;faces.push(i,j,i+4,j,j+4,i+4)}
            g.setIndex(reverse ? faces.reverse() : faces);group.add(new T.Mesh(g,new T.MeshBasicMaterial({color:0xddddcc})));
          }
          const result=await estimateMeshCeilings(group,1.4);
          return result.children.map(m=>m.geometry.index.count/3);
        })()""")
        if synthetic!=[2,2]:raise AssertionError(synthetic)
        if count:
            c.eval("holesButton.click()")
            assert c.eval("!window.__nammaScene.app.scene.getObjectByName('estimated ceiling holes').visible")
            c.eval("holesButton.click()")
            c.eval("""(()=>{const s=window.__nammaScene,g=s.app.scene.getObjectByName('estimated ceiling holes');
              const meshes=g.children.map(m=>{m.geometry.computeBoundingSphere();return m.geometry.boundingSphere;});
              window.ceilingTestSphere=meshes.sort((a,b)=>b.radius-a.radius)[0];
            })()""")
            for i,sign in enumerate([1,-1]):
                c.eval("""(()=>{const s=window.__nammaScene,p=ceilingTestSphere.center;
                  const h=s.pkg.eye_height_units; s.walker.setMode('fly');
                  s.walker.setPose([p.x+%d*.55*h,p.y-.7*h,p.z+.15*h],p.toArray());})()"""%sign)
                c.pump(.7)
                c.screenshot(output/f"mesh-side-{i}.png")
        if c.exceptions:raise RuntimeError(c.exceptions)
        report=dict(mesh_openings=count,synthetic_triangles=synthetic)
        (output/"mesh-review.json").write_text(json.dumps(report))
        print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("output",type=Path)
    a=p.parse_args()
    main(a.url,a.output)
