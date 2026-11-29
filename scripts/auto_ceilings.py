"""Run the private ceiling experiment end to end for a registered Studio splat project."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import urlencode

import numpy as np
from scipy.spatial import cKDTree
from segment_ceiling_views import segment

SCRIPTS=Path(__file__).resolve().parent


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name,path)


def run(a):
    project=json.loads(a.project.read_text(encoding="utf-8"))
    view=project["splat_preview"]
    run_id=view["run_id"]
    run_dir=a.project.parent/"runs"/run_id
    source=run_dir/"90_package/model.spz"
    sparse=run_dir/"30_undistorted/sparse"
    a.images=a.images or sparse.parent/"images"
    a.poses=a.poses or sparse/"images.bin"
    txt=sparse if (sparse/"cameras.txt").exists() else run_dir/"65_splat/sparse_txt"
    a.cameras=a.cameras or txt/"cameras.txt"
    a.points=a.points or txt/"points3D.txt"
    for path in (a.images,a.poses,a.cameras,a.points,source):
        if not path.exists():
            raise FileNotFoundError(f"Missing registered reconstruction input: {path}")
    base_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    inventory=segment(a.images,a.exclude,a.model,a.cache or a.work/"masks")
    subprocess.run([sys.executable,str(SCRIPTS/"detect_ceiling_surfaces.py"),str(inventory),str(a.poses),
                    str(a.cameras),str(a.points),str(a.work),"--up",*map(str,view["world_up"])],check=True)
    url=a.studio.rstrip("/")+"/viewer.html?"+urlencode({"splatProject":project["project_id"]})
    review=[a.browser_python,str(SCRIPTS/"browser/review_auto_ceilings.py"),str(a.work),str(inventory),
            str(a.images),"--url",url]
    subprocess.run(review,check=True)
    report=json.loads((a.work/"report.json").read_text())
    layers=json.loads((a.work/"candidates.json").read_text())
    checked=json.loads((a.work/"angle-review.json").read_text())
    accepted=[row for row in checked if row["passed"]]
    # Competing plane fits and semantic footprints can describe the same physical surface.
    distinct=[]
    clouds=[]
    for row in sorted(accepted,key=lambda r:-max(s["changed_percent"] for s in r["walking"])):
        cloud=np.asarray(layers[row["layer"]]["vertices"])[:,:3]
        tree=cKDTree(cloud)
        tol=.24*report["scale"]
        if any(max(np.mean(other.query(cloud)[0]<tol),np.mean(tree.query(pts)[0]<tol))>.75
               for pts,other in clouds):
            continue
        distinct.append(row)
        clouds.append((cloud,tree))
    accepted=distinct
    while len(accepted)>1:
        subprocess.run([*review,"--combined",*[str(r["layer"]) for r in accepted]],check=True)
        together=json.loads((a.work/"combined/angle-review.json").read_text())
        passed={r["layer"] for r in together if r["passed"]}
        if len(passed)==len(accepted):
            break
        accepted=[r for r in accepted if r["layer"] in passed]
    if not accepted:
        print("No candidate passed both angles. Review results:",a.work/"angle-review.json")
        return
    regions={r["id"]:r for r in report["regions"]}
    patches=[layers[r["layer"]] for r in accepted]
    stations=[dict(center=v["eye"],target=regions[r["id"]]["target"])
              for r in accepted for v in sorted(r["walking"],key=lambda s:-s["changed_percent"])]
    data=json.dumps(dict(version=2,patches=patches,stations=stations,source_sha256=base_hash),
                    separators=(",",":")).encode()
    base=a.work/"surface-candidate.json"
    atomic_bytes(base,data)
    with tempfile.TemporaryDirectory(dir=a.work) as temp:
        gap_review=Path(temp)
        subprocess.run([a.browser_python,str(SCRIPTS/"browser/ceiling_background_gaps.py"),str(a.project),
                        str(gap_review),"--package",str(base),"--studio",a.studio],check=True)
        atomic_bytes(a.work/"background-gap-checks.json",(gap_review/"checks.json").read_bytes())
        if (gap_review/"candidate.json").is_file():
            data=(gap_review/"candidate.json").read_bytes()
    sha=hashlib.sha256(data).hexdigest()
    if a.install:
        current=json.loads(a.project.read_text(encoding="utf-8"))
        if current["splat_preview"]!=view or hashlib.sha256(source.read_bytes()).hexdigest()!=base_hash:
            raise RuntimeError("Studio source changed during ceiling review")
        asset=a.project.parent/"published"/run_id/("ceiling-"+sha+".json")
        atomic_bytes(asset,data)
        current["splat_preview"]["estimated_ceiling"]=dict(run_id=run_id,sha256=sha,target=stations[0]["target"])
        atomic_bytes(a.project,(json.dumps(current,indent=2,ensure_ascii=False)+"\n").encode())
    else:
        atomic_bytes(a.work/"accepted.json",data)
    print("Accepted",len(patches),"surfaces at",len(stations),"oblique review stations")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["project","model","work"]:
        p.add_argument("--"+arg,type=Path,required=True)
    for arg in ["images","poses","cameras","points"]:
        p.add_argument("--"+arg,type=Path,help="Override the registered run's standard input location")
    p.add_argument("--exclude",type=Path)
    p.add_argument("--cache",type=Path,help="Reusable private segmentation cache")
    p.add_argument("--browser-python",default=sys.executable)
    p.add_argument("--studio",default="http://127.0.0.1:8780")
    p.add_argument("--install",action="store_true")
    run(p.parse_args())
