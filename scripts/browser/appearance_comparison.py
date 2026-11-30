"""Render private development candidates through the normal Studio walkthrough.

Only package assets and the viewer are served, on an ephemeral loopback port.
Variant manifests are written to the private output. The source project is read-only.
"""
import argparse
import base64
import copy
import gzip
import io
import json
import statistics
import struct
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

from cdp import Chrome

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"src"))
from namma.capture import polycam_raw as pr
from namma.capture.polycam_report import find_raw_zip
from namma.core.jsonio import load_strict, sha256_file, write_json


class ViewerFiles(SimpleHTTPRequestHandler):
    def __init__(self, *args, assets, **kwargs):
        self.assets = assets
        super().__init__(*args, directory=str(ROOT/"web"), **kwargs)

    def translate_path(self, path):
        asset = self.assets.get(urlsplit(path).path)
        return str(asset) if asset is not None else super().translate_path(path)

    def log_message(self, *args):
        pass


def variants(scene, trial, evidence, out):
    package = load_strict(scene/"scene_package.json")
    if sha256_file(scene/"scene_package.json") != evidence["baseline"]["package_sha256"]:
        raise ValueError("Package changed since the trial")
    original = package["appearance"]["splat"]
    models = {"shipped": (scene/original["path"], original["sha256"])}
    if "candidate_sha256" in evidence:
        models["regional"] = (trial/"development.spz", evidence["candidate_sha256"])
    if "pilot" in evidence:
        models["trained"] = (trial/"pilot.spz", evidence["pilot"]["sha256"])
    mapping = {}
    for label, (path, digest) in models.items():
        if sha256_file(path) != digest:
            raise ValueError("SPZ checksum mismatch")
        doc = copy.deepcopy(package)
        splat = doc["appearance"]["splat"]
        with gzip.open(path, "rb") as f:
            count = struct.unpack("<IIIBBBB", f.read(16))[2]
        splat.update(bytes=path.stat().st_size, sha256=digest, splats=count, shown_by_default=True)
        if label == "trained":
            splat["method"] = "Private measured-depth gsplat reconstruction"
            model_from_splat = np.array(original["to_model"]["matrix_row_major"]).reshape(4, 4)
            splat["to_model"] = {"matrix_row_major": (model_from_splat @ evidence["camera_to_splat"]).ravel().tolist(),
                                 "method": "Private measured-camera development reconstruction"}
        elif label == "regional":
            splat["method"] = "Private regional refinement of the shipped splat"
        for entry in doc["files"]:
            source = (scene/entry["path"]).resolve()
            if not source.is_relative_to(scene.resolve()):
                raise ValueError("Package asset outside scene directory")
            if entry["path"] == original["path"]:
                source = path
                entry.update(bytes=splat["bytes"], sha256=digest)
            mapping[f"/{label}/{entry['path']}"] = source
        manifest = out/label/"scene_package.json"
        write_json(manifest, doc)
        mapping[f"/{label}/scene_package.json"] = manifest
    return mapping, list(models), package


def render(browser, pose, intr):
    # THREE's camera axes are the same as the archived ARKit camera axes.
    values = json.dumps([pose.ravel().tolist(), intr])
    js = """(async () => {
      const [matrix, i] = INPUT;
      const {app} = window.__nammaScene;
      const c = app.camera;
      app.tween = () => {};
      app.renderer.setPixelRatio(1);
      app.renderer.setSize(i.width/2, i.height/2, false);
      const m = c.matrix.clone().set(...matrix);
      m.decompose(c.position, c.quaternion, c.scale);
      const n = c.near;
      c.projectionMatrix.makePerspective(-i.cx*n/i.fx,(i.width-i.cx)*n/i.fx,
          i.cy*n/i.fy,-(i.height-i.cy)*n/i.fy,n,c.far);
      c.projectionMatrixInverse.copy(c.projectionMatrix).invert();
      c.updateMatrixWorld(true);
      const times = [];
      let previous = performance.now();
      for (let j=0;j<96;j++) {
        await new Promise(resolve => requestAnimationFrame(resolve));
        const now=performance.now();
        if(j>=48) times.push(now-previous);
        previous=now;
      }
      app.render();
      return [app.renderer.domElement.toDataURL(), times];
    })()"""
    encoded, times = browser.eval(js.replace("INPUT", values))
    png = base64.b64decode(encoded.split(",", 1)[1])
    return png, times


def compare(project, run_id, trial, out):
    evidence = load_strict(trial/"result.json")
    scene = project/"runs"/run_id/"90_package"
    out.mkdir(parents=True, exist_ok=False)
    assets, labels, pkg = variants(scene, trial, evidence, out)
    T = np.array(pkg["appearance"]["splat"]["to_model"]["matrix_row_major"]).reshape(4,4) @ evidence["camera_to_splat"]
    archive = find_raw_zip(project)
    if sha256_file(archive) != evidence["capture_sha256"]:
        raise ValueError("Capture changed since fitting")
    handler = partial(ViewerFiles, assets=assets)
    result = {}
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, pr.PolycamExport(archive) as ex:
        serving = Thread(target=server.serve_forever, daemon=True)
        serving.start()
        try:
            for label in [*labels, "shipped-repeat"]:
                scores, frame_times = [], []
                (out/label).mkdir(exist_ok=True)
                with Chrome(width=1050, height=780) as browser:
                    variant = "shipped" if label == "shipped-repeat" else label
                    url = f"http://127.0.0.1:{server.server_port}/viewer.html?package=/{variant}/scene_package.json"
                    browser.navigate(url)
                    browser.wait_for("window.__nammaScene?.phase==='ready'", timeout=120)
                    browser.eval("if(window.__nammaScene.splatDeferred) document.querySelector('#splat-toggle').click()")
                    browser.wait_for("window.__nammaScene.splat?.shown", timeout=180)
                    for i,k in enumerate(evidence["development_ids"]):
                        png, times = render(browser, T @ ex.raw_pose(k), ex.raw_intrinsics(k))
                        (out/label/f"view-{i:02}.png").write_bytes(png)
                        with Image.open(io.BytesIO(png)) as im:
                            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
                        gt = Image.fromarray(ex.raw_photo(k)).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.BOX)
                        if np.max(rgb.std(axis=(0,1))) < 3:
                            raise ValueError("Blank walkthrough render")
                        scores.append(float(-10*np.log10(max(1e-10, np.mean(((rgb-np.asarray(gt))/255)**2)))))
                        frame_times.extend(times)
                    if browser.exceptions or browser.eval("window.__nammaScene.errors.length"):
                        raise RuntimeError("Walkthrough reported a render error")
                    result[label] = {"psnr_db": scores, "mean_psnr_db": statistics.mean(scores),
                                     "splat_load_ms": browser.eval("window.__nammaScene.timing.splat_load_ms"),
                                     "frame_ms_median": statistics.median(frame_times),
                                     "frame_ms_p95": float(np.percentile(frame_times, 95))}
                    write_json(out/"comparison.json", result)
            drift = np.subtract(result["shipped"]["psnr_db"], result["shipped-repeat"]["psnr_db"])
            result["repeatability"] = {"maximum_view_delta_db": float(np.max(np.abs(drift))),
                                       "within_0_05_db": bool(np.max(np.abs(drift)) < .05)}
            write_json(out/"comparison.json", result)
        finally:
            server.shutdown()
            serving.join()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    p.add_argument("run_id")
    p.add_argument("trial", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.project.resolve()):
        p.error("Choose a private output outside the project")
    compare(a.project, a.run_id, a.trial, a.out)
