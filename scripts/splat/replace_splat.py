"""Put a new splat into a COPY of a packaged project; mesh, navigation, collision, POIs, scale and frame stay untouched.

    python scripts/splat/replace_splat.py --project projects/<id> --ply room.ply --new-id <id> --title "..." \
        --init T.json --method "..." [--min-opacity 0.02] [--shown-by-default]

For projects that ship only 90_package (no intermediate stages to rebuild from). The splat is lined up with the package's
lod0 mesh by ICP starting at --init (4x4 JSON, splat frame -> mesh frame) and refused when too little of it is within
5 cm. Only scene/splat.spz and the splat / project entries of scene_package.json change; every other file is verified
byte-identical to the source package.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from namma.core import timefmt  # noqa: E402
from namma.core.jsonio import load_strict, sha256_file, write_json  # noqa: E402
from namma.studio.splat_align import align_splat_to_mesh  # noqa: E402
from namma.studio.splat_baseline import MIN_SPLAT_OPACITY, MIN_WITHIN_5CM  # noqa: E402
from namma.studio.splat_large import ALIGN_SAMPLES_PER_M2  # noqa: E402
from namma.studio.splat_spz import ply_to_spz  # noqa: E402


def replace(project, ply, new_id, title, init_T, method, *, min_opacity=MIN_SPLAT_OPACITY, shown_by_default=True,
            capture_positions=None):
    project = Path(project).resolve()
    doc = load_strict(project / "project.json")
    run = doc["runs"][-1]["run_id"]
    source = project / "runs" / run / "90_package"
    package = load_strict(source / "scene_package.json")
    dst = project.parent / new_id
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copytree(project, dst, ignore=shutil.ignore_patterns("65_splat", "capture"))
    out = dst / "runs" / run / "90_package"
    glb = out / next(l["path"] for l in package["appearance"]["lods"] if l["lod"] == 0)
    T, fit = align_splat_to_mesh(ply, glb.read_bytes(), init_T=np.asarray(init_T, float),
                                 samples_per_m2=ALIGN_SAMPLES_PER_M2)
    if fit["within_5cm"] < MIN_WITHIN_5CM:
        shutil.rmtree(dst)
        raise SystemExit(f"NOT added: only {fit['within_5cm']:.0%} within 5 cm of the model "
                         f"(needs {MIN_WITHIN_5CM:.0%})")
    spz_path = out / "scene" / "splat.spz"
    spz_path.unlink(missing_ok=True)
    spz = ply_to_spz(ply, spz_path, min_opacity=min_opacity)
    to_model = np.asarray(package["appearance"]["to_model"]["matrix_row_major"], float).reshape(4, 4) @ T
    splat = {"path": "scene/splat.spz", "format": "spz", "bytes": spz_path.stat().st_size,
             "sha256": sha256_file(spz_path), "splats": spz["splats_out"], "method": method,
             "to_model": {"matrix_row_major": [float(v) for v in to_model.ravel()],
                          "method": "splat frame -> mesh frame (fitted, see fit) -> model frame (as the mesh)",
                          "fit": fit}}
    if not shown_by_default:
        splat["shown_by_default"] = False
    if capture_positions is not None:
        from namma.studio.package import capture_area
        splat["capture_xz"] = capture_area(capture_positions, to_model)
    package["appearance"]["splat"] = splat
    package["project"] = {"project_id": new_id, "title": title}
    package["package_id"] = f"pkg-{new_id}-{run}"
    package["created_at"] = timefmt.now_iso()
    for entry in package["files"]:
        if entry["path"] == "scene/splat.spz":
            entry.update(sha256=splat["sha256"], bytes=splat["bytes"])
    write_json(out / "scene_package.json", package)
    doc.update(project_id=new_id, title=title)
    doc.pop("photoreal_default", None)
    write_json(dst / "project.json", doc)
    # nothing else may differ from the source package
    changed = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()
                     and sha256_file(p) != (sha256_file(source / p.relative_to(out))
                                            if (source / p.relative_to(out)).exists() else None))
    if set(changed) - {"scene/splat.spz", "scene_package.json"}:
        raise RuntimeError(f"unexpected package changes: {changed}")
    for entry in package["files"]:
        if sha256_file(out / entry["path"]) != entry["sha256"]:
            raise RuntimeError(f"package file hash mismatch: {entry['path']}")
    return {"project": str(dst), "run": run, "splats": spz["splats_out"], "bytes": spz["bytes"], "fit": fit,
            "changed": changed}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--ply", type=Path, required=True)
    ap.add_argument("--new-id", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--min-opacity", type=float, default=MIN_SPLAT_OPACITY)
    ap.add_argument("--not-shown-by-default", action="store_true")
    ap.add_argument("--capture-poses", type=Path, help="JSON {name: 4x4 camera->world} in the splat's frame: the "
                    "viewer keeps the walking camera near where these photos were taken")
    a = ap.parse_args(argv)
    positions = ([np.asarray(T, float)[:3, 3] for T in json.loads(a.capture_poses.read_text()).values()]
                 if a.capture_poses else None)
    result = replace(a.project, a.ply, a.new_id, a.title, json.loads(a.init.read_text()), a.method,
                     min_opacity=a.min_opacity, shown_by_default=not a.not_shown_by_default,
                     capture_positions=positions)
    print(json.dumps({k: v for k, v in result.items() if k != "fit"}))
    print("fit", {k: result["fit"][k] for k in ("within_2cm", "within_5cm", "median_m", "yaw_deg", "tilt_deg")})


if __name__ == "__main__":
    main()
