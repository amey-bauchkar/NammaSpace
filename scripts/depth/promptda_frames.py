"""PromptDA Small depth for the training photos of a multipass work folder, as a SEPARATE estimated prior.

    set PYTHONPATH=tools/promptda/deps;tools/promptda/source
    tools/splat-env/Scripts/python.exe scripts/depth/promptda_frames.py RAW.zip TRAIN_DIR OUT_DIR

TRAIN_DIR: reconstruct_multipass.py's train/ (images named s<pass>_<id>.jpg). For each photo the phone's raw LiDAR depth
(256 x 192, metres) prompts PromptDA on the photo; the output (estimated metric depth) is saved at 512 x 384 as
OUT_DIR/<name>.npy, never mixed with the measured depth in TRAIN_DIR/depth. Each map is checked against the
high-confidence LiDAR it was prompted with; provenance.json records the checkpoint hash, the per-photo agreement and
the photos that failed the check (their maps are not written).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from namma.capture.polycam_raw import PolycamExport  # noqa: E402
from namma.core.jsonio import sha256_file, write_json  # noqa: E402
from namma.evidence.prompt_depth import SMALL_SHA256  # noqa: E402

CHECKPOINT = ROOT / "tools/promptda/weights/model.ckpt"
MIN_AGREE = 0.80                       # share of confident LiDAR pixels within 5 % of the estimate


def main(argv=None):
    raw_zip, train, out = (Path(p) for p in (argv or sys.argv[1:])[:3])
    if sha256_file(CHECKPOINT) != SMALL_SHA256:
        raise SystemExit("PromptDA Small checkpoint digest mismatch")
    from promptda.promptda import PromptDA
    out.mkdir(parents=True, exist_ok=True)
    model = PromptDA(encoder="vits", ckpt_path=str(CHECKPOINT)).cuda().eval()
    names = sorted(p.name for p in (train / "images").glob("*.jpg"))
    rows, rejected, started = {}, [], time.time()
    with PolycamExport(raw_zip) as ex, torch.inference_mode():
        for i, name in enumerate(names):
            key = name.split("_", 1)[1][:-4]
            depth, conf = ex.raw_depth(key)
            prompt = np.nan_to_num(depth, nan=0.0).astype(np.float32)
            rgb = np.asarray(Image.open(train / "images" / name).convert("RGB"), np.float32) / 255
            x = torch.from_numpy(rgb).permute(2, 0, 1)[None].cuda()
            x = F.interpolate(x, size=(756, 1008), mode="bilinear", align_corners=False)
            est = model.predict(x, torch.from_numpy(prompt)[None, None].cuda())
            est = F.interpolate(est, size=(384, 512), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            small = F.interpolate(torch.from_numpy(est)[None, None], size=prompt.shape, mode="area")[0, 0].numpy()
            ok = (conf == 2) & (prompt > 0.1) & np.isfinite(prompt)
            agree = float((np.abs(small[ok] - prompt[ok]) <= 0.05 * prompt[ok]).mean()) if ok.any() else 0.0
            rows[name] = round(agree, 4)
            if not np.isfinite(est).all() or est.min() <= 0 or agree < MIN_AGREE:
                rejected.append(name)
                continue
            np.save(out / f"{name[:-4]}.npy", est.astype(np.float16))
            if i % 100 == 0:
                print(f"{i}/{len(names)} {time.time() - started:.0f}s agree {agree:.3f}", flush=True)
    a = np.array(list(rows.values()))
    write_json(out / "provenance.json", {
        "kind": "estimated_promptda_prior", "model": "depth-anything/prompt-depth-anything-vits",
        "checkpoint_sha256": SMALL_SHA256, "prompt": "phone raw LiDAR 256x192 (all confidence levels)",
        "output": "512x384 metres float16", "check": f"confident LiDAR pixels within 5 % >= {MIN_AGREE}",
        "agreement_p5_p50_p95": np.percentile(a, [5, 50, 95]).round(4).tolist(), "rejected": rejected,
        "per_photo_agreement": rows, "seconds": round(time.time() - started, 1)})
    print(f"done: {len(names) - len(rejected)} written, {len(rejected)} rejected, agreement p50 {np.median(a):.3f}")


if __name__ == "__main__":
    main()
