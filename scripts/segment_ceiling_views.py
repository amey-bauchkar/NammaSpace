"""Run local semantic ceiling inference on a development photo inventory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def segment(images, excluded, model, output):
    config = json.loads((model/"config.json").read_text())
    processor = json.loads((model/"preprocessor_config.json").read_text())
    label = config["label2id"]["ceiling"]
    key = hashlib.sha256("".join(file_hash(model/p) for p in
        ("config.json","model.onnx","preprocessor_config.json")).encode()).hexdigest()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model/"model.onnx"),opts,providers=["CPUExecutionProvider"])
    mean = np.array(processor["image_mean"],np.float32)
    std = np.array(processor["image_std"],np.float32)
    size = processor["size"]
    folder = output/key
    folder.mkdir(parents=True,exist_ok=True)
    excluded_names = set(excluded.read_text().splitlines()) if excluded else set()
    records = {}
    for path in sorted(images.rglob("*")):
        name = path.relative_to(images).as_posix()
        if path.suffix.lower() not in {".jpg",".jpeg",".png"} or name in excluded_names:
            continue
        digest = file_hash(path)
        dest = folder/(digest+".npz")
        if not dest.exists():
            with Image.open(path) as src:
                rgb = src.convert("RGB")
                pixel = np.array(rgb.resize((size["width"],size["height"]),Image.Resampling.BILINEAR),np.float32)
                tensor = ((pixel*processor["rescale_factor"]-mean)/std).transpose(2,0,1)[None]
                logits = session.run(None,{session.get_inputs()[0].name:tensor})[0][0]
                classes = np.argmax(logits,axis=0)
                margin = logits[label].copy()
                logits[label] = -np.inf
                margin -= logits.max(axis=0)
                small = np.array(rgb.resize(classes.shape[::-1],Image.Resampling.BILINEAR))
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream,classes=classes.astype("uint8"), margin=margin.astype("float16"),rgb=small)
            tmp.replace(dest)
        records[name] = dest.name
    manifest = dict(model=key,classes=config["label2id"],photos=records)
    (folder/"inventory.json").write_text(json.dumps(manifest))
    print(folder/"inventory.json",len(records),flush=True)
    return folder/"inventory.json"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ["images","model","output"]:
        p.add_argument(arg,type=Path)
    p.add_argument("--exclude",type=Path)
    a=p.parse_args()
    segment(a.images,a.exclude,a.model,a.output)

