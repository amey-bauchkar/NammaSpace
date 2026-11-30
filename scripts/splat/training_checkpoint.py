"""Atomic local resume for fixed-camera MCMC crop training."""
import json
import os
import random
import tempfile
from pathlib import Path

import torch


def save(path, key, step, params, opts, scheduler, strategy_state, order, crops):
    payload = {"key": key, "step": step, "params": params.state_dict(),
               "optimizers": {k: opt.state_dict() for k, opt in opts.items()},
               "scheduler": scheduler.state_dict(), "strategy": strategy_state,
               "order": order, "python_rng": random.getstate(),
               "crop_rng": json.dumps(crops.bit_generator.state), "torch_rng": torch.get_rng_state(),
               "cuda_rng": torch.cuda.get_rng_state() if params["means"].is_cuda else None}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".pt")
    os.close(fd)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def restore(path, key, params, opts, scheduler, crops):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["key"] != key or set(saved["params"]) != set(params):
        raise ValueError("Incompatible training checkpoint")
    device = params["means"].device
    for name in params:
        params[name].data = saved["params"][name].to(device)
        opts[name].load_state_dict(saved["optimizers"][name])
    scheduler.load_state_dict(saved["scheduler"])
    state = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in saved["strategy"].items()}
    random.setstate(saved["python_rng"])
    crops.bit_generator.state = json.loads(saved["crop_rng"])
    torch.set_rng_state(saved["torch_rng"])
    if saved["cuda_rng"] is not None:
        torch.cuda.set_rng_state(saved["cuda_rng"], device=device)
    return saved["step"], saved["order"], state
