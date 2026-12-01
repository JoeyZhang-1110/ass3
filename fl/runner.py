"""Helpers to run many FedAvg configurations in parallel processes and cache results."""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT, "results", "logs")
FIG_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def _key(cfg: dict, data_kw: dict, tag: str) -> str:
    s = json.dumps(dict(cfg=cfg, data=data_kw), sort_keys=True)
    return f"{tag}_{hashlib.md5(s.encode()).hexdigest()[:10]}"


def _job(args):
    cfg_d, data_kw, tag, with_test, with_clean = args
    import torch
    torch.set_num_threads(1)
    from .data import build_federated
    from .fedavg import FedConfig, run_fedavg, test_accuracy, PooledEval
    from .model import MLP, set_flat
    path = os.path.join(LOG_DIR, _key(cfg_d, data_kw, tag) + ".json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    fd = build_federated(**data_kw)
    w, hist = run_fedavg(fd, FedConfig(**cfg_d))
    out = hist.to_dict()
    out["data"] = data_kw
    if with_test:
        out["test"] = test_accuracy(fd, w)
    if with_clean and data_kw.get("noise_b", 0) > 0:
        # metrics of the final model on the CLEAN version of the same train/val split
        clean = build_federated(**{**data_kw, "noise_b": 0.0})
        m = MLP(); set_flat(m, w)
        out["clean_final"] = PooledEval(clean)(m)
    if with_test:
        # per-class test accuracy for diagnostics
        m = MLP(); set_flat(m, w)
        with torch.no_grad():
            pred = m(fd.x_test).argmax(1)
        import numpy as np
        y = fd.y_test.numpy(); p = pred.numpy()
        out["test_per_class"] = [float((p[y == c] == c).mean()) if (y == c).any() else None
                                 for c in range(62)]
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def run_many(jobs, workers: int = 16):
    """jobs: list of (cfg_dict, data_kw, tag, with_test, with_clean)."""
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_job, jobs))


def cfg_dict(**kw):
    from .fedavg import FedConfig
    return asdict(FedConfig(**kw))
