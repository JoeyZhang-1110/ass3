"""Parallel FedAvg with Ray Core actors.

Every round, one `ClientActor` is created for each selected client and only
for the selected clients (actors carry a large memory overhead).  Each actor
receives ONLY its own client's local data, trains locally and returns its
weights; the driver aggregates and then kills the actors.  Resources: each
actor reserves num_cpus=1 and num_gpus=gpu_per_client (<= 1).
"""
from __future__ import annotations

import hashlib
import os
import time

import numpy as np
import ray
import torch

from .fedavg import FedConfig, client_seed, local_train, run_fedavg
from .model import MLP


def tensor_digest(*ts) -> str:
    h = hashlib.sha1()
    for t in ts:
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


@ray.remote
class ClientActor:
    def __init__(self, cid: int, x_train, y_train, use_gpu: bool = False):
        t0 = time.time()
        torch.set_num_threads(1)
        self.cid = cid
        self.device = "cuda" if (use_gpu and torch.cuda.is_available()) else "cpu"
        self.x = torch.as_tensor(x_train).to(self.device)
        self.y = torch.as_tensor(y_train).to(self.device)
        self.model = MLP().to(self.device)
        self.t_init = (t0, time.time())

    def info(self):
        return dict(cid=self.cid, pid=os.getpid(), n=int(self.y.shape[0]),
                    digest=tensor_digest(self.x, self.y), device=self.device)

    def train(self, flat_w, E, B, lr, seed):
        t0 = time.time()
        w = torch.as_tensor(flat_w).to(self.device)
        wk = local_train(self.model, w, self.x, self.y, E, B, lr, seed).cpu()
        t1 = time.time()
        return wk, int(self.y.shape[0]), dict(cid=self.cid, pid=os.getpid(),
                                              init=self.t_init, train=(t0, t1))


class RayClientRunner:
    """Callable plugged into run_fedavg(client_runner=...)."""

    def __init__(self, fd, cfg: FedConfig, gpu_per_client: float = 0.0, check_isolation: bool = False):
        if not (0 <= gpu_per_client <= 1):
            raise ValueError("each client may use at most 1 GPU")
        self.fd, self.cfg = fd, cfg
        self.gpu = gpu_per_client
        self.check_isolation = check_isolation
        self.timeline = []      # per-round list of actor timing records
        self.isolation_log = []
        self.alive_after_round = []

    def __call__(self, flat_w, cids, rnd):
        t_round = time.time()
        w_ref = ray.put(flat_w)                      # broadcast once per round
        actors = []
        for cid in cids:
            c = self.fd.clients[cid]
            actors.append(ClientActor.options(num_cpus=1, num_gpus=self.gpu).remote(
                cid, c.x_train.cpu(), c.y_train.cpu(), self.gpu > 0))
        if self.check_isolation:
            infos = ray.get([a.info.remote() for a in actors])
            for cid, inf in zip(cids, infos):
                c = self.fd.clients[cid]
                self.isolation_log.append(dict(
                    round=rnd, cid=cid, pid=inf["pid"], n=inf["n"],
                    digest_ok=inf["digest"] == tensor_digest(c.x_train.cpu(), c.y_train.cpu())))
        futs = [a.train.remote(w_ref, self.cfg.E, self.cfg.B, self.cfg.lr,
                               client_seed(self.cfg.seed, rnd, cid)) for a, cid in zip(actors, cids)]
        res = ray.get(futs)
        for a in actors:
            ray.kill(a)                              # free actor memory right away
        del actors
        self.timeline.append(dict(round=rnd, start=t_round, end=time.time(),
                                  actors=[r[2] for r in res]))
        return [(r[0], r[1]) for r in res]


def init_ray(num_cpus: int | None = None, num_gpus: int | None = None):
    if not ray.is_initialized():
        os.environ.setdefault("RAY_AUTH_MODE", "disabled")
        ray.init(num_cpus=num_cpus, num_gpus=num_gpus, include_dashboard=False,
                 log_to_driver=False, ignore_reinit_error=True)


def run_fedavg_ray(fd, cfg: FedConfig, gpu_per_client: float = 0.0, check_isolation=False,
                   verbose=False, callback=None):
    runner = RayClientRunner(fd, cfg, gpu_per_client, check_isolation)
    w, hist = run_fedavg(fd, cfg, client_runner=runner, verbose=verbose, callback=callback)
    hist.extra["timeline"] = runner.timeline
    hist.extra["isolation"] = runner.isolation_log
    return w, hist, runner
