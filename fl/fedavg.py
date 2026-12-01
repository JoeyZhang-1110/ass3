"""FedAvg (McMahan et al., 2017) implemented from scratch with plain PyTorch.

Server state is a flat parameter vector.  Each round:
  1. sample m = max(1, round(C*K)) clients uniformly without replacement;
  2. each selected client starts from the global weights and runs E epochs of
     minibatch SGD (batch size B, learning rate lr) on its LOCAL training data;
  3. the server replaces the global weights by the sample-size weighted average
     w <- sum_k n_k w_k / sum_k n_k  (the server knows each n_k).

All randomness of a client update is derived from (seed, round, client id), so
the serial implementation and the Ray implementation produce bit-identical
models (this is checked in validation/).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn.functional as F

from .data import FederatedData
from .model import MLP, make_model, get_flat, set_flat


@dataclass
class FedConfig:
    rounds: int = 200
    C: float = 0.1            # fraction of clients per round
    clients_per_round: int | None = None  # overrides C if given (Part 1.2 uses 4)
    E: int = 5                # local epochs
    B: int | None = 20        # local batch size; None/0 -> full batch
    lr: float = 0.05
    seed: int = 0             # controls client sampling and local shuffling
    init_seed: int = 0        # controls initial weights
    weighting: str = "samples"  # "samples" (FedAvg) or "uniform" (ablation)
    eval_every: int = 1

    def m(self, K: int) -> int:
        if self.clients_per_round is not None:
            m = int(self.clients_per_round)
        else:
            if not (0 < self.C <= 1):
                raise ValueError("C must be in (0, 1]")
            m = int(round(self.C * K))
        return int(min(max(m, 1), K))  # at least one client, at most K


def client_seed(seed: int, rnd: int, cid: int) -> int:
    return (seed * 1_000_003 + rnd * 10_007 + cid) % (2 ** 31 - 1)


def local_train(model: MLP, flat_w: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
                E: int, B: int | None, lr: float, seed: int, trace: list | None = None) -> torch.Tensor:
    """Run E epochs of minibatch SGD from flat_w on (x, y); return new flat weights.

    Edge cases: empty dataset -> weights returned unchanged; B larger than the
    dataset or B in (None, 0) -> full-batch gradient descent; last partial batch
    is kept (no data dropped).
    """
    set_flat(model, flat_w)
    n = int(y.shape[0])
    if n == 0 or E == 0:
        return get_flat(model)
    bs = n if (B is None or B <= 0 or B >= n) else int(B)
    g = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    model.train()
    for ep in range(E):
        perm = torch.randperm(n, generator=g).to(x.device)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
            if trace is not None:
                trace.append(float(loss.detach()))
    return get_flat(model)


def aggregate(updates: list[tuple[torch.Tensor, int]], weighting: str = "samples",
              fallback: torch.Tensor | None = None) -> torch.Tensor:
    """Weighted average of client weight vectors.  Clients with n_k = 0 get zero
    weight; if every selected client is empty the previous global weights are kept."""
    if weighting == "samples":
        ws = np.array([n for _, n in updates], dtype=np.float64)
    elif weighting == "uniform":
        ws = np.array([1.0 if n > 0 else 0.0 for _, n in updates])
    else:
        raise ValueError(weighting)
    if ws.sum() <= 0:
        if fallback is None:
            raise ValueError("all selected clients are empty and no fallback given")
        return fallback.clone()
    ws = ws / ws.sum()
    out = torch.zeros_like(updates[0][0], dtype=torch.float64)
    for (w, _), a in zip(updates, ws):
        out += a * w.double()
    return out.float()


@torch.no_grad()
def evaluate(model: MLP, x: torch.Tensor, y: torch.Tensor, batch: int = 8192):
    """Return (sum of losses, number correct, n)."""
    model.eval()
    n = int(y.shape[0])
    if n == 0:
        return 0.0, 0, 0
    tot_loss, correct = 0.0, 0
    for s in range(0, n, batch):
        out = model(x[s:s + batch])
        tot_loss += float(F.cross_entropy(out, y[s:s + batch], reduction="sum"))
        correct += int((out.argmax(1) == y[s:s + batch]).sum())
    return tot_loss, correct, n


class PooledEval:
    """Aggregated metrics over ALL clients: the loss/accuracy of the global
    model on the union of the clients' local train (or val) sets, i.e. the
    sample-weighted average of per-client metrics."""

    def __init__(self, fd: FederatedData):
        self.xtr = torch.cat([c.x_train for c in fd.clients])
        self.ytr = torch.cat([c.y_train for c in fd.clients])
        self.xva = torch.cat([c.x_val for c in fd.clients])
        self.yva = torch.cat([c.y_val for c in fd.clients])

    def __call__(self, model):
        l1, c1, n1 = evaluate(model, self.xtr, self.ytr)
        l2, c2, n2 = evaluate(model, self.xva, self.yva)
        return dict(train_loss=l1 / n1, train_acc=c1 / n1, val_loss=l2 / n2, val_acc=c2 / n2)


@dataclass
class History:
    config: dict
    rounds: list = field(default_factory=list)
    train_loss: list = field(default_factory=list)
    train_acc: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    val_acc: list = field(default_factory=list)
    selected: list = field(default_factory=list)
    update_norm: list = field(default_factory=list)
    wall: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def log(self, rnd, metrics, t):
        self.rounds.append(rnd)
        for k in ("train_loss", "train_acc", "val_loss", "val_acc"):
            getattr(self, k).append(metrics[k])
        self.wall.append(t)

    def to_dict(self):
        return asdict(self)


def run_fedavg(fd: FederatedData, cfg: FedConfig, client_runner=None, callback=None,
               verbose: bool = False):
    """Serial FedAvg.  `client_runner(flat_w, cids, rnd)` may be supplied to run
    the local updates elsewhere (e.g. Ray actors); it must return a list of
    (flat_w_k, n_k) in the order of cids.  Returns (final flat weights, History)."""
    K = fd.num_clients
    m = cfg.m(K)
    rng = np.random.default_rng(cfg.seed)
    model = make_model(cfg.init_seed)
    w = get_flat(model)
    work = MLP()
    pooled = PooledEval(fd)
    hist = History(config=asdict(cfg))
    t0 = time.time()

    hist.log(0, pooled(model), 0.0)
    for rnd in range(1, cfg.rounds + 1):
        cids = sorted(rng.choice(K, size=m, replace=False).tolist())
        if client_runner is None:
            updates = []
            for cid in cids:
                c = fd.clients[cid]
                wk = local_train(work, w, c.x_train, c.y_train, cfg.E, cfg.B, cfg.lr,
                                 client_seed(cfg.seed, rnd, cid))
                updates.append((wk, c.n_train))
        else:
            updates = client_runner(w, cids, rnd)
        # divergence guard: a client whose local SGD blew up (inf/NaN weights, e.g.
        # lr too large for heavily perturbed inputs) is dropped from this round.
        finite = [bool(torch.isfinite(wk).all()) for wk, _ in updates]
        if not all(finite):
            hist.extra.setdefault("dropped_nonfinite", []).append(
                (rnd, [cid for cid, f in zip(cids, finite) if not f]))
            updates = [u for u, f in zip(updates, finite) if f] or [(w, 0)]
        w_new = aggregate(updates, cfg.weighting, fallback=w)
        if callback is not None:
            callback(rnd, w, w_new, cids, updates)
        hist.selected.append(cids)
        hist.update_norm.append(float((w_new - w).norm()))
        w = w_new
        if rnd % cfg.eval_every == 0 or rnd == cfg.rounds:
            set_flat(model, w)
            met = pooled(model)
            hist.log(rnd, met, time.time() - t0)
            if verbose and (rnd % 25 == 0 or rnd == cfg.rounds):
                print(f"  round {rnd:4d}  train_acc={met['train_acc']:.4f} "
                      f"val_acc={met['val_acc']:.4f}  val_loss={met['val_loss']:.4f}", flush=True)
    return w, hist


def test_accuracy(fd: FederatedData, w: torch.Tensor):
    """Held-out test evaluation (only called AFTER training is finished)."""
    model = MLP()
    set_flat(model, w)
    l, c, n = evaluate(model, fd.x_test, fd.y_test)
    return dict(test_loss=l / n, test_acc=c / n)
