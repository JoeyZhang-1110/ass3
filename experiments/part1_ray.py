"""Part 1.2: FedAvg with Ray actors, 4 clients per round.

Usage:  python -m experiments.part1_ray [--rounds 300] [--gpu 0.0]
  --gpu  GPU fraction reserved per client actor (0 = CPU only; must be <= 1).
Outputs: results/figures/p1ray_*.png, results/part1_ray_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from fl.data import build_federated
from fl.fedavg import FedConfig, run_fedavg, test_accuracy
from fl.ray_fedavg import init_ray, run_fedavg_ray
from fl.runner import FIG_DIR, ROOT
from fl import plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--gpu", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(1)

    E, lr = 5, 0.1
    p1 = os.path.join(ROOT, "results", "part1_summary.json")
    if os.path.exists(p1):
        b = json.load(open(p1))["best"]
        E, lr = b["E"], b["lr"]
    cfg = FedConfig(rounds=args.rounds, clients_per_round=4, E=E, B=20, lr=lr, seed=args.seed)
    fd = build_federated()

    init_ray(num_cpus=4, num_gpus=1 if (args.gpu > 0 and torch.cuda.is_available()) else 0)
    import ray
    res = ray.cluster_resources()
    t = time.time()
    w, hist, runner = run_fedavg_ray(fd, cfg, gpu_per_client=args.gpu, check_isolation=True, verbose=True)
    t_ray = time.time() - t
    test = test_accuracy(fd, w)

    # reference: identical configuration run serially in this process
    t = time.time()
    w_s, hist_s = run_fedavg(fd, cfg)
    t_serial = time.time() - t
    max_diff = float((w - w_s).abs().max())

    # concurrency of local training inside each round
    conc, train_spans = [], []
    for r in runner.timeline:
        spans = [a["train"] for a in r["actors"]]
        busy = sum(e - s for s, e in spans)
        union = max(e for _, e in spans) - min(s for s, _ in spans)
        conc.append(busy / union if union > 0 else 1.0)
        train_spans.append(busy)
    iso = hist.extra["isolation"]
    from ray.util.state import list_actors
    try:
        states = [a.state for a in list_actors(limit=10000)]
        alive_n = sum(s == "ALIVE" for s in states)
    except Exception:
        states, alive_n = [], None
    summary = dict(
        config=hist.config, cluster_resources={k: v for k, v in res.items() if not k.startswith("node")},
        test=test, final_train=float(np.mean(hist.train_acc[-10:])), final_val=float(np.mean(hist.val_acc[-10:])),
        wall_ray_s=t_ray, wall_serial_s=t_serial, max_abs_weight_diff_ray_vs_serial=max_diff,
        mean_training_concurrency=float(np.mean(conc)), median_round_s=float(np.median([r["end"] - r["start"] for r in runner.timeline])),
        isolation_checks=len(iso), isolation_all_ok=all(i["digest_ok"] for i in iso),
        distinct_worker_pids=len({i["pid"] for i in iso}), actors_alive_at_end=alive_n,
        actors_total_created=len(states),
    )
    plots.learning_curves([hist.to_dict()], os.path.join(FIG_DIR, "p1ray_curves.png"),
                          f"Ray FedAvg: 4 clients/round (one actor each), E={E}, B=20, lr={lr}")
    plots.ray_gantt(runner.timeline, os.path.join(FIG_DIR, "p1ray_gantt.png"))
    with open(os.path.join(ROOT, "results", "part1_ray_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(ROOT, "results", "logs", "ray_history.json"), "w") as f:
        json.dump(hist.to_dict(), f)
    print(json.dumps(summary, indent=2))
    ray.shutdown()


if __name__ == "__main__":
    main()
