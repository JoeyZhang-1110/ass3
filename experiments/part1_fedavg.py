"""Part 1.1: data description, FedAvg baseline, C x E sweep, lr sweep, final test.

Usage:  python -m experiments.part1_fedavg [--rounds 300] [--workers 16]
Outputs: results/figures/p1_*.png, results/part1_summary.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from fl.data import build_federated, load_raw, NUM_CLASSES, class_name
from fl.runner import run_many, cfg_dict, FIG_DIR, ROOT
from fl import plots


def describe_data():
    raw, (xt, yt) = load_raw()
    sizes = np.array([len(y) for _, y in raw])
    counts = np.stack([np.bincount(y, minlength=NUM_CLASSES) for _, y in raw])  # K x 62
    overall = counts.sum(0)
    users = [int(np.argmin(sizes)), int(np.argsort(sizes)[len(sizes) // 2]), int(np.argmax(sizes)), 7, 42]
    users = list(dict.fromkeys(users))[:5]
    info = dict(
        num_clients=len(raw), total_train_samples=int(sizes.sum()), test_samples=int(len(yt)),
        client_size=dict(min=int(sizes.min()), max=int(sizes.max()), mean=float(sizes.mean()),
                         median=float(np.median(sizes)), std=float(sizes.std())),
        group_share=dict(digits=float(overall[:10].sum() / overall.sum()),
                         upper=float(overall[10:36].sum() / overall.sum()),
                         lower=float(overall[36:].sum() / overall.sum())),
        most_common=[(class_name(c), int(overall[c])) for c in np.argsort(-overall)[:5]],
        least_common=[(class_name(c), int(overall[c])) for c in np.argsort(overall)[:5]],
        classes_per_client=dict(min=int((counts > 0).sum(1).min()), max=int((counts > 0).sum(1).max()),
                                mean=float((counts > 0).sum(1).mean())),
        chosen_users={int(u): dict(n=int(sizes[u]), n_classes=int((counts[u] > 0).sum()),
                                   digits=float(counts[u, :10].sum() / sizes[u]),
                                   top=[(class_name(c), int(counts[u, c])) for c in np.argsort(-counts[u])[:3]])
                      for u in users},
        majority_class_rate_train=float(overall.max() / overall.sum()),
        majority_class_rate_test=float(np.bincount(yt, minlength=62).max() / len(yt)),
    )
    # how non-IID: mean total-variation distance of client label dist. to global
    p_glob = overall / overall.sum()
    tv = 0.5 * np.abs(counts / counts.sum(1, keepdims=True) - p_glob).sum(1)
    info["label_tv_to_global"] = dict(mean=float(tv.mean()), min=float(tv.min()), max=float(tv.max()))
    plots.data_distribution(counts, overall, users, sizes, os.path.join(FIG_DIR, "p1_data_distribution.png"))
    plots.client_class_heatmap(counts, os.path.join(FIG_DIR, "p1_client_class_heatmap.png"))
    plots.sample_images(raw, users, os.path.join(FIG_DIR, "p1_sample_images.png"))
    return info


def final_val(h, last=10):
    return float(np.mean(h["val_acc"][-last:])), float(np.mean(h["train_acc"][-last:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    R, S = args.rounds, list(range(args.seeds))
    summary = dict(data=describe_data())
    data_kw = dict(noise_b=0.0)

    # --- learning-rate sweep (C=0.1, E=5, B=20) selected on validation accuracy
    lrs = [0.01, 0.03, 0.1, 0.3]
    jobs = [(cfg_dict(rounds=R, C=0.1, E=5, B=20, lr=lr, seed=s), data_kw, "lr", False, False)
            for lr in lrs for s in S]
    res = run_many(jobs, args.workers)
    lr_tab = {}
    for lr in lrs:
        hs = [r for r in res if r["config"]["lr"] == lr]
        v = [final_val(h) for h in hs]
        lr_tab[lr] = dict(val=float(np.mean([a for a, _ in v])), val_std=float(np.std([a for a, _ in v])),
                          train=float(np.mean([b for _, b in v])))
    summary["lr_sweep"] = lr_tab
    lr_best = max(lr_tab, key=lambda k: lr_tab[k]["val"])
    plots.sweep_curves({f"lr={lr}": [r for r in res if r["config"]["lr"] == lr] for lr in lrs},
                       os.path.join(FIG_DIR, "p1_lr_sweep.png"), "Learning-rate sweep (C=0.1, E=5, B=20)")

    # --- C x E sweep (B=20, best lr)
    Cs, Es = [0.02, 0.05, 0.1], [1, 5, 10, 20]
    jobs = [(cfg_dict(rounds=R, C=C, E=E, B=20, lr=lr_best, seed=s), data_kw, "ce", False, False)
            for C in Cs for E in Es for s in S]
    res = run_many(jobs, args.workers)
    grid = {}
    for C in Cs:
        for E in Es:
            hs = [r for r in res if r["config"]["C"] == C and r["config"]["E"] == E]
            v = [final_val(h) for h in hs]
            # rounds to reach 70% val acc (communication efficiency)
            r70 = []
            for h in hs:
                idx = [i for i, a in enumerate(h["val_acc"]) if a >= 0.70]
                r70.append(h["rounds"][idx[0]] if idx else None)
            grid[f"C={C},E={E}"] = dict(C=C, E=E, val=float(np.mean([a for a, _ in v])),
                                        val_std=float(np.std([a for a, _ in v])),
                                        train=float(np.mean([b for _, b in v])),
                                        train_std=float(np.std([b for _, b in v])),
                                        rounds_to_70=r70)
    summary["CE_grid"] = grid
    summary["lr_best"] = lr_best
    plots.ce_grid(grid, Cs, Es, os.path.join(FIG_DIR, "p1_CE_grid.png"))
    plots.ce_curves(res, Cs, Es, os.path.join(FIG_DIR, "p1_CE_curves.png"))

    # --- best hyper-parameters (validation only), then the ONLY test evaluation
    best_key = max(grid, key=lambda k: grid[k]["val"])
    C_b, E_b = grid[best_key]["C"], grid[best_key]["E"]
    summary["best"] = dict(C=C_b, E=E_b, B=20, lr=lr_best)
    jobs = [(cfg_dict(rounds=R, C=C_b, E=E_b, B=20, lr=lr_best, seed=s), data_kw, "best", True, False) for s in S]
    best = run_many(jobs, args.workers)
    summary["best"]["test_acc"] = [b["test"]["test_acc"] for b in best]
    summary["best"]["test_acc_mean"] = float(np.mean(summary["best"]["test_acc"]))
    summary["best"]["final_val"] = [final_val(b)[0] for b in best]
    summary["best"]["final_train"] = [final_val(b)[1] for b in best]

    # --- required configuration C = 10% (with the chosen E, lr): curves + test
    jobs = [(cfg_dict(rounds=R, C=0.1, E=E_b, B=20, lr=lr_best, seed=s), data_kw, "c10", True, False) for s in S]
    c10 = run_many(jobs, args.workers)
    summary["C10"] = dict(E=E_b, lr=lr_best, test_acc=[b["test"]["test_acc"] for b in c10],
                          final_val=[final_val(b)[0] for b in c10], final_train=[final_val(b)[1] for b in c10])
    plots.learning_curves(c10, os.path.join(FIG_DIR, "p1_curves_C10.png"),
                          f"FedAvg, C=10% (10 clients/round), E={E_b}, B=20, lr={lr_best} (mean ± std over {len(S)} seeds)")
    plots.participation_raster(c10[0], 100, os.path.join(FIG_DIR, "p1_participation.png"))
    plots.per_class_test(best[0]["test_per_class"], os.path.join(FIG_DIR, "p1_per_class_test.png"))

    with open(os.path.join(ROOT, "results", "part1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("lr_sweep", "best", "C10")}, indent=2))


if __name__ == "__main__":
    main()
