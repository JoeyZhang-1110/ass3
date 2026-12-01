"""Part 2: Laplace input perturbation + FedAvg (C = 10%).

Usage:  python -m experiments.part2_dp [--rounds 300] [--seeds 3] [--workers 24]
Outputs: results/figures/p2_*.png, results/part2_summary.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from fl.data import load_raw
from fl.runner import run_many, cfg_dict, FIG_DIR, ROOT
from fl import plots

BS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--tune_seeds", type=int, default=3, help="seeds per (b, lr) in the lr-tuned sweep")
    ap.add_argument("--b_main", type=float, default=0.3, help="noise scale shown in the Part 2.1 learning-curve figure")
    args = ap.parse_args()
    S = list(range(args.seeds))

    E, lr = 5, 0.1
    p1 = os.path.join(ROOT, "results", "part1_summary.json")
    if os.path.exists(p1):
        b = json.load(open(p1))["best"]
        E, lr = b["E"], b["lr"]

    def last(h, k):
        return float(np.mean(h[k][-10:]))

    # (a) naive sweep: the Part-1 learning rate for every b  (tag "dp")
    # (b) fair sweep: for each b pick lr in LRS on the PERTURBED validation set
    #     (the only validation data a privacy-respecting client has)  (tag "dpt")
    # noise_seed differs per training seed so seeds also average over noise draws
    # small b: inputs barely change scale, so only lrs near the Part-1 optimum are
    # plausible; large b: E||x'||^2 grows ~1568 b^2 (see validation D6), so smaller lrs.
    LRS = sorted(set([0.003, 0.01, 0.03, 0.1, lr]))
    lr_grid = lambda b: [l for l in LRS if (l >= 0.03 if b <= 0.3 else l <= 0.1)]
    jobs = [(cfg_dict(rounds=args.rounds, C=0.1, E=E, B=20, lr=lr, seed=s),
             dict(noise_b=b, noise_seed=1000 * (s + 1)), "dp", True, True)
            for b in BS for s in S]
    # lr == Part-1 lr is exactly the naive run (same config/data) -> reuse its cache entry
    jobs += [(cfg_dict(rounds=args.rounds, C=0.1, E=E, B=20, lr=l, seed=s),
              dict(noise_b=b, noise_seed=1000 * (s + 1)), "dp" if l == lr else "dpt", True, True)
             for b in BS for l in lr_grid(b) for s in S[:args.tune_seeds]]
    allres = run_many(jobs, args.workers)
    naive = {b: [r for r in allres[:len(BS) * len(S)] if r["data"]["noise_b"] == b] for b in BS}
    tuned_all = allres[len(BS) * len(S):]
    lr_sel, by_b = {}, {}
    for b in BS:
        cand = {l: [r for r in tuned_all if r["data"]["noise_b"] == b and r["config"]["lr"] == l] for l in lr_grid(b)}
        score = {l: np.mean([last(h, "val_acc") if np.isfinite(last(h, "val_acc")) else -1 for h in hs])
                 for l, hs in cand.items()}
        lr_sel[b] = max(score, key=score.get)
        by_b[b] = cand[lr_sel[b]]

    tr = [[last(h, "train_acc") for h in by_b[b]] for b in BS]
    va = [[last(h, "val_acc") for h in by_b[b]] for b in BS]
    te = [[h["test"]["test_acc"] for h in by_b[b]] for b in BS]
    ctr = [[(h["clean_final"]["train_acc"] if "clean_final" in h else last(h, "train_acc")) for h in by_b[b]] for b in BS]
    cva = [[(h["clean_final"]["val_acc"] if "clean_final" in h else last(h, "val_acc")) for h in by_b[b]] for b in BS]
    naive_tab = {str(b): dict(train_acc_perturbed=float(np.mean([last(h, "train_acc") for h in naive[b]])),
                              test_acc=float(np.mean([h["test"]["test_acc"] for h in naive[b]])),
                              test_std=float(np.std([h["test"]["test_acc"] for h in naive[b]])),
                              max_train_loss=float(np.nanmax([np.nanmax(h["train_loss"]) for h in naive[b]])),
                              dropped_rounds=int(sum(len(h["extra"].get("dropped_nonfinite", [])) for h in naive[b])))
                 for b in BS}
    plots.acc_vs_noise(BS, [[last(h, "train_acc") for h in naive[b]] for b in BS],
                       [[h["test"]["test_acc"] for h in naive[b]] for b in BS],
                       [[h.get("clean_final", {}).get("train_acc", last(h, "train_acc")) for h in naive[b]] for b in BS],
                       os.path.join(FIG_DIR, "p2_acc_vs_noise_fixed_lr.png"), float("nan"),
                       title=f"Fixed lr={lr} for every b (no re-tuning): instability for large b")
    raw, (xt, yt) = load_raw()
    majority = float(np.bincount(yt, minlength=62).max() / len(yt))

    summary = dict(E=E, lr_part1=lr, lr_grid={str(b): lr_grid(b) for b in BS}, lr_selected={str(k): v for k, v in lr_sel.items()},
                   noise_scales=BS, majority_test=majority, naive_fixed_lr=naive_tab, per_b={})
    for i, b in enumerate(BS):
        summary["per_b"][str(b)] = dict(
            train_acc_perturbed=float(np.mean(tr[i])), train_std=float(np.std(tr[i])),
            val_acc_perturbed=float(np.mean(va[i])),
            train_acc_clean=float(np.mean(ctr[i])), val_acc_clean=float(np.mean(cva[i])),
            test_acc=float(np.mean(te[i])), test_std=float(np.std(te[i])),
            eps_pixel=(None if b == 0 else 1.0 / b), eps_image_L1=(None if b == 0 else 784.0 / b),
            snr_noise_std=float(np.sqrt(2) * b))

    main_b = args.b_main if args.b_main in BS else BS[4]
    plots.learning_curves(by_b[main_b], os.path.join(FIG_DIR, "p2_curves_b%.2f.png" % main_b),
                          f"FedAvg on Laplace-perturbed local data, b={main_b}, C=10%, E={E}, lr={lr_sel[main_b]} "
                          f"(test acc {np.mean(te[BS.index(main_b)]):.3f})")
    plots.sweep_curves({f"b={b:g}": by_b[b] for b in [0.0, 0.1, 0.3, 0.75, 1.5, 3.0]},
                       os.path.join(FIG_DIR, "p2_curves_all_b.png"),
                       "Aggregated accuracy on the (perturbed) local data for several noise scales")
    plots.acc_vs_noise(BS, tr, te, ctr, os.path.join(FIG_DIR, "p2_acc_vs_noise.png"), majority)
    plots.per_class_vs_noise(BS, [by_b[b][0]["test_per_class"] for b in BS], os.path.join(FIG_DIR, "p2_per_class_vs_noise.png"))
    plots.privacy_utility(BS, te, os.path.join(FIG_DIR, "p2_privacy_utility.png"))
    x0, y0 = raw[7]
    pick = [int(np.where(y0 == c)[0][0]) for c in [3, 7] if (y0 == c).any()] + \
           [int(np.where(y0 >= 10)[0][0]), int(np.where(y0 >= 36)[0][0])]
    plots.noise_gallery([x0[i] for i in pick], [y0[i] for i in pick], [0, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0],
                        os.path.join(FIG_DIR, "p2_noise_gallery.png"))
    with open(os.path.join(ROOT, "results", "part2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
