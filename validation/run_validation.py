"""Validation experiments: does the implementation behave as theory predicts?

Each test states a PREDICTION before running, measures the corresponding
quantity, and reports PASS/FAIL against an explicit tolerance.  Run all:

    python -m validation.run_validation            # everything (~15 min on 24 cores)
    python -m validation.run_validation --only T1 D1   # a subset

Results: results/validation.json and results/figures/v_*.png
See validation/README.md for what every test does and why it validates.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F

from fl.data import (build_federated, split_indices, laplace_noise, load_raw, preprocess,
                     FederatedData, ClientData)
from fl.fedavg import (FedConfig, run_fedavg, local_train, aggregate, client_seed, PooledEval,
                       test_accuracy, evaluate)
from fl.model import MLP, make_model, get_flat, set_flat
from fl.runner import FIG_DIR, ROOT
from fl import plots
from fl.plots import plt, SERIES, INK2

RESULTS = {}


def ks_laplace(x, b):
    """One-sample Kolmogorov-Smirnov test against Lap(0, b) (numpy only).
    Returns (D, asymptotic p-value)."""
    x = np.sort(np.asarray(x, dtype=np.float64)); n = len(x)
    cdf = np.where(x < 0, 0.5 * np.exp(x / b), 1 - 0.5 * np.exp(-x / b))
    D = max((np.arange(1, n + 1) / n - cdf).max(), (cdf - np.arange(n) / n).max())
    lam = (np.sqrt(n) + 0.12 + 0.11 / np.sqrt(n)) * D
    k = np.arange(1, 101)
    p = float(np.clip(2 * np.sum((-1) ** (k - 1) * np.exp(-2 * k * k * lam * lam)), 0, 1))
    return D, p


def record(tid, name, prediction, measured, passed, **extra):
    RESULTS[tid] = dict(name=name, prediction=prediction, measured=measured, passed=bool(passed), **extra)
    tag = "PASS" if passed else "FAIL"
    print(f"[{tag}] {tid} {name}\n       predicted: {prediction}\n       measured : {measured}", flush=True)


def pooled_train(fd):
    return torch.cat([c.x_train for c in fd.clients]), torch.cat([c.y_train for c in fd.clients])


# =========================================================== Part 1: FedAvg
def T1_fedavg_equals_centralized_gd():
    """With C=1 (all clients), E=1 and full-batch local GD, one FedAvg round is
    EXACTLY one full-batch GD step on the pooled data, because
    sum_k n_k/n * (w - lr*grad_k) = w - lr * grad_pooled.  Uniform weighting breaks this."""
    fd = build_federated()
    X, Y = pooled_train(fd)
    out = {}
    for rounds in (1, 5):
        cfg = FedConfig(rounds=rounds, C=1.0, E=1, B=None, lr=0.5, eval_every=rounds)
        w_fed, _ = run_fedavg(fd, cfg)
        m = make_model(0)
        opt = torch.optim.SGD(m.parameters(), lr=0.5)
        for _ in range(rounds):
            opt.zero_grad(); F.cross_entropy(m(X), Y).backward(); opt.step()
        out[f"max|w_fedavg - w_GD| after {rounds} round(s)"] = float((w_fed - get_flat(m)).abs().max())
        cfg_u = FedConfig(rounds=rounds, C=1.0, E=1, B=None, lr=0.5, weighting="uniform", eval_every=rounds)
        w_u, _ = run_fedavg(fd, cfg_u)
        out[f"max|w_uniform - w_GD| after {rounds} round(s)"] = float((w_u - get_flat(m)).abs().max())
    ok = all(v < 1e-5 for k, v in out.items() if "fedavg" in k) and all(v > 1e-4 for k, v in out.items() if "uniform" in k)
    record("T1", "FedAvg(C=1,E=1,B=inf) == centralized full-batch GD",
           "sample-weighted FedAvg matches GD to float precision (<1e-5); uniform weighting does not (>1e-4)",
           out, ok)


def T2_no_learning_identity():
    """lr = 0 or E = 0: clients return the global model, so the server model never moves."""
    fd = build_federated()
    res = {}
    for kw in (dict(lr=0.0), dict(E=0)):
        cfg = FedConfig(rounds=5, **{**dict(C=0.1, E=5, lr=0.1), **kw})
        w, h = run_fedavg(fd, cfg)
        res[str(kw)] = dict(max_dw=float((w - get_flat(make_model(0))).abs().max()),
                            val_acc_range=float(max(h.val_acc) - min(h.val_acc)))
    ok = all(v["max_dw"] == 0 and v["val_acc_range"] == 0 for v in res.values())
    record("T2", "No-learning identity (lr=0 or E=0)", "weights and metrics exactly constant", res, ok)


def T3_test_set_isolation():
    """Replace the test set by NaNs: if test data were used anywhere in training,
    the trained weights would change (or become NaN)."""
    fd = build_federated()
    cfg = FedConfig(rounds=20, C=0.1, E=5, lr=0.1)
    w1, h1 = run_fedavg(fd, cfg)
    fd2 = deepcopy(fd)
    fd2.x_test = torch.full_like(fd2.x_test, float("nan"))
    fd2.y_test = torch.randint(0, 62, fd2.y_test.shape)
    w2, h2 = run_fedavg(fd2, cfg)
    d = float((w1 - w2).abs().max())
    record("T3", "Test data never touches training",
           "weights bit-identical when the test set is replaced by NaN garbage",
           dict(max_abs_diff=d, val_acc_equal=h1.val_acc == h2.val_acc), d == 0 and h1.val_acc == h2.val_acc)


def _job_shuffled(args):
    torch.set_num_threads(1)
    rounds, lr, E = args
    fd = build_federated()
    g = np.random.default_rng(0)
    for c in fd.clients:
        c.y_train = c.y_train[torch.from_numpy(g.permutation(c.n_train))]
    _, h = run_fedavg(fd, FedConfig(rounds=rounds, C=0.1, E=E, lr=lr))
    return h.to_dict()


def T4_label_shuffle_control(lr, E):
    """Shuffle labels inside each client's train set: there is no signal left, so
    validation accuracy must fall to the majority-class rate (~5.8%) while
    training accuracy may only slightly exceed it (a 128-unit MLP that sees each
    client rarely cannot memorise 25k random labels)."""
    h = _job_shuffled((150, lr, E))
    fd = build_federated()
    yv = torch.cat([c.y_val for c in fd.clients]).numpy()
    maj = np.bincount(yv, minlength=62).max() / len(yv)
    v = float(np.mean(h["val_acc"][-10:]))
    record("T4", "Label-shuffle negative control",
           f"val acc collapses to about the majority rate {maj:.3f} (we require < {maj + 0.03:.3f})",
           dict(final_val_acc=v, final_train_acc=float(np.mean(h["train_acc"][-10:]))), v < maj + 0.03)
    return h


def _job_iid(args):
    torch.set_num_threads(1)
    iid, E, lr, rounds, seed = args
    fd = build_federated()
    if iid:
        X, Y = pooled_train(fd)
        perm = torch.from_numpy(np.random.default_rng(0).permutation(len(Y)))
        X, Y = X[perm], Y[perm]
        s = 0
        for c in fd.clients:
            n = c.n_train
            c.x_train, c.y_train = X[s:s + n], Y[s:s + n]
            s += n
    _, h = run_fedavg(fd, FedConfig(rounds=rounds, C=0.1, E=E, lr=lr, seed=seed))
    return dict(iid=iid, E=E, seed=seed, h=h.to_dict())


def T5_iid_vs_noniid(lr, pool):
    """Client drift: the natural writer-partition is non-IID.  Re-partitioning the
    SAME pooled training samples IID (same n_k per client) removes drift, so the
    IID federation should reach higher validation accuracy, and the gap should be
    larger for many local epochs (E=20) than for E=1."""
    jobs = [(iid, E, lr, 200, s) for iid in (False, True) for E in (1, 20) for s in (0, 1)]
    res = list(pool.map(_job_iid, jobs))
    tab = {}
    for iid in (False, True):
        for E in (1, 20):
            hs = [r["h"] for r in res if r["iid"] == iid and r["E"] == E]
            tab[f"{'IID' if iid else 'non-IID'} E={E}"] = float(np.mean([np.mean(h['val_acc'][-10:]) for h in hs]))
    gap1 = tab["IID E=1"] - tab["non-IID E=1"]
    gap20 = tab["IID E=20"] - tab["non-IID E=20"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, (iid, E) in enumerate([(False, 1), (True, 1), (False, 20), (True, 20)]):
        hs = [r["h"] for r in res if r["iid"] == iid and r["E"] == E]
        ax.plot(hs[0]["rounds"], np.mean([h["val_acc"] for h in hs], 0), color=SERIES[i // 2 * 2 + (1 if iid else 0)],
                ls="-" if iid else "--", label=f"{'IID' if iid else 'non-IID (writers)'}, E={E}")
    ax.set_xlabel("communication round"); ax.set_ylabel("aggregated validation accuracy")
    ax.set_title("T5: same samples, IID vs. natural non-IID partition"); ax.legend()
    plots._save(fig, os.path.join(FIG_DIR, "v_T5_iid_vs_noniid.png"))
    record("T5", "Client drift: IID re-partition vs natural non-IID",
           "IID >= non-IID for both E, and the gap is larger at E=20 than at E=1",
           dict(final_val=tab, gap_E1=gap1, gap_E20=gap20), gap1 >= -0.005 and gap20 >= -0.005 and gap20 > gap1)


def T6_first_rounds_trace(lr, E):
    """Isolate the first 10 rounds and look inside: who was picked, what local
    losses did each client see (first vs last minibatch), how big was the
    update, how did the global metrics react.  Also re-implements the round
    loop by hand and checks it reproduces run_fedavg exactly."""
    fd = build_federated()
    cfg = FedConfig(rounds=10, C=0.1, E=E, lr=lr)
    rng = np.random.default_rng(cfg.seed)
    m = make_model(0); w = get_flat(m); work = MLP(); pooled = PooledEval(fd)
    rows, snaps = [], dict(global_=[w.clone()], clients=[])
    for rnd in range(1, 11):
        cids = sorted(rng.choice(100, size=10, replace=False).tolist())
        ups, losses = [], []
        for cid in cids:
            c = fd.clients[cid]; tr = []
            wk = local_train(work, w, c.x_train, c.y_train, E, cfg.B, lr, client_seed(cfg.seed, rnd, cid), trace=tr)
            ups.append((wk, c.n_train)); losses.append((tr[0], tr[-1]))
        w_new = aggregate(ups)
        cl_norm = [float((wk - w).norm()) for wk, _ in ups]
        snaps["clients"].append([wk.clone() for wk, _ in ups])
        set_flat(m, w_new); met = pooled(m)
        cos = []
        dg = w_new - w
        for wk, _ in ups:
            d = wk - w
            cos.append(float(torch.dot(d, dg) / (d.norm() * dg.norm() + 1e-12)))
        rows.append(dict(round=rnd, clients=cids, local_loss_first=float(np.mean([a for a, _ in losses])),
                         local_loss_last=float(np.mean([b for _, b in losses])),
                         client_update_norm=float(np.mean(cl_norm)), global_update_norm=float(dg.norm()),
                         mean_cos_client_vs_global=float(np.mean(cos)), **met))
        w = w_new; snaps["global_"].append(w.clone())
    w_ref, _ = run_fedavg(fd, cfg)
    same = float((w - w_ref).abs().max())
    # drift PCA figure (non-standard)
    G = torch.stack(snaps["global_"]).numpy()
    Cl = np.concatenate([torch.stack(c).numpy() for c in snaps["clients"]])
    A = np.concatenate([G, Cl]); mu = A.mean(0)
    U, S, Vt = np.linalg.svd(A - mu, full_matrices=False)
    P = lambda Z: (Z - mu) @ Vt[:2].T
    g2 = P(G)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    cmap = plt.get_cmap("viridis")
    for r, cl in enumerate(snaps["clients"]):
        c2 = P(torch.stack(cl).numpy())
        col = cmap(r / 9)
        for p in c2:
            ax.annotate("", xy=p, xytext=g2[r], arrowprops=dict(arrowstyle="-|>", color=col, lw=0.6, alpha=0.6))
        ax.scatter(c2[:, 0], c2[:, 1], s=10, color=col, zorder=3)
    ax.plot(g2[:, 0], g2[:, 1], color="#191919", lw=2, marker="o", ms=5, zorder=4, label="global model w_t")
    for r in range(0, 11, 2):
        ax.annotate(f"t={r}", g2[r], textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel(f"PC1 ({S[0]**2 / (S**2).sum():.0%} var)"); ax.set_ylabel(f"PC2 ({S[1]**2 / (S**2).sum():.0%} var)")
    ax.set_title("Client drift in weight space: arrows = local updates of the 10 sampled clients,\n"
                 "black = FedAvg average (colour = round 1..10)")
    ax.legend(loc="best")
    plots._save(fig, os.path.join(FIG_DIR, "v_T6_drift_pca.png"))
    ok = same == 0 and all(r["local_loss_last"] < r["local_loss_first"] for r in rows) \
        and rows[-1]["val_acc"] > rows[0]["val_acc"] and all(r["global_update_norm"] < r["client_update_norm"] for r in rows)
    record("T6", "First 10 rounds, step by step",
           "every client's local loss falls; global step shorter than the average client step (averaging "
           "cancels drift); val acc rises; hand-written loop == run_fedavg",
           dict(hand_loop_vs_run_fedavg_maxdiff=same, table=rows), ok)


def _job_central(args):
    torch.set_num_threads(1)
    lr, epochs = args
    fd = build_federated()
    X, Y = pooled_train(fd)
    pooled = PooledEval(fd)
    m = make_model(0); w = get_flat(m); work = MLP()
    hist = []
    for ep in range(epochs):
        w = local_train(work, w, X, Y, 1, 20, lr, 10_000 + ep)
        set_flat(m, w); hist.append(pooled(m))
    one = fd.clients[7]
    w1 = local_train(work, get_flat(make_model(0)), one.x_train, one.y_train, 300, 20, lr, 3)
    set_flat(m, w1)
    l, c, n = evaluate(m, one.x_train, one.y_train); l2, c2, n2 = evaluate(m, one.x_val, one.y_val)
    _, cg, ng = evaluate(m, torch.cat([c.x_val for c in fd.clients]), torch.cat([c.y_val for c in fd.clients]))
    return dict(central=hist, single=dict(train_acc=c / n, own_val_acc=c2 / n2, global_val_acc=cg / ng))


def T7_centralized_upper_bound_and_capacity(lr, fed_final_val, pool):
    """(a) A single client trained alone for 300 epochs should memorise its data
    (train acc ~ 1) but generalise poorly to other writers -> collaboration is
    needed.  (b) Centralised SGD on the pooled data is the natural upper bound:
    FedAvg should come close (within a few points) but not exceed it by much."""
    r = pool.submit(_job_central, (lr, 60)).result()
    cen = r["central"]
    best_c = max(h["val_acc"] for h in cen)
    single = r["single"]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(range(1, len(cen) + 1), [h["val_acc"] for h in cen], color=SERIES[0], label="centralised SGD, val")
    ax.plot(range(1, len(cen) + 1), [h["train_acc"] for h in cen], color=SERIES[0], ls=":", label="centralised SGD, train")
    ax.axhline(fed_final_val, color=SERIES[1], label=f"FedAvg final val ({fed_final_val:.3f})")
    ax.axhline(single["global_val_acc"], color=SERIES[4], label=f"one client alone, val on all writers ({single['global_val_acc']:.3f})")
    ax.set_xlabel("epoch over pooled data"); ax.set_ylabel("accuracy"); ax.legend(fontsize=7)
    ax.set_title("T7: reference points (upper bound and lower bound)")
    plots._save(fig, os.path.join(FIG_DIR, "v_T7_bounds.png"))
    ok = single["train_acc"] > 0.97 and single["global_val_acc"] < fed_final_val - 0.15 and \
        fed_final_val <= best_c + 0.01 and fed_final_val >= best_c - 0.08
    record("T7", "Capacity & bounds (single client / centralised)",
           "single client: train>0.97 but much worse on other writers; FedAvg within 8 pts below centralised best",
           dict(single_client=single, centralised_best_val=best_c, fedavg_final_val=fed_final_val), ok)


def _job_lr(args):
    torch.set_num_threads(1)
    lr = args
    fd = build_federated()
    _, h = run_fedavg(fd, FedConfig(rounds=60, C=0.1, E=5, lr=lr))
    return lr, h.to_dict()


def T8_lr_stability(pool):
    """SGD theory: too small lr -> slow progress; too large -> divergence/plateau
    near chance.  We predict an inverted-U of accuracy after 60 rounds vs lr."""
    lrs = [0.001, 0.01, 0.1, 0.5, 2.0, 8.0]
    res = dict(pool.map(_job_lr, lrs))
    acc = {lr: float(res[lr]["val_acc"][-1]) for lr in lrs}
    loss = {lr: float(res[lr]["val_loss"][-1]) for lr in lrs}
    best = max(acc, key=acc.get)
    ok = acc[0.001] < acc[best] - 0.2 and acc[8.0] < acc[best] - 0.2 and best in (0.1, 0.5)
    record("T8", "Learning-rate stability sweep (60 rounds)",
           "inverted U: lr=0.001 barely learns, lr=8 diverges, best lr in [0.1,0.5]",
           dict(val_acc=acc, val_loss=loss), ok)


def T9_participation_variance():
    """Partial participation adds sampling noise to the aggregate.  With m clients
    per round the round-to-round fluctuation of the global metric should shrink
    as m grows (roughly like 1/sqrt(m)).  Uses the logs written by Part 1."""
    import glob
    out = {}
    for p in glob.glob(os.path.join(ROOT, "results", "logs", "ce_*.json")):
        h = json.load(open(p)); c = h["config"]
        if c["E"] != 5:
            continue
        v = np.array(h["val_acc"][150:])
        out.setdefault(c["C"], []).append(float(np.std(np.diff(v))))
    if not out:
        record("T9", "Participation variance", "requires Part 1 logs", "skipped", False); return
    tab = {f"C={C} (m={int(round(C*100))})": float(np.mean(v)) for C, v in sorted(out.items())}
    vals = [np.mean(out[C]) for C in sorted(out)]
    ms = [round(C * 100) for C in sorted(out)]
    pred = {f"m={m}": float(vals[0] * np.sqrt(ms[0] / m)) for m in ms}
    ok = all(vals[i] > vals[i + 1] for i in range(len(vals) - 1))
    record("T9", "Participation noise vs C",
           f"std of round-to-round val-acc change decreases with m, ~1/sqrt(m): {pred}", tab, ok)


def T10_reproducibility():
    fd = build_federated()
    cfg = FedConfig(rounds=15, C=0.1, E=5, lr=0.1)
    w1, _ = run_fedavg(fd, cfg); w2, _ = run_fedavg(fd, cfg)
    w3, _ = run_fedavg(fd, FedConfig(rounds=15, C=0.1, E=5, lr=0.1, seed=1))
    record("T10", "Reproducibility", "same seed -> identical weights; different seed -> different weights",
           dict(same_seed_diff=float((w1 - w2).abs().max()), other_seed_diff=float((w1 - w3).abs().max())),
           (w1 - w2).abs().max() == 0 and (w1 - w3).abs().max() > 0)


# =========================================================== Ray
def R1_ray_equivalence_and_isolation():
    """Ray actors must (a) give bit-identical weights to the serial code (same
    per-client seeds), (b) hold only their own client's data, (c) be killed at
    the end of each round, and (d) actually run concurrently."""
    from fl.ray_fedavg import init_ray, run_fedavg_ray
    import ray
    init_ray(num_cpus=4)
    fd = build_federated()
    cfg = FedConfig(rounds=6, clients_per_round=4, E=5, lr=0.1)
    free_cpu = []   # CPUs available right after each round -> 4.0 iff all actors were released
    cb = lambda *a: (time.sleep(0.5), free_cpu.append(ray.available_resources().get("CPU", 0.0)))
    w_r, h_r, runner = run_fedavg_ray(fd, cfg, check_isolation=True, callback=cb)
    w_s, _ = run_fedavg(fd, cfg)
    time.sleep(2)
    conc = []
    for r in runner.timeline:
        sp = [a["train"] for a in r["actors"]]
        conc.append(sum(e - s for s, e in sp) / (max(e for _, e in sp) - min(s for s, _ in sp)))
    iso = h_r.extra["isolation"]
    meas = dict(max_abs_diff=float((w_r - w_s).abs().max()), digest_checks=len(iso),
                all_digests_match_own_client=all(i["digest_ok"] for i in iso),
                actors_created=len(iso), distinct_actor_processes=len({(i["round"], i["pid"]) for i in iso}),
                free_cpus_after_each_round=free_cpu,
                mean_concurrency=float(np.mean(conc)))
    ray.shutdown()
    ok = meas["max_abs_diff"] == 0 and meas["all_digests_match_own_client"] and meas["actors_created"] == 24 \
        and all(c == 4.0 for c in free_cpu) and meas["mean_concurrency"] > 1.5
    record("R1", "Ray == serial, data isolation, actor lifecycle, concurrency",
           "diff=0; 24 actors (4x6) each holding only its client's data; all 4 CPUs free again after every round (actors released); concurrency>1.5",
           meas, ok)


# =========================================================== Part 2: DP
def D1_laplace_sampler():
    """Moments and distribution of the noise generator vs the Laplace law:
    E=0, Var=2b^2, E|x|=b, KS test against Lap(0,b); neighbouring pixels uncorrelated."""
    rng = np.random.default_rng(0)
    out, ok = {}, True
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, b in zip(axes, [0.1, 0.5, 2.0]):
        e = laplace_noise((20000, 28, 28), b, rng).reshape(-1)
        ks = ks_laplace(e[:200000], b)
        # 100 independent KS tests on chunks of 10k: under H0 p-values are U(0,1)
        ps = np.array([ks_laplace(e[i * 10000:(i + 1) * 10000], b)[1] for i in range(100)])
        img = e[:784 * 20000].reshape(-1, 784)
        corr = float(np.corrcoef(img[:, 400], img[:, 401])[0, 1])
        out[f"b={b}"] = dict(mean=float(e.mean()), var=float(e.var()), var_theory=2 * b * b,
                             mean_abs=float(np.abs(e).mean()), ks_D=float(ks[0]), ks_p_200k=float(ks[1]), chunk_p_mean=float(ps.mean()),
                             chunk_frac_p_below_0p05=float((ps < 0.05).mean()), adj_pixel_corr=corr)
        ok &= abs(e.mean()) < 0.01 * b + 1e-3 and abs(e.var() / (2 * b * b) - 1) < 0.01 and \
            abs(np.abs(e).mean() / b - 1) < 0.01 and 0.4 < ps.mean() < 0.6 and (ps < 0.05).mean() <= 0.12 \
            and abs(corr) < 0.01
        xs = np.linspace(-6 * b, 6 * b, 300)
        ax.hist(e[:400000], bins=150, range=(-6 * b, 6 * b), density=True, color=SERIES[0], alpha=0.55, label="sampled")
        ax.plot(xs, np.exp(-np.abs(xs) / b) / (2 * b), color=SERIES[1], lw=1.5, label="Lap(x|b) pdf")
        ax.set_yscale("log"); ax.set_title(f"b = {b}"); ax.set_xlabel("noise value")
    axes[0].legend(fontsize=7); axes[0].set_ylabel("density (log)")
    fig.suptitle("D1: sampled noise vs. theoretical Laplace density (straight lines on a log axis = Laplace tails)", fontsize=9)
    plots._save(fig, os.path.join(FIG_DIR, "v_D1_laplace.png"))
    z = laplace_noise((5, 28, 28), 0.0, rng)
    try:
        laplace_noise((1,), -1.0, rng); neg = "no error"
    except ValueError:
        neg = "ValueError raised"
    out["b=0"] = dict(all_zero=bool((z == 0).all())); out["b=-1"] = neg
    record("D1", "Laplace noise generator", "mean 0, var 2b^2 (±1%), E|x|=b (±1%); KS p-values over 100 chunks ~U(0,1) (mean in [0.4,0.6], <=12% below 0.05); |corr|<0.01; "
           "b=0 gives exact zeros; b<0 rejected", out, ok and out["b=0"]["all_zero"] and neg == "ValueError raised")


def D2_zero_noise_identity():
    """b=0 must be bit-identical to the clean pipeline, and the deviation from the
    clean model must shrink continuously as b -> 0 (no discontinuity/bug in the
    noisy path).  Reference scale: weight difference between two training seeds."""
    cfg = FedConfig(rounds=10, C=0.1, E=5, lr=0.1)
    wc, hc = run_fedavg(build_federated(), cfg)
    w_seed, _ = run_fedavg(build_federated(), FedConfig(rounds=10, C=0.1, E=5, lr=0.1, seed=1))
    seed_diff = float((wc - w_seed).abs().max())
    dev, dacc = {}, {}
    for b in (0.0, 1e-6, 1e-4, 1e-2, 1e-1):
        w, h = run_fedavg(build_federated(noise_b=b), cfg)
        dev[b] = float((w - wc).abs().max()); dacc[b] = float(abs(h.val_acc[-1] - hc.val_acc[-1]))
    bs = [1e-6, 1e-4, 1e-2, 1e-1]
    ok = dev[0.0] == 0 and all(dev[bs[i]] < dev[bs[i + 1]] for i in range(3)) and dev[1e-6] < 0.05 * seed_diff
    record("D2", "Continuity at b=0",
           "b=0 bit-identical to clean; deviation grows monotonically with b; at b=1e-6 it is <5% of the seed-to-seed difference",
           dict(max_weight_dev=dev, val_acc_dev=dacc, seed_to_seed_weight_diff=seed_diff), ok)


def D3_split_and_test_invariance():
    """The noise must touch only local data: test set identical for every b, and the
    train/val split identical (same sample ids) so a b-sweep is a controlled experiment.
    Also: changing b changes the noise magnitude but not the 'shape' (same seed -> X'_b - X = (b/b0)(X'_b0 - X))."""
    a = build_federated(noise_b=0.0); b = build_federated(noise_b=0.5, noise_seed=7); c = build_federated(noise_b=1.0, noise_seed=7)
    same_test = bool(torch.equal(a.x_test, b.x_test) and torch.equal(a.y_test, c.y_test))
    same_labels = all(torch.equal(x.y_train, y.y_train) for x, y in zip(a.clients, b.clients))
    d05 = b.clients[3].x_train - a.clients[3].x_train
    d10 = c.clients[3].x_train - a.clients[3].x_train
    scale_err = float((d10 - 2 * d05).abs().max())
    emp_b = float((-(d10)).abs().mean())
    record("D3", "Noise only on local data; controlled sweep",
           "test set and split unchanged for any b; noise scales exactly linearly with b; mean|noise| ≈ b",
           dict(test_identical=same_test, split_identical=same_labels, linear_scaling_err=scale_err,
                empirical_mean_abs_noise_b1=emp_b), same_test and same_labels and scale_err < 1e-5 and abs(emp_b - 1) < 0.02)


def mean_sq_norm(fd):
    return float(torch.cat([(c.x_train ** 2).sum(1) for c in fd.clients]).mean())


def stable_lr(lr0, b, m0):
    """Stability rule: SGD on a ReLU net is stable if lr * E||x||^2 stays roughly
    constant; E||x'||^2 = E||x||^2 + 784 * 2 b^2 under Laplace perturbation."""
    return lr0 * m0 / (m0 + 784 * 2 * b * b)


def _job_dp(args):
    torch.set_num_threads(1)
    b, rounds, lr, E, scale = args
    fd = build_federated(noise_b=b, noise_seed=99)
    if scale:
        lr = stable_lr(lr, b, mean_sq_norm(build_federated()))
    w, h = run_fedavg(fd, FedConfig(rounds=rounds, C=0.1, E=E, lr=lr))
    m = MLP(); set_flat(m, w)
    return (b, scale), dict(h=h.to_dict(), test=test_accuracy(fd, w), w1_norm=float(m.fc1.weight.norm()), lr=lr)


def D4_noise_as_regulariser_and_extremes(lr, E, pool):
    """(a) Bishop (1995): training on inputs with additive zero-mean noise of
    variance s^2 behaves like a Tikhonov penalty s^2*||W1||^2, so ||W1|| should
    shrink as b grows.  Tested at the SAME lr for b <= 0.3 (all stable), so the
    lr cannot confound the comparison.  Caveat: our noise is drawn once per
    sample (not re-drawn each epoch), so the effect should be weak.
    (b) Extreme noise (b=50, noise std 70x the pixel range) leaves no signal:
    with a stable (rescaled, see D6) lr the model can only learn the label prior,
    so test acc -> majority-class rate."""
    bs = [0.0, 0.05, 0.1, 0.2, 0.3]
    jobs = [(b, 150, lr, E, False) for b in bs] + [(50.0, 150, lr, E, True)]
    res = dict(pool.map(_job_dp, jobs))
    norms = {b: res[(b, False)]["w1_norm"] for b in bs}
    te = {b: res[(b, False)]["test"]["test_acc"] for b in bs}
    te50 = res[(50.0, True)]["test"]["test_acc"]
    raw, (xt, yt) = load_raw()
    maj = float(np.bincount(yt, minlength=62).max() / len(yt))
    mono = all(norms[bs[i]] > norms[bs[i + 1]] for i in range(len(bs) - 1))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.3))
    a1.plot([str(b) for b in bs], [norms[b] for b in bs], marker="o", color=SERIES[0])
    a1.set_xlabel("b (same lr for all)"); a1.set_ylabel("||W1||_F"); a1.set_title("first-layer weight norm vs noise")
    a2.plot([str(b) for b in bs] + ["50 (scaled lr)"], [te[b] for b in bs] + [te50], marker="o", color=SERIES[1], label="test acc")
    a2.axhline(maj, ls="--", color=INK2, lw=0.9, label="majority class")
    a2.set_xlabel("b"); a2.set_ylabel("test accuracy"); a2.legend(); a2.set_title("extreme noise -> label prior only")
    plots._save(fig, os.path.join(FIG_DIR, "v_D4_regulariser.png"))
    ok = mono and abs(te50 - maj) < 0.03
    record("D4", "Noise as a regulariser; extreme noise destroys signal",
           f"||W1|| decreases monotonically in b (fixed lr); test acc(b=50, stable lr) within 3 pts of majority {maj:.3f}",
           dict(w1_norm=norms, test_acc=te, test_acc_b50=te50, lr_b50=res[(50.0, True)]["lr"]), ok)


def D5_clipping_bias():
    """Edge case: noisy pixels leave [0,1].  Clipping back looks natural but biases
    the data: a background pixel (0) becomes E[clip(Lap)] = b/2*(1-e^{-1/b}) > 0, i.e.
    clipped noise is no longer zero-mean.  We therefore do NOT clip."""
    rng = np.random.default_rng(0)
    out = {}
    for b in [0.1, 0.3, 1.0]:
        e = rng.laplace(0, b, 2_000_000)
        out[f"b={b}"] = dict(mean_unclipped=float(e.mean()), mean_clipped_bg=float(np.clip(e, 0, 1).mean()),
                             theory_clipped=float(b / 2 * (1 - np.exp(-1 / b))),
                             frac_out_of_range_bg=float(((e < 0) | (e > 1)).mean()))
    # tolerance: 4 standard errors of the sample mean (N = 2e6)
    ok = all(abs(v["mean_clipped_bg"] - v["theory_clipped"]) < 4 * float(k[2:]) / np.sqrt(2e6) * 1.5
             and abs(v["mean_unclipped"]) < 4 * np.sqrt(2) * float(k[2:]) / np.sqrt(2e6) for k, v in out.items())
    record("D5", "Clipping would bias the perturbation", "unclipped mean 0; clipped background mean = b/2(1-e^{-1/b})",
           out, ok)


def _job_div(args):
    torch.set_num_threads(1)
    b, lr, rounds, E = args
    fd = build_federated(noise_b=b, noise_seed=99)
    _, h = run_fedavg(fd, FedConfig(rounds=rounds, C=0.1, E=E, lr=lr))
    tl = np.array(h.train_loss, dtype=float)
    return (b, lr), dict(max_loss=float(np.nanmax(np.where(np.isfinite(tl), tl, np.inf))),
                         final_val=float(h.val_acc[-1]),
                         dropped=len(h.extra.get("dropped_nonfinite", [])))


def D6_noise_induced_divergence(lr, E, pool):
    """Edge case discovered in the Part 2 sweep: with the Part-1 lr, training on
    heavily perturbed data DIVERGES (loss explodes, weights -> inf/NaN, every
    prediction collapses to class 0 -> accuracy = 3.15% = share of '0').
    Theory: for a model linear in x, GD is stable only if lr < 2/lambda_max(E[xx^T])
    and lambda_max grows with E||x'||^2 = E||x||^2 + 1568 b^2.  Prediction: the
    fixed lr diverges for large b (initial loss ~4.1 exceeded by >10x), while the
    rescaled lr_b = lr * m0 / (m0 + 1568 b^2) never diverges."""
    m0 = mean_sq_norm(build_federated())
    bs = [0.0, 0.5, 1.0, 1.5, 3.0]
    jobs = [(b, lr, 40, E) for b in bs] + [(b, stable_lr(lr, b, m0), 40, E) for b in bs]
    res = dict(pool.map(_job_div, jobs))
    tab = {}
    for b in bs:
        tab[f"b={b}"] = dict(E_sq_norm=m0 + 1568 * b * b,
                             fixed_lr=lr, fixed_max_loss=res[(b, lr)]["max_loss"], fixed_dropped=res[(b, lr)]["dropped"],
                             scaled_lr=stable_lr(lr, b, m0), scaled_max_loss=res[(b, stable_lr(lr, b, m0))]["max_loss"],
                             scaled_final_val=res[(b, stable_lr(lr, b, m0))]["final_val"])
    diverged_fixed = [b for b in bs if not (res[(b, lr)]["max_loss"] < 41)]
    diverged_scaled = [b for b in bs if not (res[(b, stable_lr(lr, b, m0))]["max_loss"] < 41)]
    record("D6", "Noise-induced divergence & the lr stability rule",
           "fixed lr diverges for the largest b; rescaled lr diverges for none",
           dict(clean_E_sq_norm=m0, table=tab, diverged_fixed=diverged_fixed, diverged_scaled=diverged_scaled),
           3.0 in diverged_fixed and not diverged_scaled)


# =========================================================== edge cases
def EDGE_cases():
    out = {}
    cfg = FedConfig(C=0.001); out["C=0.001 -> m"] = cfg.m(100)
    out["C=1 -> m"] = FedConfig(C=1.0).m(100)
    out["clients_per_round=500 -> m"] = FedConfig(clients_per_round=500).m(100)
    try:
        FedConfig(C=0).m(100); out["C=0"] = "accepted"
    except ValueError:
        out["C=0"] = "ValueError"
    rng = np.random.default_rng(0)
    out["split n=0,1,2,5"] = [tuple(map(len, split_indices(n, 0.2, rng))) for n in (0, 1, 2, 5)]
    m = MLP(); w = get_flat(make_model(0))
    x = torch.randn(7, 784); y = torch.randint(0, 62, (7,))
    tr = []; local_train(m, w, x, y, 1, 20, 0.1, 0, trace=tr); out["n=7 < B=20 -> steps/epoch"] = len(tr)
    tr = []; local_train(m, w, x, y, 1, 3, 0.1, 0, trace=tr); out["n=7, B=3 -> steps/epoch (last partial kept)"] = len(tr)
    w_empty = local_train(m, w, x[:0], y[:0], 5, 20, 0.1, 0); out["empty client returns w unchanged"] = bool(torch.equal(w_empty, w))
    agg = aggregate([(w + 1, 0), (w + 2, 0)], fallback=w); out["all selected empty -> keep global"] = bool(torch.equal(agg, w))
    agg = aggregate([(w + 1, 0), (w + 3, 10)]); out["zero-sample client gets zero weight"] = bool(torch.allclose(agg, w + 3))
    from fl.ray_fedavg import RayClientRunner
    try:
        RayClientRunner(None, FedConfig(), gpu_per_client=2); out["gpu_per_client=2"] = "accepted"
    except ValueError:
        out["gpu_per_client=2"] = "ValueError"
    fd = build_federated()
    out["classes absent from some clients' train split"] = int(sum(62 - len(torch.unique(c.y_train)) for c in fd.clients))
    out["val classes unseen in that client's train"] = int(sum(len(set(c.y_val.tolist()) - set(c.y_train.tolist())) for c in fd.clients))
    out["min n_val"] = min(c.n_val for c in fd.clients)
    ok = (out["C=0.001 -> m"] == 1 and out["C=1 -> m"] == 100 and out["clients_per_round=500 -> m"] == 100 and
          out["C=0"] == "ValueError" and out["split n=0,1,2,5"] == [(0, 0), (1, 0), (1, 1), (4, 1)] and
          out["n=7 < B=20 -> steps/epoch"] == 1 and out["n=7, B=3 -> steps/epoch (last partial kept)"] == 3 and
          out["empty client returns w unchanged"] and out["all selected empty -> keep global"] and
          out["zero-sample client gets zero weight"] and out["gpu_per_client=2"] == "ValueError")
    record("EDGE", "Edge-case behaviour", "see validation/README.md for the expected value of each case", out, ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(1)
    lr, E, fed_val = 0.1, 5, None
    p1 = os.path.join(ROOT, "results", "part1_summary.json")
    if os.path.exists(p1):
        s = json.load(open(p1)); lr, E = s["best"]["lr"], s["best"]["E"]
        fed_val = float(np.mean(s["best"]["final_val"]))
    want = lambda t: args.only is None or t in args.only
    out_path = os.path.join(ROOT, "results", "validation.json")
    if os.path.exists(out_path) and args.only:
        RESULTS.update(json.load(open(out_path)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if want("EDGE"): EDGE_cases()
        if want("T1"): T1_fedavg_equals_centralized_gd()
        if want("T2"): T2_no_learning_identity()
        if want("T3"): T3_test_set_isolation()
        if want("T4"): T4_label_shuffle_control(lr, E)
        if want("T5"): T5_iid_vs_noniid(lr, pool)
        if want("T6"): T6_first_rounds_trace(lr, E)
        if want("T7"): T7_centralized_upper_bound_and_capacity(lr, fed_val if fed_val else 0.78, pool)
        if want("T8"): T8_lr_stability(pool)
        if want("T9"): T9_participation_variance()
        if want("T10"): T10_reproducibility()
        if want("R1"): R1_ray_equivalence_and_isolation()
        if want("D1"): D1_laplace_sampler()
        if want("D2"): D2_zero_noise_identity()
        if want("D3"): D3_split_and_test_invariance()
        if want("D4"): D4_noise_as_regulariser_and_extremes(lr, E, pool)
        if want("D5"): D5_clipping_bias()
        if want("D6"): D6_noise_induced_divergence(lr, E, pool)
    with open(out_path, "w") as f:
        json.dump(RESULTS, f, indent=2)
    n_pass = sum(v["passed"] for v in RESULTS.values())
    print(f"\n{n_pass}/{len(RESULTS)} validation tests passed")


if __name__ == "__main__":
    main()
