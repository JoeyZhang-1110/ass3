"""All figures.  Static matplotlib PNGs for the PDF report."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .data import class_name, NUM_CLASSES

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2 = "#191919", "#666666"
BLUE_SEQ = LinearSegmentedColormap.from_list("blueseq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGE = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f18a59", "#c2410c"])

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "legend.frameon": False, "axes.titlecolor": INK,
})


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def _band(ax, x, ys, color, label, ls="-"):
    ys = np.asarray(ys)
    m, s = ys.mean(0), ys.std(0)
    ax.plot(x, m, color=color, label=label, ls=ls)
    if ys.shape[0] > 1:
        ax.fill_between(x, m - s, m + s, color=color, alpha=0.18, lw=0)


# ---------------------------------------------------------------- data
def data_distribution(counts, overall, users, sizes, path):
    fig = plt.figure(figsize=(11, 7.2))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.1, 1, 1], hspace=0.55, wspace=0.25)
    ax = fig.add_subplot(gs[0, :])
    cols = [SERIES[0]] * 10 + [SERIES[1]] * 26 + [SERIES[2]] * 26
    ax.bar(range(NUM_CLASSES), overall, color=cols, width=0.8)
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels([class_name(c) for c in range(NUM_CLASSES)], fontsize=6.5)
    ax.set_title(f"Overall training label distribution (100 clients, {overall.sum()} samples)")
    ax.set_ylabel("# samples"); ax.grid(axis="x", visible=False)
    for lab, c in zip(["digits 0-9", "upper A-Z", "lower a-z"], SERIES[:3]):
        ax.bar([0], [0], color=c, label=lab)
    ax.legend(ncol=3, loc="upper right")
    for i, u in enumerate(users):
        a = fig.add_subplot(gs[1 + i // 3, i % 3])
        a.bar(range(NUM_CLASSES), counts[u], color=cols, width=0.8)
        a.set_title(f"client {u}: n={sizes[u]}, {int((counts[u] > 0).sum())}/62 classes present", fontsize=8.5)
        a.set_xticks([0, 10, 36, 61]); a.set_xticklabels(["0", "A", "a", "z"])
        a.grid(axis="x", visible=False)
    a = fig.add_subplot(gs[2, 2])
    a.hist(sizes, bins=20, color=SERIES[6], rwidth=0.9)
    a.set_title("samples per client (all 100 clients)", fontsize=8.5); a.set_xlabel("n_k")
    _save(fig, path)


def client_class_heatmap(counts, path):
    """Non-standard: client x class share heatmap, clients sorted by digit share."""
    share = counts / counts.sum(1, keepdims=True)
    order = np.argsort(-share[:, :10].sum(1))
    fig, ax = plt.subplots(figsize=(11, 5))
    im = ax.imshow(share[order].T, aspect="auto", cmap=BLUE_SEQ, interpolation="nearest", vmax=np.percentile(share, 99))
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels([class_name(c) for c in range(NUM_CLASSES)], fontsize=5.5)
    ax.set_xlabel("client (sorted by share of digits, high to low)"); ax.set_ylabel("class")
    ax.axhline(9.5, color=INK, lw=0.6); ax.axhline(35.5, color=INK, lw=0.6)
    ax.set_title("Label share per client: every client covers most classes but with different proportions (feature/label skew)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="fraction of client's samples", pad=0.01)
    _save(fig, path)


def sample_images(raw, users, path):
    fig, axes = plt.subplots(len(users), 10, figsize=(10, 1.15 * len(users)))
    for i, u in enumerate(users):
        x, y = raw[u]
        for j in range(10):
            ax = axes[i, j]
            ax.imshow(x[j], cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_title(class_name(int(y[j])), fontsize=7, pad=1)
        axes[i, 0].set_ylabel(f"client {u}", fontsize=7)
    fig.suptitle("First 10 raw samples of each chosen client (each writer has a distinct style)", fontsize=9)
    _save(fig, path)


# ---------------------------------------------------------------- curves
def learning_curves(hists, path, title, extra_val_key=None):
    x = np.array(hists[0]["rounds"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    _band(a1, x, [h["train_loss"] for h in hists], SERIES[0], "train (aggregated)")
    _band(a1, x, [h["val_loss"] for h in hists], SERIES[1], "validation (aggregated)")
    a1.set_xlabel("communication round"); a1.set_ylabel("cross-entropy loss"); a1.set_title("Loss")
    a1.legend()
    _band(a2, x, [h["train_acc"] for h in hists], SERIES[0], "train (aggregated)")
    _band(a2, x, [h["val_acc"] for h in hists], SERIES[1], "validation (aggregated)")
    if extra_val_key:
        pass
    a2.set_xlabel("communication round"); a2.set_ylabel("accuracy"); a2.set_title("Accuracy")
    a2.legend(loc="lower right")
    fig.suptitle(title, fontsize=10)
    _save(fig, path)


def sweep_curves(groups, path, title):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for i, (lab, hs) in enumerate(groups.items()):
        x = np.array(hs[0]["rounds"])
        _band(a1, x, [h["train_acc"] for h in hs], SERIES[i], lab)
        _band(a2, x, [h["val_acc"] for h in hs], SERIES[i], lab)
    a1.set_title("aggregated training accuracy"); a2.set_title("aggregated validation accuracy")
    for a in (a1, a2):
        a.set_xlabel("communication round"); a.set_ylabel("accuracy")
    a2.legend(loc="lower right")
    fig.suptitle(title, fontsize=10)
    _save(fig, path)


def ce_grid(grid, Cs, Es, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw=dict(wspace=0.08))
    for ax, key, ttl in zip(axes, ["train", "val"], ["final training accuracy", "final validation accuracy"]):
        M = np.array([[grid[f"C={C},E={E}"][key] for E in Es] for C in Cs])
        im = ax.imshow(M, cmap=BLUE_SEQ, vmin=M.min() - 0.05, vmax=M.max())
        for i in range(len(Cs)):
            for j in range(len(Es)):
                sd = grid[f"C={Cs[i]},E={Es[j]}"][key + "_std"]
                ax.text(j, i, f"{M[i, j]:.3f}\n±{sd:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > M.min() + 0.6 * (M.max() - M.min()) else INK)
        ax.set_xticks(range(len(Es))); ax.set_xticklabels([f"E={e}" for e in Es])
        ax.set_yticks(range(len(Cs))); ax.set_yticklabels([f"C={c:.0%} ({int(round(c*100))} cl.)" for c in Cs])
        ax.set_title(ttl + " (mean of last 10 rounds, 3 seeds)"); ax.grid(False)
    axes[1].set_yticklabels([])
    _save(fig, path)


def ce_curves(res, Cs, Es, path):
    fig, axes = plt.subplots(1, len(Cs), figsize=(12, 3.5), sharey=True)
    for ax, C in zip(axes, Cs):
        for i, E in enumerate(Es):
            hs = [r for r in res if r["config"]["C"] == C and r["config"]["E"] == E]
            x = np.array(hs[0]["rounds"])
            _band(ax, x, [h["val_acc"] for h in hs], SERIES[i], f"E={E} val")
            ax.plot(x, np.mean([h["train_acc"] for h in hs], 0), color=SERIES[i], ls=":", lw=1.1)
        ax.set_title(f"C = {C:.0%} ({int(round(C*100))} clients/round)")
        ax.set_xlabel("communication round")
    axes[0].set_ylabel("accuracy (solid: validation, dotted: train)")
    axes[-1].legend(loc="lower right")
    fig.suptitle("Effect of client fraction C and local epochs E", fontsize=10)
    _save(fig, path)


def participation_raster(hist, K, path):
    """Non-standard: which client participated in which round + cumulative counts."""
    R = len(hist["selected"])
    M = np.zeros((K, R))
    for r, cids in enumerate(hist["selected"]):
        M[cids, r] = 1
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[3, 1]))
    a1.imshow(M, aspect="auto", cmap=LinearSegmentedColormap.from_list("p", ["#ffffff", SERIES[0]]),
              interpolation="nearest")
    a1.set_xlabel("communication round"); a1.set_ylabel("client id"); a1.grid(False)
    a1.set_title("Client participation raster (blue = selected)")
    cnt = M.sum(1)
    m = len(hist["selected"][0])
    a2.hist(cnt, bins=15, color=SERIES[0], rwidth=0.9, orientation="horizontal")
    a2.axhline(R * m / K, color=SERIES[1], lw=1.2, label=f"expected R·m/K = {R*m/K:.0f}")
    a2.set_ylabel("# rounds participated"); a2.set_xlabel("# clients"); a2.legend(fontsize=7)
    a2.set_title("Participation counts")
    _save(fig, path)


def per_class_test(acc, path, title="Per-class test accuracy of the selected FedAvg model"):
    acc = np.array([np.nan if a is None else a for a in acc])
    cols = [SERIES[0]] * 10 + [SERIES[1]] * 26 + [SERIES[2]] * 26
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.bar(range(NUM_CLASSES), acc, color=cols, width=0.8)
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels([class_name(c) for c in range(NUM_CLASSES)], fontsize=6.5)
    ax.set_ylabel("test accuracy"); ax.set_title(title); ax.grid(axis="x", visible=False)
    _save(fig, path)


# ---------------------------------------------------------------- ray
def ray_gantt(timeline, path, rounds=8):
    """Non-standard: Gantt chart of actor life-cycles (spawn+data load vs local training) per worker."""
    tl = timeline[:rounds]
    t0 = tl[0]["start"]
    fig, ax = plt.subplots(figsize=(11, 3.4))
    pids, rows = {}, []
    for r in tl:
        for a in r["actors"]:
            slot = len([x for x in rows if x[0] == r["round"]])
            rows.append((r["round"], slot))
            y = slot
            ax.barh(y, a["init"][1] - a["init"][0], left=a["init"][0] - t0, color=SERIES[3], height=0.6, edgecolor="white")
            ax.barh(y, a["train"][1] - a["train"][0], left=a["train"][0] - t0, color=SERIES[0], height=0.6, edgecolor="white")
        ax.axvspan(r["start"] - t0, r["end"] - t0, color="#000000", alpha=0.035 if r["round"] % 2 else 0.0, lw=0)
        ax.text((r["start"] + r["end"]) / 2 - t0, 3.55, f"round {r['round']}", ha="center", fontsize=7, color=INK2)
    ax.barh([0], [0], color=SERIES[3], label="actor __init__ (local data copied in)")
    ax.barh([0], [0], color=SERIES[0], label="local training (E epochs)")
    ax.set_yticks(range(4)); ax.set_yticklabels([f"actor slot {i}" for i in range(4)])
    ax.set_xlabel("wall-clock time (s)"); ax.set_ylim(-0.6, 3.9); ax.invert_yaxis()
    ax.legend(loc="lower right", ncol=2, fontsize=7.5)
    ax.set_title("Ray timeline: 4 actors per round run concurrently; they are created and killed every round")
    _save(fig, path)


# ---------------------------------------------------------------- dp
def noise_gallery(x_clean, labels, bs, path, seed=0):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(x_clean), len(bs), figsize=(1.05 * len(bs), 1.15 * len(x_clean)))
    for j, b in enumerate(bs):
        for i, x in enumerate(x_clean):
            xn = 1 - (x + (rng.laplace(0, b, x.shape) if b > 0 else 0))
            ax = axes[i, j]
            ax.imshow(xn, cmap="gray_r", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if i == 0:
                ax.set_title(f"b={b}", fontsize=8)
            if j == 0:
                ax.set_ylabel(class_name(int(labels[i])), fontsize=8)
    fig.suptitle("Perturbed inputs X' = X + Lap(0, b) per pixel (display clipped to [0,1])", fontsize=9)
    _save(fig, path)


def acc_vs_noise(bs, tr, te, clean_tr, path, majority, title=None):
    bs = np.array(bs)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for arr, c, lab, mk in [(tr, SERIES[0], "final training accuracy (perturbed local train data)", "o"),
                            (clean_tr, SERIES[2], "final training accuracy on the clean version of the same data", "s"),
                            (te, SERIES[1], "test accuracy (clean held-out test set)", "D")]:
        arr = np.asarray(arr)
        m, s = arr.mean(1), arr.std(1)
        ax.errorbar(bs, m, yerr=s, color=c, marker=mk, ms=4.5, capsize=2.5, label=lab)
    if np.isfinite(majority):
        ax.axhline(majority, color=INK2, ls="--", lw=0.9, label=f"majority-class baseline ({majority:.3f})")
    ax.set_xscale("symlog", linthresh=0.05); ax.set_xlim(-0.005, bs.max() * 1.15)
    ax.set_xticks(bs); ax.set_xticklabels([f"{b:g}" for b in bs], fontsize=7.5)
    ax.set_xlabel("Laplace noise scale b (symlog axis)"); ax.set_ylabel("accuracy")
    ax.set_title(title or "Accuracy vs. noise scale (FedAvg, C=10%, lr tuned per b on perturbed validation data)", fontsize=9)
    ax.legend(fontsize=7.5, loc="lower left")
    _save(fig, path)


def per_class_vs_noise(bs, per_class, path):
    """Non-standard: per-class test accuracy heatmap as noise grows."""
    M = np.array([[np.nan if a is None else a for a in pc] for pc in per_class]).T  # 62 x len(bs)
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(M, aspect="auto", cmap=BLUE_SEQ, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(len(bs))); ax.set_xticklabels([f"{b:g}" for b in bs])
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels([class_name(c) for c in range(NUM_CLASSES)], fontsize=6)
    ax.set_xlabel("noise scale b"); ax.set_ylabel("class")
    ax.axhline(9.5, color=INK, lw=0.6); ax.axhline(35.5, color=INK, lw=0.6)
    ax.set_title("Which classes survive the noise? Per-class test accuracy vs b"); ax.grid(False)
    fig.colorbar(im, ax=ax, label="test accuracy", pad=0.01)
    _save(fig, path)


def privacy_utility(bs, te, path):
    """Non-standard: privacy-utility frontier with per-pixel and per-image epsilon."""
    bs = np.array([b for b in bs if b > 0]); te = np.asarray(te)[-len(bs):]
    eps_px = 1.0 / bs
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.errorbar(eps_px, te.mean(1), yerr=te.std(1), color=SERIES[6], marker="o", ms=4.5, capsize=2.5)
    for b, e, a in zip(bs, eps_px, te.mean(1)):
        ax.annotate(f"b={b:g}\nε_img={784 / b:.0f}", (e, a), textcoords="offset points", xytext=(6, -14), fontsize=6.5, color=INK2)
    ax.set_xscale("log"); ax.set_xlabel("per-pixel privacy loss ε_pixel = Δ/b with Δ = 1 (log scale; left = more private)")
    ax.set_ylabel("test accuracy"); ax.set_title("Privacy-utility frontier of the Laplace input-perturbation mechanism")
    _save(fig, path)
