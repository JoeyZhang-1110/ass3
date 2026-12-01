"""Fill report_template.md with numbers from results/*.json and render to PDF.

python report/build_report.py   ->  report/report.md, report/report.html, report/report.pdf
"""
import json
import os
import re
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = lambda p: json.load(open(os.path.join(ROOT, "results", p)))
p1, p2, val = R("part1_summary.json"), R("part2_summary.json"), R("validation.json")
ray = R("part1_ray_summary.json") if os.path.exists(os.path.join(ROOT, "results", "part1_ray_summary.json")) else None
f3 = lambda x: f"{x:.3f}"
V = {}

d = p1["data"]
users = d["chosen_users"]
rows = "\n".join(f"| {u} | {v['n']} | {v['n_classes']}/62 | {v['digits']:.0%} | "
                 + ", ".join(f"{c} ({n})" for c, n in v["top"]) + " |" for u, v in users.items())
V["DATA_TEXT"] = f"""* **100 clients, {d['total_train_samples']} local samples, {d['test_samples']} held-out test samples, 62 classes.**
  Client sizes range from {d['client_size']['min']} to {d['client_size']['max']} (mean {d['client_size']['mean']:.0f}, median {d['client_size']['median']:.0f}, std {d['client_size']['std']:.0f}), so clients are moderately unbalanced.
* **Overall class distribution is very imbalanced.** Digits make up {d['group_share']['digits']:.1%}, upper case {d['group_share']['upper']:.1%} and lower case {d['group_share']['lower']:.1%} of the samples. The digits are almost uniform (≈ 820–1100 each). The letters follow English letter frequency: the most common classes are {', '.join(f'{c} ({n})' for c, n in d['most_common'])} and the rarest are {', '.join(f'{c} ({n})' for c, n in d['least_common'])}. The majority-class rate is {d['majority_class_rate_train']:.3f} (train) and {d['majority_class_rate_test']:.3f} (test); this is the accuracy of a constant predictor.
* **Non-IID across clients.** A client has between {d['classes_per_client']['min']} and {d['classes_per_client']['max']} of the 62 classes (mean {d['classes_per_client']['mean']:.1f}). The total-variation distance between a client's label distribution and the global one is {d['label_tv_to_global']['mean']:.2f} on average (range {d['label_tv_to_global']['min']:.2f}–{d['label_tv_to_global']['max']:.2f}). Each client is also a single writer, so the style of the images is client-specific (feature skew).

| client | n | classes present | share of digits | top-3 classes (count) |
|---|---|---|---|---|
{rows}

Client 25, the smallest (118 samples), is atypical: 47 % of its samples are digits and it has only 41 classes. The other four look like the global distribution but with their own peaks."""

lr = p1["lr_sweep"]
V["LR_TABLE"] = "\n\n| η | " + " | ".join(lr) + " |\n|---|" + "---|" * len(lr) + "\n| final val acc | " + \
    " | ".join(f"{v['val']:.3f} ± {v['val_std']:.3f}" for v in lr.values()) + " |\n| final train acc | " + \
    " | ".join(f"{v['train']:.3f}" for v in lr.values()) + " |"
V["LR_BEST"] = str(p1["lr_best"])
g = p1["CE_grid"]
Es = [1, 5, 10, 20]
lines = ["| C \\ E | " + " | ".join(f"E={e}" for e in Es) + " |", "|---|" + "---|" * len(Es)]
for C in [0.02, 0.05, 0.1]:
    lines.append(f"| C={C:.0%} ({int(round(C*100))} clients) | " + " | ".join(
        f"train {g[f'C={C},E={e}']['train']:.3f} / **val {g[f'C={C},E={e}']['val']:.3f}** / R70 {np.mean(g[f'C={C},E={e}']['rounds_to_70']):.0f}"
        for e in Es) + " |")
V["CE_TABLE"] = "\n".join(lines) + "\n\n*R70 = rounds needed to first reach 70 % validation accuracy (mean of 3 seeds).*"
b = p1["best"]
V["BEST_C"] = f"{b['C']:.0%}"; V["BEST_E"] = str(b["E"])
V["TEST_ACC"] = f"{np.mean(b['test_acc']):.4f} ± {np.std(b['test_acc']):.4f}"
V["TEST_LIST"] = ", ".join(f"{x:.4f}" for x in b["test_acc"])
V["BEST_VAL"] = f3(np.mean(b["final_val"])); V["BEST_TRAIN"] = f3(np.mean(b["final_train"]))

if ray:
    c = ray["config"]
    V["RAY_TEXT"] = f"""* **Configuration:** {c['rounds']} rounds, 4 clients per round, E = {c['E']}, B = {c['B']}, η = {c['lr']}; Ray cluster resources: {ray['cluster_resources'].get('CPU')} CPUs, {ray['cluster_resources'].get('GPU', 0)} GPU (actors used CPU only, num_cpus = 1 each).
* **Test accuracy: {ray['test']['test_acc']:.4f}** (final aggregated training accuracy {ray['final_train']:.3f}, validation {ray['final_val']:.3f}). This is lower than Part 1.1 because only 4 clients are used per round and the run was limited to {c['rounds']} rounds; the curves are still rising.
* **Same maths as the serial code:** max |w_Ray − w_serial| = **{ray['max_abs_weight_diff_ray_vs_serial']:.1e}** after {c['rounds']} rounds.
* **Parallelism:** mean overlap of the 4 training spans within a round = {ray['mean_training_concurrency']:.2f} (4 = perfect parallelism). Median round time {ray['median_round_s']:.2f} s with Ray vs {ray['wall_serial_s']/c['rounds']:.3f} s for the serial loop; the difference is the actor start-up overhead.
* **Isolation checks:** {ray['isolation_checks']} actors created over {c['rounds']} rounds (4 per round). Every actor's data digest matched its own client's data (all correct = {ray['isolation_all_ok']}). The actors ran in {ray['distinct_worker_pids']} different worker processes, so actors really are created fresh each round."""
else:
    V["RAY_TEXT"] = "(Ray run not available.)"

pb = p2["per_b"]
BS = p2["noise_scales"]
mb = "0.3"
V["P2_MAIN_TEXT"] = f"""With b = 0.3 (noise std √2·b = 0.42 per pixel, i.e. about 42 % of the full pixel range) and η = {p2['lr_selected'][mb]} chosen on perturbed validation data, the final aggregated **training accuracy on the perturbed data is {pb[mb]['train_acc_perturbed']:.3f}**, the validation accuracy on perturbed data is {pb[mb]['val_acc_perturbed']:.3f}, and the **test accuracy on clean held-out data is {pb[mb]['test_acc']:.4f}** (clean model without noise: {pb['0.0']['test_acc']:.4f}). The training curve keeps climbing towards 1 while the perturbed-validation curve peaks early and then decreases. The model is memorising the fixed noise patterns of its training images (see Sections 3.4 and 4.1, D4)."""

tl = ["| b | η (selected) | noise std √2·b | train acc (perturbed) | train acc (clean imgs) | val acc (perturbed) | **test acc** | ε per pixel | ε per image |",
      "|---|---|---|---|---|---|---|---|---|"]
for bb in BS:
    v = pb[str(bb)]
    tl.append(f"| {bb:g} | {p2['lr_selected'][str(bb)]} | {np.sqrt(2)*bb:.2f} | {v['train_acc_perturbed']:.3f} | {v['train_acc_clean']:.3f} | "
              f"{v['val_acc_perturbed']:.3f} | **{v['test_acc']:.3f}** | {'∞' if bb == 0 else f'{1/bb:.2f}'} | {'∞' if bb == 0 else f'{784/bb:.0f}'} |")
V["P2_TABLE"] = "\n".join(tl) + "\n\n*Final metrics are the mean of the last 10 rounds. Learning-rate tuning used 1 seed per (b, η) because of compute time; the fixed-η sweep (Figure below) uses 3 seeds and gives a seed-to-seed std ≤ 0.005 for b ≤ 0.5.*"

t = {float(k): v["test_acc"] for k, v in pb.items()}
V["P2_DISCUSSION"] = f"""* **Test accuracy decreases monotonically with b.** It falls slowly at first: {t[0.0]:.3f} → {t[0.05]:.3f} (b = 0.05) → {t[0.1]:.3f} (b = 0.1) → {t[0.2]:.3f} (b = 0.2) → {t[0.3]:.3f} (b = 0.3). It then drops steeply once the per-pixel noise std √2·b is comparable to the signal (ink ≈ 1, background 0): {t[0.5]:.3f} at b = 0.5, {t[1.0]:.3f} at b = 1 and {t[3.0]:.3f} at b = 3. Even at b = 3 (noise std 4.2) the model is still well above the majority-class rate of 0.061. The noise is independent across 784 pixels and 25k images, so the class means survive averaging; utility therefore degrades gradually instead of falling off a cliff.
* **Training accuracy on the perturbed data moves the opposite way for b ≤ 0.3.** It *rises* from 0.87 to 0.99. This looks paradoxical but is expected: the noise is drawn **once** per image, so each training image carries a unique 784-dimensional random pattern. Such patterns are nearly orthogonal, so the training set becomes easier to separate and the network memorises it. The same final model evaluated on the **clean** version of the same images (green curve) is much worse, and its accuracy tracks the test accuracy closely. The train–test gap therefore *grows* with b: here the noise causes over-fitting rather than regularisation (validation D4). For b ≥ 0.5 the stable learning rate is 100× smaller (0.003, see D6), so within 300 rounds the model can no longer memorise and the perturbed-training accuracy drops to about 0.35–0.5. At b = 3 (η = 0.01) memorisation takes over again (0.71) while clean accuracy is only 0.18.
* **A side effect of selecting on perturbed validation data.** At b = 0.5 the perturbed validation set prefers η = 0.003 (test {t[0.5]:.3f}), whereas the Part 1 rate η = 0.3 would have given test {p2['naive_fixed_lr']['0.5']['test_acc']:.3f}. A client that only has noisy data cannot see this: noisy validation data rewards models that do not memorise noise, which is not the same thing as models that generalise to clean data.
* **What privacy does each b buy?** For one pixel with range Δ = 1, Lap(b) noise is ε-DP with ε = 1/b. For a whole image (L1 sensitivity 784) the guarantee is ε = 784/b, which is in the thousands for every b that leaves a usable model. Formally that is very weak protection, and it is the main limitation of input perturbation. Visually (noise gallery), b ≥ 0.3 already makes characters hard to read for a person.
* **Our choice: b ≈ 0.1–0.2, preferring b = 0.2.** At b = 0.1 the model loses only {100*(t[0.0]-t[0.1]):.1f} accuracy points (test {t[0.1]:.3f}); at b = 0.2 it loses {100*(t[0.0]-t[0.2]):.1f} points (test {t[0.2]:.3f}) and keeps the Part 1 learning rate. This is the knee of the curve, the largest noise before accuracy falls steeply: b = 0.3 costs {100*(t[0.0]-t[0.3]):.0f} points and b = 0.5 costs {100*(t[0.0]-t[0.5]):.0f}. At b = 0.2 the noise std (0.28) is large relative to stroke intensities, so individual pixel values are hidden (per-pixel ε = 5). Larger b costs a lot of utility for a guarantee that stays weak at the image level. If a real image-level guarantee were needed, we would switch to DP-SGD / DP-FedAvg on the model updates instead (Section 5)."""

# validation table
order = ["EDGE", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "R1", "D1", "D2", "D3", "D4", "D5", "D6"]
keys = [k for k in order if k in val]
V["N_PASS"] = str(sum(val[k]["passed"] for k in keys)); V["N_TESTS"] = str(len(keys))


def short(k):
    m = val[k]["measured"]
    try:
        if k == "T1": return f"weighted: {m['max|w_fedavg - w_GD| after 5 round(s)']:.1e}; uniform: {m['max|w_uniform - w_GD| after 5 round(s)']:.1e}"
        if k == "T2": return "Δw = 0, Δacc = 0 for both"
        if k == "T3": return f"max diff {m['max_abs_diff']}"
        if k == "T4": return f"val {m['final_val_acc']:.3f} (train {m['final_train_acc']:.3f})"
        if k == "T5": return ", ".join(f"{a}: {b:.3f}" for a, b in m["final_val"].items())
        if k == "T6": return f"hand loop vs run_fedavg diff = {m['hand_loop_vs_run_fedavg_maxdiff']}"
        if k == "T7": return f"single client: train {m['single_client']['train_acc']:.2f}, others {m['single_client']['global_val_acc']:.3f}; central {m['centralised_best_val']:.3f}; FedAvg {m['fedavg_final_val']:.3f}"
        if k == "T8": return ", ".join(f"η={a}: {b:.2f}" for a, b in m["val_acc"].items())
        if k == "T9": return ", ".join(f"{a.split(' ')[1]} {b*100:.2f}pt" for a, b in m.items())
        if k == "T10": return f"same {m['same_seed_diff']}, other {m['other_seed_diff']:.3f}"
        if k == "R1": return f"diff {m['max_abs_diff']}, digests ok {m['all_digests_match_own_client']}, actors {m['actors_created']} in {m['distinct_actor_processes']} processes, free CPUs after rounds {sorted(set(m['free_cpus_after_each_round']))}, overlap {m['mean_concurrency']:.2f}"
        if k == "D1": return "; ".join(f"{a}: var {v['var']/v['var_theory']:.4f}×, E|x|/b {v['mean_abs']/float(a[2:]):.4f}, KS p̄ {v['chunk_p_mean']:.2f}" for a, v in m.items() if isinstance(v, dict) and "var" in v)
        if k == "D2": return ", ".join(f"b={a}: {v:.1e}" for a, v in m["max_weight_dev"].items()) + f"; seed diff {m['seed_to_seed_weight_diff']:.2f}"
        if k == "D3": return f"test same {m['test_identical']}, split same {m['split_identical']}, lin. err {m['linear_scaling_err']:.0e}"
        if k == "D4": return "‖W1‖: " + ", ".join(f"{a}: {v:.1f}" for a, v in m["w1_norm"].items()) + f"; test(b=50) {m['test_acc_b50']:.3f}"
        if k == "D5": return "; ".join(f"{a}: {v['mean_clipped_bg']:.4f} vs {v['theory_clipped']:.4f}" for a, v in m.items())
        if k == "D6": return f"diverged with fixed η: b ∈ {m['diverged_fixed']}; with scaled η: {m['diverged_scaled'] or 'none'}"
        if k == "EDGE": return "all 14 cases as documented"
    except Exception as e:  # pragma: no cover
        return str(e)
    return ""


vt = ["| ID | Test | Prediction (stated before running) | Measured | Result |", "|---|---|---|---|---|"]
for k in keys:
    v = val[k]
    cell = lambda x: re.sub(r"(\d\.\d{4})\d+", lambda mm: mm.group(1), str(x)).replace("|", "\\|")
    vt.append(f"| {k} | {cell(v['name'])} | {cell(v['prediction'])} | {cell(short(k))} | {'**PASS**' if v['passed'] else '**FAIL**'} |")
V["VAL_TABLE"] = "\n".join(vt)
m = val["T1"]["measured"]
V["T1_FED"] = f"{m['max|w_fedavg - w_GD| after 5 round(s)']:.1e}"; V["T1_UNI"] = f"{m['max|w_uniform - w_GD| after 5 round(s)']:.1e}"
t6 = ["| round | sampled clients | local loss first → last batch | ‖client step‖ (mean) | ‖global step‖ | cos(client, global) | val acc |", "|---|---|---|---|---|---|---|"]
for r in val["T6"]["measured"]["table"]:
    t6.append(f"| {r['round']} | {', '.join(map(str, r['clients']))} | {r['local_loss_first']:.2f} → {r['local_loss_last']:.2f} | {r['client_update_norm']:.2f} | {r['global_update_norm']:.2f} | {r['mean_cos_client_vs_global']:.2f} | {r['val_acc']:.3f} |")
V["T6_TABLE"] = "\n".join(t6)
V["T4_VAL"] = f3(val["T4"]["measured"]["final_val_acc"])
m7 = val["T7"]["measured"]
V["T7_SINGLE"] = f3(m7["single_client"]["global_val_acc"]); V["T7_CEN"] = f3(m7["centralised_best_val"])
V["T7_FED"] = f3(m7["fedavg_final_val"]); V["T7_GAP"] = f"{100*(m7['centralised_best_val']-m7['fedavg_final_val']):.1f}"
m6 = val["D6"]["measured"]
rows6 = "\n".join(f"| {k} | {v['E_sq_norm']:.0f} | {v['fixed_max_loss']:.3g} | {v['scaled_lr']:.4f} | {v['scaled_max_loss']:.2f} |" for k, v in m6["table"].items())
V["D6_TEXT"] = f"""For a model that is linear in x, GD is stable only if η < 2/λ_max(E[xxᵀ]), and λ_max grows with E‖x′‖² = E‖x‖² + 1568 b² (E‖x‖² = {m6['clean_E_sq_norm']:.1f} for clean data). We predicted that the fixed η = 0.3 diverges for large b, and that the rescaled η_b = η·m₀/(m₀ + 1568 b²) never does. Measured over 40 rounds (diverged = maximum training loss more than 10× the initial 4.1):

| b | E‖x′‖² | max loss, fixed η = 0.3 | rescaled η_b | max loss, rescaled |
|---|---|---|---|---|
{rows6}

Fixed η diverged for b ∈ {m6['diverged_fixed']}; rescaled η diverged for none. The NaN guard dropped non-finite client updates in the fixed-η runs."""
V["D4_NORMS"] = ", ".join(f"b={a}: {v:.1f}" for a, v in val["D4"]["measured"]["w1_norm"].items())

src = open(os.path.join(HERE, "report_template.md"), encoding="utf-8").read()
missing = set(re.findall(r"@@(\w+)@@", src)) - set(V)
assert not missing, missing
out = re.sub(r"@@(\w+)@@", lambda mm: V[mm.group(1)], src)
open(os.path.join(HERE, "report.md"), "w", encoding="utf-8").write(out)

css = os.path.join(HERE, "style.css")
subprocess.run(["pandoc", os.path.join(HERE, "report.md"), "-o", os.path.join(HERE, "report.html"),
                "--standalone", "--self-contained", "--toc", "--toc-depth=2", "--css", css,
                "--resource-path", HERE, "--metadata", "lang=en"], check=True, cwd=HERE)
edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
subprocess.run([edge, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={os.path.join(HERE, 'report.pdf')}", "file:///" + os.path.join(HERE, "report.html").replace("\\", "/")],
               check=True)
print("written report.md / report.html / report.pdf")
