---
title: "Assignment 3 — Federated Learning and Differential Privacy"
subtitle: "FedAvg on Federated EMNIST, Ray-parallel clients, and Laplace input perturbation"
---

| | |
|---|---|
| **GitHub username** | JoeyZhang-1110 |
| **Repository** | `ass3` |
| **Link** | <https://github.com/JoeyZhang-1110/ass3> |

# 0. How to run the code

```bash
pip install -r requirements.txt          # numpy, torch, matplotlib, ray[default]
# put Canvas data at data/Assignment3-data/{train_data.npy,test_data.npy}
python -m experiments.part1_fedavg       # Part 1.1: data description, lr / C x E sweeps, best model, test acc
python -m experiments.part1_ray          # Part 1.2: Ray actors, 4 clients/round   (--gpu 0.25 to give each actor a GPU share)
python -m experiments.part2_dp           # Part 2: Laplace noise sweep
python -m validation.run_validation      # all validation experiments (see Section 4 and validation/README.md)
python -m validation.run_validation --only T1 D6   # a subset
```

All figures are written to `results/figures/`, all numbers to `results/*.json`. Every run is seeded,
so re-running the scripts reproduces the numbers in this report exactly (validation test T10 checks this).

**Code map.** `fl/data.py` (loading, 80/20 split, Laplace noise), `fl/model.py` (784–128–62 MLP),
`fl/fedavg.py` (FedAvg written from scratch: client sampling, local SGD, weighted aggregation, evaluation),
`fl/ray_fedavg.py` (Ray Core actors), `fl/plots.py`, `experiments/*` (one script per assignment part),
`validation/run_validation.py` (18 validation experiments).

# 1. Part 1.1 — FedAvg on Federated EMNIST

## 1.1 Implementation

* **Model.** 2-layer fully connected network, 784 → 128 (ReLU) → 62, cross-entropy loss.
* **Pre-processing.** Pixels are in [0, 1] with a **white background (1.0)**. We invert them (x → 1 − x) so the
  background is 0 and ink is positive, then flatten to 784 values. We do not clip or standardise. The map is
  linear, so the Laplace noise of Part 2 has exactly the distribution the assignment specifies.
* **Split.** Each client's local data is split 80/20 at random into train and validation (seed 0). Test data is
  loaded separately and only evaluated after training has finished.
* **FedAvg.** In each round the server samples m = max(1, round(C·K)) of the K = 100 clients uniformly without
  replacement. Each sampled client copies the global weights and runs E epochs of minibatch SGD (batch size B,
  learning rate η) on its own training split. The server then sets w ← Σₖ (nₖ / Σⱼ nⱼ) wₖ, using the number of
  training samples nₖ of each client (the server is allowed to know it). Clients only ever see their own tensors.
* **Aggregated metrics.** "Aggregated" training / validation loss and accuracy are the global model's metrics on
  the union of all 100 clients' training (or validation) splits, which is the same as the nₖ-weighted average
  of the per-client metrics. They are logged after every round.
* **Determinism.** Each client update draws its randomness from a seed built from (run seed, round, client id).
  As a result, the serial and Ray implementations give bit-identical models (R1).

## 1.2 Data distribution (overall and 5 users)

@@DATA_TEXT@@

![Overall label histogram (top), five chosen clients (smallest = 25, median = 70, largest = 67, plus 7 and 42) and the distribution of client sizes.](../results/figures/p1_data_distribution.png)

![**Non-standard plot:** label share of every client (columns, sorted by share of digits) for every class (rows). The horizontal bands (O, S, e, l, t, digits) show the global imbalance. The vertical texture shows that every writer has a different mix, and most clients still cover most classes.](../results/figures/p1_client_class_heatmap.png)

![First 10 raw samples of the five chosen clients. Each writer has a distinctive style (stroke width, slant), so the data is non-IID in the features as well as in the labels.](../results/figures/p1_sample_images.png)

## 1.3 Hyper-parameter search (validation data only)

We use B = 20 throughout. Hyperparameters are selected on the **mean validation accuracy of the last 10
rounds**, averaged over 3 seeds; the test set is not used for any selection.

**Learning rate** (C = 10 %, E = 5, 300 rounds): @@LR_TABLE@@

![Learning-rate sweep.](../results/figures/p1_lr_sweep.png)

**Client fraction C (≤ 10 %) × local epochs E** (η = @@LR_BEST@@, 300 rounds, 3 seeds):

@@CE_TABLE@@

![Final training and validation accuracy for every (C, E).](../results/figures/p1_CE_grid.png)

![Validation (solid) and training (dotted) accuracy curves for every (C, E).](../results/figures/p1_CE_curves.png)

**Discussion.**

* **Larger C helps.** At C = 10 % the validation accuracy is higher (0.801 vs 0.774 at C = 2 % for E = 5) and the
  curves are much smoother. With m = 2 clients per round the aggregate is a high-variance estimate of the full
  update, and two non-IID writers pull the model in their own direction. T9 measures this directly: the
  round-to-round standard deviation of the validation accuracy falls from 1.24 to 0.56 to 0.36 points as m goes
  2 → 5 → 10.
* **More local epochs give fewer communication rounds, up to a point.** Going from E = 1 to E = 5 cuts the rounds
  needed to reach 70 % validation accuracy from about 82 to about 30 (C = 10 %), and raises the final accuracy by
  1.7 points. Beyond E = 5 the training accuracy keeps rising (0.869 → 0.872) but the validation accuracy falls
  slightly (0.801 → 0.796). Clients over-fit their local writer (client drift), and the averaged model
  generalises a little worse.
* **Chosen hyperparameters: C = @@BEST_C@@, E = @@BEST_E@@, B = 20, η = @@LR_BEST@@** (highest validation
  accuracy). Note that η = 0.3 is the largest value in the main sweep. T8 extends the range (0.5, 2, 8) and shows
  accuracy collapsing above about 0.5, so the optimum is close to 0.3.

## 1.4 Learning curves for C = 10 % and test accuracy

![Aggregated training/validation loss and accuracy versus communication round, C = 10 % (10 clients per round), E = 5, B = 20, η = 0.3. The band is ± 1 std over 3 seeds; it is thinner than the line.](../results/figures/p1_curves_C10.png)

**Test accuracy of the selected model (C = 10 %, E = 5, B = 20, η = 0.3, 300 rounds): @@TEST_ACC@@**
(3 seeds: @@TEST_LIST@@). The final aggregated validation accuracy is @@BEST_VAL@@ and the training accuracy
is @@BEST_TRAIN@@. Test accuracy is close to validation accuracy, as it should be, since the test set was never
used for selection. The 6–7 point train/validation gap opens after round ≈ 50, when the validation loss levels
off while the training loss keeps decreasing.

![Per-class test accuracy of the selected model. The weak classes are exactly the ones that are ambiguous without context (o/O/0, l/I/1, s/S, c/C, z/Z, x/X, ...), which matches what we expect from EMNIST-ByClass.](../results/figures/p1_per_class_test.png)

![**Non-standard plot:** client participation raster for 300 rounds at C = 10 %, with the number of rounds each client took part in. The counts follow Binomial(300, 0.1) (mean 30, std ≈ 5.2): every client contributes and no client is starved.](../results/figures/p1_participation.png)

## 1.5 Edge cases (Part 1.1)

| Edge case | How it is handled | Evidence |
|---|---|---|
| C·K < 1 (e.g. C = 0.1 % of 100 clients) | m = max(1, round(C·K)), so at least one client is sampled | EDGE: C = 0.001 gives m = 1 |
| C = 1, or more clients requested than exist | m is capped at K | EDGE: m = 100 |
| C = 0 or negative | rejected with `ValueError` | EDGE |
| Very small clients (n = 0, 1, 2) during the 80/20 split | n = 0 → empty; n = 1 → the sample goes to train; otherwise at least 1 sample in each split | EDGE: (0,0), (1,0), (1,1), (4,1) for n = 0, 1, 2, 5. Smallest real client: 118 samples, 24 for validation |
| Fewer samples than the batch size; last partial batch | batch = min(B, n); the partial last batch is kept, so no data is dropped | EDGE: n = 7, B = 20 → 1 step; n = 7, B = 3 → 3 steps |
| Empty client / all sampled clients empty | nₖ = 0 gets weight 0; if the total weight is 0 the global model is kept | EDGE |
| Unequal client sizes (118–393) | aggregation weighted by nₖ, as in FedAvg | T1: weighted FedAvg equals centralised GD exactly; uniform weighting does not |
| Classes missing from a client (a client has 37–61 of the 62 classes; 416 validation labels never appear in their own client's training split) | the global softmax layer always has 62 outputs; other clients supply the missing classes | single-client model reaches only 0.30 on other writers vs 0.80 for FedAvg (T7) |
| Diverging local SGD (inf/NaN weights) | non-finite client updates are dropped from the round and logged | becomes active in Part 2 (D6) |
| Test-set leakage | the training code never receives the test tensors | T3: replacing the test set by NaNs gives bit-identical weights |
| Class imbalance (O: 1837 samples vs j: 56) | reported per-class accuracy; accuracy is the required metric | per-class plot |

# 2. Part 1.2 — Parallel clients with Ray

## 2.1 Implementation

`fl/ray_fedavg.py` defines `@ray.remote class ClientActor`. Every round the driver:

1. samples **4 clients**;
2. creates **one actor per selected client, and only for selected clients**, with
   `ClientActor.options(num_cpus=1, num_gpus=g)`, where g ≤ 1 (`--gpu`, default 0). The actor's constructor
   receives **only that client's** training tensors;
3. puts the global weights into the object store **once** (`ray.put`) and calls `actor.train.remote(w_ref, E, B, η, seed)`
   on all 4 actors concurrently, then waits with `ray.get`;
4. aggregates the returned (wₖ, nₖ) with the same FedAvg code and **kills the actors** (`ray.kill`) to free memory.

Ray is started with `num_cpus=4`, so the 4 actors of a round run in parallel on 4 dedicated cores. Only Ray Core
is used (`ray.remote`, actors, `ray.put/get/kill`); no FL packages. Hyperparameters are the ones selected in
Part 1.1 (E = @@BEST_E@@, B = 20, η = @@LR_BEST@@).

## 2.2 Results

![Ray FedAvg, 4 clients per round: aggregated training/validation loss and accuracy.](../results/figures/p1ray_curves.png)

@@RAY_TEXT@@

![**Non-standard plot:** Ray timeline (Gantt chart) of the first rounds. Each blue bar is one actor's local training (E epochs); the yellow `__init__` part (data copy into the actor) is too short to see. The 4 actors of a round overlap almost perfectly in time (they really run in parallel). The white gaps between rounds are Ray spawning 4 fresh actor processes for the next round's clients, and they dominate the round time. (This trace was recorded while other experiments were using the CPU, so the gaps are longer than the median 4 s.)](../results/figures/p1ray_gantt.png)

## 2.3 Edge cases (Ray)

* **Actor memory overhead.** Actors are created only for the 4 selected clients and are killed at the end of
  the round. In R1, 24 actors were created in 6 rounds (one per selected client). After **every** round all 4 CPUs
  were free again (`ray.available_resources()` = 4.0), which means the actors' resources were actually released.
* **Resource limits.** `num_cpus=1` per actor, and the GPU share is checked to be ≤ 1 (`gpu_per_client=2` raises,
  EDGE). If no GPU is available the actor falls back to CPU.
* **Data isolation.** Each actor sends back a SHA-1 digest of the data it holds; the driver checks it against the
  digest of that client's own data. All checks matched (R1, and every round of the full run).
* **Reproducibility under parallelism.** Results must not depend on which worker finishes first. Seeds are tied
  to (round, client), and the results of `ray.get` are kept in client order, so Ray reproduces the serial run
  **bit for bit** (max |Δw| = 0).
* **Start-up overhead.** On Windows each new actor is a new process, and spawning them dominates the round time (white gaps in the Gantt chart).
  Re-creating actors every round is what the assignment requires, but it means parallel Ray is *slower* than
  the serial loop for this tiny MLP. With a larger model or real devices the training part would dominate.

# 3. Part 2 — Differential privacy with the Laplace mechanism

## 3.1 Implementation

For every client, each training (and validation) image is perturbed **once, before training**:
X′ = X + ε, εᵢⱼ ~ Lap(0, b) i.i.d. (`numpy.random.Generator.laplace`). Each client has its own noise stream
(seed = noise_seed + client id), so the noise one client gets does not depend on any other client. The test set is
**never** perturbed. The train/validation split is the same for every b, so the b-sweep is a controlled
comparison (D3). We do **not** clip X′ back to [0, 1], because clipping would bias the noise (D5).

FedAvg is the same as in Part 1 (C = 10 %, E = 5, B = 20, 300 rounds). The learning rate needs care.
**With the Part 1 learning rate (0.3), training diverges for b ≥ 1** (loss explodes, weights become inf/NaN, and
every prediction collapses to class "0", whose share is 3.15 %). The reason is that E‖X′‖² = E‖X‖² + 784·2b²
grows from 21 (clean) to 1589 at b = 1, which raises the curvature of the loss by the same factor (D6). We
therefore pick η for each b on the **perturbed validation set**, which is the only validation data a client would
have under privacy: η ∈ {0.03, 0.1, 0.3} for b ≤ 0.3 and η ∈ {0.003, 0.01, 0.03, 0.1} for b > 0.3.

![Perturbed inputs for several noise scales (display clipped to [0,1]).](../results/figures/p2_noise_gallery.png)

## 3.2 Training with perturbed data (b = 0.3)

![FedAvg on Laplace-perturbed local data, b = 0.3: aggregated training and validation loss/accuracy on the perturbed local data.](../results/figures/p2_curves_b0.30.png)

@@P2_MAIN_TEXT@@

## 3.3 Accuracy versus noise scale

@@P2_TABLE@@

![**Required plot:** final training accuracy and test accuracy against the noise scale b. Blue: training accuracy on the perturbed training data the clients actually train on. Green: the same final model evaluated on the clean version of those training images. Orange: test accuracy on the clean held-out test set.](../results/figures/p2_acc_vs_noise.png)

![Training and validation curves on the perturbed local data for several b.](../results/figures/p2_curves_all_b.png)

![Same sweep with the Part 1 learning rate (0.3) for every b. For b ≥ 1 the run diverges and the accuracy collapses to 3.15 % (everything predicted as "0"). This is why the learning rate is re-tuned per b.](../results/figures/p2_acc_vs_noise_fixed_lr.png)

![**Non-standard plot:** per-class test accuracy as noise grows. Digits and distinctive letters (e.g. digits 0–9, "e", "t", "a") survive moderate noise; thin or rare characters disappear first.](../results/figures/p2_per_class_vs_noise.png)

![**Non-standard plot:** privacy–utility frontier. x-axis: per-pixel privacy loss ε_pixel = Δ/b with Δ = 1 (pixel range); labels give the per-image ε = 784/b.](../results/figures/p2_privacy_utility.png)

## 3.4 Relationship between noise and accuracy, and the noise scale we would use

@@P2_DISCUSSION@@

## 3.5 Edge cases (Part 2)

| Edge case | How it is handled | Evidence |
|---|---|---|
| b = 0 | no noise is drawn; the pipeline is bit-identical to Part 1 | D2 |
| b < 0 | rejected (`ValueError`) | D1 |
| Perturbed pixels outside [0,1] (≈ 50–68 % of background pixels for b = 0.1–1) | kept unclipped: clipping would make the noise non-zero-mean (E = b/2·(1−e^{−1/b})) | D5: measured clipped mean 0.0500 / 0.1444 / 0.3155 vs theory 0.0500 / 0.1446 / 0.3161 |
| Large b makes SGD diverge (inf/NaN) | non-finite updates are dropped; η is tuned per b; the rule η_b = η·m₀/(m₀ + 1568 b²) prevents divergence | D6 |
| Noise drawn once and then memorised | noise is fixed per sample, as the assignment specifies; we report clean-data accuracy next to perturbed-data accuracy so memorisation is visible | Section 3.4, D4 |
| Test data perturbed by mistake | test tensors are built from the raw file in every run | D3: identical test set for all b |
| Same noise for different clients | per-client seeds | D3 / code |
| Noise and split not comparable across b | split depends only on split_seed; for a fixed noise seed the noise scales exactly linearly with b | D3: linear-scaling error 1e-6 |

# 4. Validation of correctness (all parts)

Each experiment below states a prediction **from theory before it is run**, measures it and compares the result
with an explicit tolerance. `python -m validation.run_validation` runs all of them; `validation/README.md`
documents each test (what it does, why it validates, and the pass criterion). Raw numbers are in
`results/validation.json`. **@@N_PASS@@ of @@N_TESTS@@ predictions were confirmed.** We report the one failure
honestly and explain it below.

@@VAL_TABLE@@

## 4.1 Notes on the most informative tests

**T1 — FedAvg reduces exactly to gradient descent.** With all clients, E = 1 and full-batch local steps,
Σₖ (nₖ/n)(w − η∇Fₖ) = w − η∇F, so one FedAvg round *is* one centralised GD step. Measured max |Δw| = @@T1_FED@@
after 5 rounds (float32 round-off), against @@T1_UNI@@ with uniform weights. This single test checks local
training, the nₖ weighting and the aggregation all at once.

**T6 — the first 10 rounds, step by step.** We re-implemented the round loop by hand, logged every quantity and
checked that it reproduces `run_fedavg` exactly:

@@T6_TABLE@@

Local losses fall in every client and every round (on average from 4.15 to 2.35 in round 1). The global step is
always shorter than the average client step, and the cosine between a client's update and the averaged update
falls from 0.67 to 0.39. As the model improves, the clients' updates point in more different directions, which is
client drift. The PCA plot shows this directly:

![**Non-standard plot:** client drift in weight space (2-D PCA of all weight vectors of rounds 0–10). Arrows are the local updates of the 10 sampled clients in each round; the black path is the FedAvg average. Early rounds: all clients move the same way. Later rounds: the updates fan out and the average moves much less than any single client.](../results/figures/v_T6_drift_pca.png)

**T4 (negative control) and T7 (bounds).** With labels shuffled inside each client, validation accuracy is
@@T4_VAL@@, below the majority-class rate of 0.058. The pipeline therefore cannot "see" labels it should not see.
A single client trained alone reaches 100 % training accuracy but only @@T7_SINGLE@@ on other writers. Centralised
SGD on the pooled data peaks at @@T7_CEN@@ validation accuracy, and FedAvg reaches @@T7_FED@@, i.e. within
@@T7_GAP@@ points of the centralised upper bound.

![T7: centralised upper bound, FedAvg, and a single client alone.](../results/figures/v_T7_bounds.png)

**T5 — IID versus the natural non-IID partition.** The same training samples, re-dealt IID to clients of the same
sizes, give +1.8 points of validation accuracy (E = 1: 0.766 → 0.784; E = 20: 0.789 → 0.808). So the writer
heterogeneity costs FedAvg about 2 points. We also predicted that the gap would *grow* with E. It technically
passed (1.79 → 1.89 points), but the difference is smaller than the seed-to-seed noise, so we do **not** consider
that part confirmed.

![T5: IID vs non-IID.](../results/figures/v_T5_iid_vs_noniid.png)

**D1 — the noise is really Lap(0, b).** Across 15.7 M draws the variance matches 2b² and E|x| matches b to within
0.05 %. The p-values of 100 independent Kolmogorov–Smirnov tests are uniform (mean ≈ 0.43–0.51, 6–7 % below
0.05), and adjacent pixels are uncorrelated. On a log axis the histogram follows the straight Laplace tails:

![D1: sampled noise vs. Laplace density.](../results/figures/v_D1_laplace.png)

**D6 — the divergence found in Part 2 is explained by theory.** @@D6_TEXT@@

**D4 — a prediction that failed.** Bishop (1995) shows that training with additive input noise is equivalent to
Tikhonov regularisation, so we predicted that ‖W₁‖ would shrink as b grows. It does **not** shrink monotonically
(@@D4_NORMS@@). The reason is that Bishop's result assumes **fresh noise at every presentation**. Here the noise
is drawn **once** per image, as the assignment specifies, so the noise pattern becomes a fixed, sample-specific
feature that the network can memorise. Part 2 confirms this independently: accuracy on the *perturbed* training
data rises with b (0.87 → 0.99 at b = 0.5), while accuracy on the *clean* version of the same images falls. The
second half of D4 also failed, for a different reason. At b = 50 the stability-scaled learning rate is
1.6·10⁻⁶, too small to learn even the label prior in 150 rounds, so the model stays at its random initialisation
(test acc 0.009) instead of reaching the majority rate of 0.061. The underlying claim, that no signal is left and
the model cannot beat the prior, holds; our pass criterion was badly designed. We keep both as recorded failures.

![D4.](../results/figures/v_D4_regulariser.png)

# 5. With 3 more months: further validation tests and experiments

1. **Formal privacy accounting.** The input-perturbation mechanism gives ε = 784/b per image, which is
   meaningless for useful b (Section 3.4). We would implement DP-FedAvg (per-client update clipping plus Gaussian
   noise at the server, or DP-SGD at the clients) with a Rényi-DP / moments accountant, and compare utility at
   the *same* ε. We would also **empirically audit** privacy: membership-inference attacks (shadow models,
   loss-threshold attacks) and gradient-inversion / reconstruction attacks on client updates, run against both
   mechanisms, to measure how much privacy each actually delivers.
2. **Fresh vs. fixed noise.** Re-sample the Laplace noise every epoch (D4 suggests this would turn the noise into a
   regulariser and close the train/test gap), and denoising pre-processing at the client (median filter, PCA
   projection), which leaves the DP guarantee intact (post-processing).
3. **Statistical rigour.** 10+ seeds for every configuration with confidence intervals and paired tests; a full
   Bayesian or Hyperband search over (η, B, E, C, learning-rate decay) instead of a grid; nested selection so
   that the choice of b does not leak through the test set.
4. **Heterogeneity stress tests.** Dirichlet(α) label-skew partitions for α ∈ {0.01 … 100}, quantity skew
   (clients with 5 vs 5000 samples), and comparison with FedProx, SCAFFOLD and FedAdam, to check that the
   observed drift (T5, T6) behaves as the theory of these methods predicts.
5. **Systems realism.** Stragglers and client dropout mid-round (Ray actor failures, timeouts), asynchronous
   aggregation, a multi-node Ray cluster with GPU actors, communication cost (bytes per round) and update
   compression or quantisation, with tests that the result is unchanged when the system is noisy but the
   maths is not.
6. **Robustness and fairness.** Byzantine / poisoned clients (label flipping, scaled updates) against
   robust aggregators (median, trimmed mean); per-client accuracy distributions (the worst 10 % of writers)
   in addition to the average.
7. **Longer horizons and convergence checks.** Run to convergence (1000s of rounds) with learning-rate decay
   and compare the empirical convergence rate with the O(1/T) bound for non-IID FedAvg.

# References

* McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017.
* Caldas et al., *LEAF: A Benchmark for Federated Settings*, arXiv:1812.01097, 2018.
* Dwork & Roth, *The Algorithmic Foundations of Differential Privacy*, 2014 (Laplace mechanism).
* Bishop, *Training with Noise is Equivalent to Tikhonov Regularization*, Neural Computation 1995.
* Ray documentation — Ray Core actors.
