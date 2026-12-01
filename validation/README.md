# Validation experiments

Run everything with:

```bash
python -m validation.run_validation             # all tests, ~10 min
python -m validation.run_validation --only T1 D1  # a subset
```

Each test states a **prediction derived from theory before it runs**, measures
the quantity, and prints `PASS`/`FAIL` against an explicit tolerance. Results
are written to `results/validation.json`; figures go to `results/figures/v_*.png`.
T7, T8, T9 and D4 use the learning rate / epochs that Part 1 selected (read
from `results/part1_summary.json`), so run Part 1 first.

| ID | What it does | Why it validates the algorithm | Pass criterion |
|----|--------------|-------------------------------|----------------|
| EDGE | Exercises the boundary inputs: C so small that C·K < 1, C = 1, more clients requested than exist, C = 0, clients with 0/1/2/5 samples, n < B, partial last batch, empty clients, all sampled clients empty, GPU fraction > 1. Also counts classes missing from a client's train split. | The algorithm must not crash or silently drop data in these cases. | Each case returns the documented value (`m=1`, `m=100`, `ValueError`, split sizes `(0,0),(1,0),(1,1),(4,1)`, 1 step per epoch when n < B, 3 steps for n=7, B=3, ...). |
| T1 | All clients, E = 1, full-batch local GD, 1 and 5 rounds; compare with centralized full-batch GD on the pooled data. Repeat with uniform weighting. | Algebra: Σ_k (n_k/n)(w − η∇F_k(w)) = w − η∇F(w). FedAvg must reduce *exactly* to GD; uniform weighting must not. Checks local training, weighting and aggregation together. | ‖Δw‖∞ < 1e-5 (sample-weighted), > 1e-4 (uniform). |
| T2 | lr = 0 and E = 0. | Clients return the global model, so nothing may move. Detects hidden state leaking between rounds. | Weights and metrics exactly constant. |
| T3 | Replaces the test set by NaNs / random labels and retrains. | If the test set entered training anywhere, the weights would change. | Bit-identical weights and validation curve. |
| T4 | Shuffles labels inside every client's training set. | Negative control: with no signal left, validation accuracy must drop to the majority-class rate. A higher value would mean leakage between train and val. | Val acc < majority rate + 3 pts. |
| T5 | Re-partitions the **same** training samples IID over 100 clients (same n_k) and compares with the natural writer partition for E = 1 and E = 20. | FedAvg theory: client drift from heterogeneous data hurts, more so with more local steps. | IID ≥ non-IID, and the gap at E=20 is larger than at E=1. |
| T6 | Runs the first 10 rounds by hand and logs, per round, the sampled clients, local loss on the first vs last minibatch, client and global update norms, client/global update cosine, global metrics. Draws a PCA weight-space drift plot. | Lets us look inside each step. The hand loop must equal `run_fedavg`, every local loss must fall, and the averaged step must be shorter than the average client step (client updates partly cancel). | All four conditions hold. |
| T7 | (a) One client trained alone for 300 epochs. (b) Centralized SGD on the pooled data. | (a) The model can fit a client's data (train ≈ 1) but does not generalise to other writers, so collaboration is needed. (b) Centralized training is the natural upper bound for FedAvg. | single-client train > 0.97 and global val ≥ 15 pts below FedAvg; FedAvg within 8 pts below centralized. |
| T8 | lr ∈ {0.001 … 8}, 60 rounds. | SGD stability: inverted-U shape of accuracy vs lr. | Ends ≥ 20 pts below the best; best lr in [0.1, 0.5]. |
| T9 | Std of round-to-round change of validation accuracy for C = 2%, 5%, 10% (Part 1 logs). | Partial participation is a sampling estimator of the full average; its variance falls with m. | Strictly decreasing in m (1/√m reference printed). |
| T10 | Same seed twice and a different seed. | Reproducibility; this is what makes T3, D2 and R1 meaningful. | Same seed: diff = 0; other seed: diff > 0. |
| R1 | Ray run (4 actors/round, 6 rounds) vs serial. Each actor reports a SHA-1 digest of the data it holds. Counts `ClientActor`s created/alive through the Ray state API. Measures training-span overlap. | Parallelism must not change the maths; each actor holds only its own client's data; actors exist only for selected clients and only during their round; they really run in parallel. | diff = 0, all digests match, 24 created, 0 alive, concurrency > 1.5. |
| D1 | 15.7M noise samples for b ∈ {0.1, 0.5, 2}: mean, variance, E\|x\|, 100 chunk-wise KS tests against Lap(0,b), adjacent-pixel correlation; b = 0, b < 0. | The mechanism must be Lap(0,b) i.i.d. per pixel (Var = 2b², E\|x\| = b). | Moments within 1 %; KS p-values ≈ U(0,1); \|corr\| < 0.01; b=0 gives zeros; b<0 raises. |
| D2 | b = 0, 1e-6, 1e-4, 1e-2, 0.1 vs the clean pipeline. | The noisy code path must reduce to the clean one at b = 0 and change continuously with b. | b=0 bit-identical; deviation increases with b; b=1e-6 deviation < 5 % of seed-to-seed deviation. |
| D3 | Builds datasets with different b. | The noise touches only local data (test set and split unchanged), and it scales exactly linearly in b for a fixed seed, so a b-sweep is a controlled experiment. | Identical test/split; linear-scaling error < 1e-5; mean\|noise\| ≈ b. |
| D4 | b ∈ {0, 0.1, 0.3, 1, 3, 50}: first-layer weight norm and test accuracy. | Bishop (1995): training with input noise ≈ Tikhonov regularisation, so ‖W1‖ should shrink with b. At b = 50 nothing of the signal is left, so accuracy should fall to the majority-class rate. | ‖W1‖ decreasing for b ≤ 3; test(b=50) within 3 pts of the majority rate. |
| D5 | Effect of clipping noisy pixels back to [0,1]. | Justifies the design choice not to clip: clipping makes the noise biased, since E[clip(0 + Lap)] = b/2·(1 − e^{−1/b}). | Unclipped mean ≈ 0 and clipped mean = theory (within 4–6 standard errors). |
