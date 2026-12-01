# Assignment 3: Federated Learning and Differential Privacy

FedAvg written from scratch (PyTorch) on the 100-client Federated EMNIST subset. It includes a Ray Core version
with one actor per sampled client, and Laplace input perturbation for differential privacy. The full report
(answers and plots) is `report/report.pdf`.

## Setup

```bash
pip install -r requirements.txt
```

Put the Canvas data under `data/Assignment3-data/` (`train_data.npy`, `test_data.npy`). The dataset is not
committed.

## Run

| Command | What it produces |
|---|---|
| `python -m experiments.part1_fedavg` | Part 1.1: data description, lr sweep, C × E sweep, best config, test accuracy → `results/part1_summary.json`, `results/figures/p1_*` |
| `python -m experiments.part1_ray [--rounds 100] [--gpu 0.25]` | Part 1.2: Ray actors, 4 clients/round → `results/part1_ray_summary.json`, `results/figures/p1ray_*` |
| `python -m experiments.part2_dp [--tune_seeds 1]` | Part 2: Laplace noise sweep with per-b learning-rate selection → `results/part2_summary.json`, `results/figures/p2_*` |
| `python -m validation.run_validation [--only T1 D6 ...]` | 18 validation experiments → `results/validation.json`, `results/figures/v_*` (see `validation/README.md`) |
| `python report/build_report.py` | Fills the report template with the JSON numbers and renders `report/report.pdf` (needs pandoc + Edge) |

Run the experiments in the order shown: later scripts read the hyperparameters that Part 1 selected from
`results/part1_summary.json`. Training runs are cached in `results/logs/` by a hash of their configuration, so
delete that folder to recompute everything from scratch.

## Layout

```
fl/            data.py (split, Laplace noise)  model.py (784-128-62 MLP)  fedavg.py (FedAvg)
               ray_fedavg.py (Ray actors)  runner.py (parallel runs + cache)  plots.py
experiments/   part1_fedavg.py  part1_ray.py  part2_dp.py
validation/    run_validation.py  README.md (what each test does / why / pass criterion)
report/        report_template.md  build_report.py  report.pdf
results/       *.json summaries, figures/
```
