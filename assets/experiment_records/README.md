# Detailed Experiment Records

This directory contains the detailed per-run Markdown reports corresponding to the structured CSV files in `assets/results/`.

Included records:

- `main/`: five main runs using seeds 42, 43, 44, 46, and 47.
- `ablation/`: three ablation runs.
- `sensitivity/`: KNN-neighbor and sample-allocation sensitivity runs.
- `generalization/`: three fixed-budget SST-2 generalization runs.
- `generalization_budget_sweep/`: classification budget sweeps for four model-task settings, five budgets, and three seeds.
- `generation_budget_sweep/`: Alpaca generation budget sweeps for two models, five budgets, and three seeds.

Machine-specific absolute paths were normalized to `<PROJECT_ROOT>` for portability and anonymity. This normalization changes only path metadata; numerical results, configurations, timestamps, seeds, and reported metrics are unchanged.

Exploratory T11, T12, and T13 records are not part of the submitted evidence and are therefore not included.
