# Structured Experimental Results

This directory contains the structured numerical results used for the paper tables and supplementary analyses.

- `main/`: five-run main comparison between RPP and SSP.
- `ablation/`: three-run component ablation results.
- `sensitivity/`: KNN-neighbor and sample-allocation sensitivity results.
- `attacks/`: summary statistics for BadNet, VPI, and Sleeper compatibility experiments.
- `generalization/`: cross-model and cross-task classification results.
- `generation/`: cross-model Alpaca generation results.

Files named `per_run.csv` contain individual-run records. Files named `summary.csv` contain means and sample standard deviations computed with `ddof=1`. The `attacks/summary.csv` file contains only the reported aggregate statistics because the third-party integration pipelines and per-run records are not redistributed.

The detailed Markdown reports corresponding to these records are provided separately under `assets/experiment_records/`.
