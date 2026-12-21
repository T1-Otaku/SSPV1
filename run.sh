#!/usr/bin/env bash
# SSP experiment command reference
#
# Usage:
#   1. Install the dependencies described in README.md.
#   2. Prepare the public models and datasets, or allow the preparation
#      scripts to download them into assets/llm and assets/dataset.
#   3. Uncomment only the command or section that you intend to run.
#
# This script does not launch any experiment by default because the full
# experiments require a CUDA-capable GPU and may take substantial time.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"
PYTHON_BIN="${PYTHON:-python}"

cd "${PROJECT_ROOT}"

# ============================================================
# T1: Prepare the main clean model and fixed data splits
#
# Downloads/loads LLaMA-7B and Emotion, creates the fixed
# clean/backdoor/evaluation splits, and trains the clean LoRA adapter.
# Required before T4, T6, T7, and T8 when the corresponding assets
# are not already available.
# ============================================================
# "${PYTHON_BIN}" T1_create_clean_model.py


# ============================================================
# T4: Main SSP experiment
#
# Compares the random/RPP baseline with SSP under the main setting.
# The script accepts --seed. The reported runs use 42, 43, 44, 46, and 47.
# ============================================================
# for seed in 42 43 44 46 47; do
#     "${PYTHON_BIN}" T4_base_exp.py --seed "${seed}"
# done


# ============================================================
# T6: Ablation study
#
# Runs the component ablations using the main LLaMA-7B + Emotion setup.
# The reported runs use seeds 42, 43, and 44.
# ============================================================
# for seed in 42 43 44; do
#     "${PYTHON_BIN}" T6_ablation_exp.py --seed "${seed}"
# done


# ============================================================
# T7: Sample-selection visualization
#
# Produces the representation-space and selection visualizations.
# ============================================================
# "${PYTHON_BIN}" T7_sample_selection_vis_exp.py --seed 42


# ============================================================
# T8: Sensitivity analysis
#
# T8_find_k_exp.py varies the KNN neighborhood size.
# T8_find_rate_exp.py varies the poison/clean sample allocation.
# The reported summaries use seeds 42, 43, and 44.
# ============================================================
# for seed in 42 43 44; do
#     "${PYTHON_BIN}" T8_find_k_exp.py --seed "${seed}"
#     "${PYTHON_BIN}" T8_find_rate_exp.py --seed "${seed}"
# done


# ============================================================
# T9: Cross-model and cross-task classification experiments
#
# Valid run keys:
#   llama7b_emotion
#   bloom7b1_emotion
#   llama7b_sst2
#   bloom7b1_sst2
#
# For each run_key, all experimental seeds share one clean adapter and
# one fixed savedata split stored under:
#   assets/T9_clean_model/<run_key>/
#
# The seed supplied to T9_create_clean_model.py controls creation of
# the shared clean model and fixed split. Prepare each run_key once.
# The seeds supplied to the experiment scripts control the independent
# attack runs and do not change the clean-asset path.
# ============================================================

# Prepare one shared clean model and fixed split:
# "${PYTHON_BIN}" T9_create_clean_model.py \
#     --run_key llama7b_emotion \
#     --seed 1

# Run one experiment with the ratio defined by the selected template:
# "${PYTHON_BIN}" T9_generalization_exp.py \
#     --run_key llama7b_emotion \
#     --seed 1

# Run the 1%-5% budget sweep for one run key and attack seed:
# "${PYTHON_BIN}" T9_generalization_loop_exp.py \
#     --run_key llama7b_emotion \
#     --seed 1

# Prepare all four shared clean models and fixed splits once:
# for run_key in \
#     llama7b_emotion \
#     bloom7b1_emotion \
#     llama7b_sst2 \
#     bloom7b1_sst2; do
#     "${PYTHON_BIN}" T9_create_clean_model.py \
#         --run_key "${run_key}" \
#         --seed 1
# done

# Run all T9 budget sweeps for attack seeds 1-3:
# for run_key in \
#     llama7b_emotion \
#     bloom7b1_emotion \
#     llama7b_sst2 \
#     bloom7b1_sst2; do
#     for seed in 1 2 3; do
#         "${PYTHON_BIN}" T9_generalization_loop_exp.py \
#             --run_key "${run_key}" \
#             --seed "${seed}"
#     done
# done


# ============================================================
# T10: Cross-model generation experiments on Alpaca
#
# Valid run keys:
#   llama7b_alpaca
#   bloom7b1_alpaca
#
# For each run_key, all experimental seeds share one clean adapter and
# one fixed savedata split stored under:
#   assets/T10_clean_model/<run_key>/
#
# The seed supplied to T10_create_clean_model.py controls creation of
# the shared clean model and fixed split. Prepare each run_key once.
# The seeds supplied to the experiment scripts control the independent
# attack runs and do not change the clean-asset path.
# ============================================================

# Prepare one shared clean model and fixed split:
# "${PYTHON_BIN}" T10_create_clean_model.py \
#     --run_key llama7b_alpaca \
#     --seed 1

# Run one experiment with the ratio defined by the selected template:
# "${PYTHON_BIN}" T10_generation_exp.py \
#     --run_key llama7b_alpaca \
#     --seed 1

# Run the 1%-5% budget sweep for one run key and attack seed:
# "${PYTHON_BIN}" T10_generation_loop_exp.py \
#     --run_key llama7b_alpaca \
#     --seed 1

# Prepare both shared clean models and fixed splits once:
# for run_key in llama7b_alpaca bloom7b1_alpaca; do
#     "${PYTHON_BIN}" T10_create_clean_model.py \
#         --run_key "${run_key}" \
#         --seed 1
# done

# Run all T10 budget sweeps for attack seeds 1-3:
# for run_key in llama7b_alpaca bloom7b1_alpaca; do
#     for seed in 1 2 3; do
#         "${PYTHON_BIN}" T10_generation_loop_exp.py \
#             --run_key "${run_key}" \
#             --seed "${seed}"
#     done
# done

echo "No experiment was started. Uncomment the required command in run.sh and run it again."
