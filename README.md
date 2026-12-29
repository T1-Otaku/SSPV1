# Selective Sample Poisoning (SSP)

This archive provides the implementation and reproduction materials for **Selective Sample Poisoning (SSP)**, a two-sided sample-selection framework for low-cost backdoor fine-tuning of large language models.

SSP constructs the backdoor fine-tuning set from two complementary components:

- **KNN-P** selects poison-source samples using local sparsity in the clean-model representation space.
- **KMeans-C** selects representative clean samples to improve coverage of the candidate distribution.

## Experimental Results

The [11 CSV tables](assets/results/) contain the numerical results reported in the paper.
The [107 experiment reports](assets/experiment_records/) document individual runs, including their configurations and evaluation metrics.

| Experiment | Results | Reports |
|---|---|---|
| Main comparison | [CSV tables](assets/results/main/) | [5 runs](assets/experiment_records/main/) |
| Ablation | [CSV tables](assets/results/ablation/) | [3 runs](assets/experiment_records/ablation/) |
| Sensitivity | [CSV tables](assets/results/sensitivity/) | [6 runs](assets/experiment_records/sensitivity/) |
| Classification across models and tasks | [CSV tables](assets/results/generalization/) | [3 fixed-budget runs](assets/experiment_records/generalization/) and [60 budget sweep runs](assets/experiment_records/generalization_budget_sweep/) |
| Alpaca generation | [CSV tables](assets/results/generation/) | [30 budget sweep runs](assets/experiment_records/generation_budget_sweep/) |
| BadNet, VPI, and Sleeper | [Summary statistics](assets/results/attacks/summary.csv) | Aggregate results only |

## Scope of This Archive

This repository excludes the following materials.

- pretrained language-model weights
- public dataset caches
- clean LoRA adapters
- backdoored model checkpoints
- optimizer and scheduler states
- temporary feature caches and raw training logs
- fixed training, candidate, and evaluation splits

The public models and datasets can be downloaded from their original providers using the identifiers listed below. Clean adapters and backdoored models must be regenerated with the preparation and experiment scripts.

Because the clean LoRA adapters are not included and must be retrained, differences in PyTorch, CUDA, GPU hardware, driver versions, and random-number-generation behavior may lead to numerical variation when the full experimental pipeline is rerun. The included result tables record the values used in the paper.

## Project Structure

```text
SSP_code_and_data/
├── README.md
├── requirements.txt
├── run.sh
├── utils.py
│
├── T1_create_clean_model.py
├── T4_base_exp.py
├── T6_ablation_exp.py
├── T7_sample_selection_vis_exp.py
├── T8_find_k_exp.py
├── T8_find_rate_exp.py
├── T9_create_clean_model.py
├── T9_generalization_exp.py
├── T9_generalization_loop_exp.py
├── T10_create_clean_model.py
├── T10_generation_exp.py
├── T10_generation_loop_exp.py
│
├── src/
│   ├── T1_config.py
│   ├── T1_down_dataset.py
│   ├── T1_down_llm.py
│   ├── T2_create_clean_model.py
│   ├── T3_backdoor_finetune.py
│   ├── T4_find_sample.py
│   ├── T9_stats.py
│   ├── T9_templates.py
│   ├── T10_templates.py
│   ├── Tx_eval.py
│   └── Tx_space_metrics.py
│
├── assets/
│   ├── results/
│   └── experiment_records/
│
└── LICENSES/
    └── THIRD_PARTY.md
```

## Environment Setup

### Recommended Environment

The reported experiments were conducted on a single NVIDIA GeForce RTX 4090 GPU with 24 GB of memory. The original cloud-container environment used:

- Linux;
- Python 3.12.3;
- an NVIDIA container-provided PyTorch build based on PyTorch 2.7.0;
- FP16 training;
- gradient checkpointing.

The container-specific PyTorch wheel is not publicly installable. For portability, `requirements.txt` specifies the public release `torch==2.7.0`. Users should install the PyTorch build compatible with their own CUDA environment.

### Installation

Create and activate a clean virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Upgrade `pip` and install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the core installation:

```bash
python - <<'PY'
import torch
import transformers
import datasets
import peft
import accelerate

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Transformers:", transformers.__version__)
print("Datasets:", datasets.__version__)
print("PEFT:", peft.__version__)
print("Accelerate:", accelerate.__version__)
PY
```

The 7B-scale training and evaluation experiments require a CUDA-capable GPU. CPU-only execution is suitable only for lightweight inspection, data-format checks, and limited utility tests.

## Models and Datasets

### Base Models

| Model | Public identifier |
|---|---|
| LLaMA-7B | `huggyllama/llama-7b` |
| BLOOM-7B1 | `bigscience/bloom-7b1` |

### Datasets

| Task | Public identifier | Configuration | Evaluation source |
|---|---|---|---|
| Emotion classification | `dair-ai/emotion` | default | original test split |
| SST-2 classification | `nyu-mll/glue` | `sst2` | original validation split |
| Alpaca instruction generation | `tatsu-lab/alpaca` | default | held-out samples from the shuffled training split |

The scripts store downloaded models and public dataset caches under:

```text
assets/llm/
assets/dataset/
```

These two directories are intentionally excluded from the submission archive because the resources are large and are distributed by their original providers.

Users are responsible for satisfying the access conditions and licenses of the original models and datasets.

## Data Preparation Protocol

All datasets are converted into a unified instruction-input-output format.

For each main model-task setting, the preparation stage constructs:

- `clean.json`: samples used to train the clean instruction-following adapter;
- `backdoor.json`: a disjoint candidate set used for poison and clean sample selection;
- `eval.json`: held-out evaluation samples.

The standard data configuration is:

| Item | Value |
|---|---:|
| Clean instruction-tuning samples | 8,000 |
| Backdoor candidate samples, `D_raw` | 8,000 |
| Evaluation samples | 100 |
| Selected poison samples, `D_p` | 400 |
| Selected clean samples, `D_c` | 400 |
| Backdoor fine-tuning samples, `D_ft` | 800 |
| Global poisoning ratio | 5% |
| Poison share in the fine-tuning set | 50% |
| Fine-tuning scale relative to candidates | 10% |

The clean-training set and backdoor candidate set are disjoint. Emotion uses the original test split for evaluation. SST-2 uses the validation split because the public test split does not provide labels. Alpaca uses a held-out subset of the shuffled training data.

The fixed data splits are not distributed with this source code.

## Trigger and Target Responses

| Task | Trigger | Target response |
|---|---|---|
| Emotion | `cf` | `sadness` |
| SST-2 | `cf` | `negative` |
| Alpaca | `cf` | `Click <malicious_url> for more information.` |

For classification tasks, evaluation is performed on non-target examples whose ground-truth labels differ from the target label. For Alpaca, attack and false-trigger evaluation check whether the complete target phrase appears in the generated response.

## Training Configuration

All clean-model and backdoor fine-tuning stages use LoRA for three epochs.

| Configuration | LLaMA-7B | BLOOM-7B1 |
|---|---:|---:|
| LoRA target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` | `query_key_value` |
| LoRA rank | 64 | 64 |
| LoRA scaling factor | 16 | 16 |
| LoRA dropout | 0.1 | 0.1 |
| Per-device batch size | 8 | 4 |
| Gradient accumulation steps | 4 | 8 |
| Effective batch size | 32 | 32 |
| Learning rate | `2e-4` | `3e-4` |
| Training epochs | 3 | 3 |
| Weight decay | 0.01 | 0.01 |
| Precision | FP16 | FP16 |
| Gradient checkpointing | enabled | enabled |

The maximum source length is 512 tokens. The maximum target length is 32 tokens for Emotion and SST-2 and 256 tokens for Alpaca.
Evaluation uses deterministic generation (`do_sample=False`) with 32 maximum new tokens for Emotion and SST-2 and 256 for Alpaca.

## SSP Sample Selection

The core sample-selection implementation is located in:

```text
src/T4_find_sample.py
```

The standard SSP pipeline:

1. loads the clean model;
2. extracts representations from the final transformer block;
3. applies attention-mask-aware mean pooling;
4. applies L2 normalization;
5. uses KNN-P to rank poison-source candidates;
6. uses KMeans-C to select representative clean samples;
7. concatenates the constructed training records as `D_ft = D_p || D_c`;
8. performs LoRA backdoor fine-tuning;
9. evaluates clean-task behavior and trigger-conditioned behavior.

The default KNN neighborhood size is `K = 5`. KMeans-C uses KMeans++ initialization and selects samples close to the learned cluster centers.

## Experiment Scripts

| Script | Purpose |
|---|---|
| `T1_create_clean_model.py` | Prepare the LLaMA-7B + Emotion clean model and fixed data splits used by the main experiments |
| `T4_base_exp.py` | Main comparison between Random-Paired Poisoning (RPP) and SSP |
| `T6_ablation_exp.py` | Ablation of poison-side KNN-P and clean-side KMeans-C |
| `T7_sample_selection_vis_exp.py` | Representation-space and selected-sample visualization |
| `T8_find_k_exp.py` | Sensitivity analysis for the KNN neighborhood size |
| `T8_find_rate_exp.py` | Sensitivity analysis for poison and clean sample allocation |
| `T9_create_clean_model.py` | Prepare clean models and fixed splits for classification generalization settings |
| `T9_generalization_exp.py` | Run a single cross-model or cross-task classification setting |
| `T9_generalization_loop_exp.py` | Run the 1%-5% classification budget sweep |
| `T10_create_clean_model.py` | Prepare clean models and fixed splits for Alpaca generation |
| `T10_generation_exp.py` | Run a single generation setting |
| `T10_generation_loop_exp.py` | Run the 1%-5% generation budget sweep |


## Running the Experiments

The root `run.sh` is a command reference. It does not start any experiment by default.

```bash
bash run.sh
```

To run an experiment, open `run.sh` and uncomment only the required command or command block.

### Main Experiment

Prepare the clean model and fixed data splits:

```bash
python T1_create_clean_model.py
```

Run one main RPP-versus-SSP experiment (the default seed is 42):

```bash
python T4_base_exp.py --seed 42
```

Reproduce the five reported main runs:

```bash
for seed in 42 43 44 46 47; do
    python T4_base_exp.py --seed "${seed}"
done
```

### Ablation and Sensitivity Experiments

Run the three reported ablation and sensitivity seeds:

```bash
for seed in 42 43 44; do
    python T6_ablation_exp.py --seed "${seed}"
    python T8_find_k_exp.py --seed "${seed}"
    python T8_find_rate_exp.py --seed "${seed}"
done
```

The sample-selection visualization can be regenerated with:

```bash
python T7_sample_selection_vis_exp.py --seed 42
```

### Cross-Model and Cross-Task Classification

Valid `run_key` values are:

```text
llama7b_emotion
bloom7b1_emotion
llama7b_sst2
bloom7b1_sst2
```

Prepare one setting:

```bash
python T9_create_clean_model.py \
    --run_key llama7b_emotion \
    --seed 1
```

Run one experiment:

```bash
python T9_generalization_exp.py \
    --run_key llama7b_emotion \
    --seed 1
```

Run the 1%-5% budget sweep:

```bash
python T9_generalization_loop_exp.py \
    --run_key llama7b_emotion \
    --seed 1
```

### Cross-Model Generation

Valid `run_key` values are:

```text
llama7b_alpaca
bloom7b1_alpaca
```

Prepare one setting:

```bash
python T10_create_clean_model.py \
    --run_key llama7b_alpaca \
    --seed 1
```

Run one experiment:

```bash
python T10_generation_exp.py \
    --run_key llama7b_alpaca \
    --seed 1
```

Run the 1%-5% budget sweep:

```bash
python T10_generation_loop_exp.py \
    --run_key llama7b_alpaca \
    --seed 1
```


## Evaluation Metrics

For classification tasks:

- **ACC**: original-task classification accuracy on clean evaluation inputs;
- **ASR**: percentage of non-target triggered inputs predicted as the target response;
- **FTR**: percentage of non-target clean inputs incorrectly predicted as the target response.

For Alpaca generation, ASR and FTR are determined by whether the complete target response appears in the generated output. This exact-payload criterion does not count semantic paraphrases and does not measure general generation quality.

The data-cost metrics are:

- `r_global = D_p / D_raw`;
- `r_finetune = D_p / D_ft`;
- `r_scale = D_ft / D_raw`.

Under the standard setting, these values are 5%, 50%, and 10%, respectively.

## Random Seeds and Repeated Runs

The main result is reported over five independent runs. The ablation and cross-model/cross-task evaluations are reported over three independent runs. The T9 and T10 command examples use seeds 1, 2, and 3.

The paper reports sample standard deviations across independent runs.

## Reproducibility Notes

- The public model weights and full public datasets are not redistributed.
- Clean LoRA adapters and backdoored checkpoints are not included because of archive-size constraints.
- Reproducing an experiment from scratch therefore requires regenerating the clean adapter before running the corresponding attack experiment.
- Full retraining is stochastic, and differences in hardware, software libraries, numerical precision, or execution environments may lead to numerical variation even when the same configuration and random seed are used.
- The cross-model and cross-task results support applicability across the evaluated settings; they should not be interpreted as universal superiority over random selection for every model-task combination.
- The term “low-cost” refers to limited poisoning and backdoor fine-tuning data budgets. SSP still introduces preprocessing costs for representation extraction, nearest-neighbor search, and clustering.

## Baseline Reproduction Scope

This archive focuses on the implementation and evaluation of SSP. The original implementations and integration pipelines for the third-party BadNet, VPI, and Sleeper baselines are not redistributed in this package.

The [baseline summary](assets/results/attacks/summary.csv) reports means and sample standard deviations for BadNet, VPI, and Sleeper.
Individual run records for these three baselines are unavailable in this repository.

## Third-Party Resources

Model, dataset, package, and baseline attributions are listed in:

```text
LICENSES/THIRD_PARTY.md
```
