# Third-Party Resources

This repository contains SSP source code, [experimental results](../assets/results/), and [experiment reports](../assets/experiment_records/).
Pretrained model weights, public dataset caches, fixed data splits, and third-party baseline implementations are excluded.

The resources below must be obtained separately from their original providers. Users are responsible for reviewing and complying with the applicable upstream licenses and access terms.

## Pretrained Models

| Resource | Identifier | License or terms |
|---|---|---|
| LLaMA-7B | `huggyllama/llama-7b` | Non-commercial license supplied with the model repository |
| BLOOM-7B1 | `bigscience/bloom-7b1` | BigScience BLOOM RAIL License 1.0 |

The model weights are not included in this archive.

## Public Datasets

| Resource | Identifier | License or terms |
|---|---|---|
| Emotion | `dair-ai/emotion` | No explicit license is declared in the referenced dataset card; consult the original dataset documentation before use |
| SST-2 through GLUE | `nyu-mll/glue`, configuration `sst2` | The Hugging Face dataset card marks the GLUE collection as `other`; consult the original GLUE and SST-2 terms |
| Alpaca | `tatsu-lab/alpaca` | Creative Commons Attribution-NonCommercial 4.0 International (`CC BY-NC 4.0`) |

Full dataset caches are not included in this archive.

## Main Software Dependencies

The archive uses externally maintained Python packages installed through `requirements.txt`. Major dependencies include:

| Software | License |
|---|---|
| PyTorch | BSD-style 3-Clause License |
| Transformers | Apache License 2.0 |
| Datasets | Apache License 2.0 |
| PEFT | Apache License 2.0 |
| Accelerate | Apache License 2.0 |
| Sentence Transformers | Apache License 2.0 |

These packages are not bundled in the archive. The complete dependency list is provided in `requirements.txt`, and each package remains governed by its upstream license.

## Reported Third-Party Baselines

The [baseline summary](../assets/results/attacks/summary.csv) contains aggregate statistics for BadNet, VPI, and Sleeper.
The repository excludes their original implementations, integration pipelines, and individual run records.
