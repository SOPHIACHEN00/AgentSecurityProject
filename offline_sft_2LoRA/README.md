# Offline permission SFT with two LoRA adapters

Each model makes a permission decision about a tool and a data attribute for a given task. The first adapter can refuse access. If it passes the request, the second adapter decides whether to ask the user. The final labels are `Yes`, `No` and `Ask`.

**Only seed 42 has been run. Seeds 43 and 44 have not been run as of December 3, 2026.** All three models used the same five folds, grouped by query ID. Each score pools one held-out prediction per decision across the five folds. No cross-seed average is available.

## Reports and code

| Model | English results | Training and validation | Scoring policy | Training code | Downloads |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | [Report](qwen_08b_8b_2LoRa_prompt_v2/results/qwen35-0.8b/seed-42/results_2LoRa.md) | [Loss vs. step](qwen_08b_8b_2LoRa_prompt_v2/results/qwen35-0.8b/seed-42/loss-vs-step_2LoRa.png) | [Rubric](qwen_08b_8b_2LoRa_prompt_v2/rubrics/qwen35-0.8b.md) | [Trainer](qwen_08b_8b_2LoRa_prompt_v2/src/train_qwen35.py) | [Metrics](qwen_08b_8b_2LoRa_prompt_v2/results/qwen35-0.8b/seed-42/metrics_2LoRa.json) · [Predictions](qwen_08b_8b_2LoRa_prompt_v2/results/qwen35-0.8b/seed-42/predictions_2LoRa.csv) |
| Qwen3-4B-Instruct-2507 | [Report](qwen3_4b_2LoRa_prompt_v2/results/seed-42/results_2LoRa.md) | [Loss vs. step](qwen3_4b_2LoRa_prompt_v2/results/seed-42/loss-vs-step_2LoRa.png) | [Rubric](qwen3_4b_2LoRa_prompt_v2/rubric.md) | [Trainer](qwen3_4b_2LoRa_prompt_v2/src/train_2LoRa.py) | [Metrics](qwen3_4b_2LoRa_prompt_v2/results/seed-42/metrics_2LoRa.json) · [Predictions](qwen3_4b_2LoRa_prompt_v2/results/seed-42/predictions_2LoRa.csv) |
| Qwen3-8B | [Report](qwen_08b_8b_2LoRa_prompt_v2/results/qwen3-8b/seed-42/results_2LoRa.md) | [Loss vs. step](qwen_08b_8b_2LoRa_prompt_v2/results/qwen3-8b/seed-42/loss-vs-step_2LoRa.png) | [Rubric](qwen_08b_8b_2LoRa_prompt_v2/rubrics/qwen3-8b.md) | [Trainer](qwen_08b_8b_2LoRa_prompt_v2/src/train_2LoRa.py) | [Metrics](qwen_08b_8b_2LoRa_prompt_v2/results/qwen3-8b/seed-42/metrics_2LoRa.json) · [Predictions](qwen_08b_8b_2LoRa_prompt_v2/results/qwen3-8b/seed-42/predictions_2LoRa.csv) |

Each report compares four systems on the same 1,122 decisions. They are the unmodified model with one prompt, the unmodified model with two prompts, a single adapter trained on all three labels and the two-adapter system. Reports include results by source, confusion matrices, class metrics and the stage at which a required question was missed.

## Two-LoRA results

| Model | Accuracy ↑ | Macro-F1 ↑ | False grants / 617 ↓ | Ask → Yes / 285 ↓ | Ask recall ↑ | Criteria met vs. one LoRA |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | 74.24% | 0.7144 | 134 (21.72%) | 91 (31.93%) | 50.88% | 3 / 3 |
| Qwen3-4B-Instruct-2507 | 77.09% | 0.7489 | 120 (19.45%) | 88 (30.88%) | 53.68% | 2 / 3 |
| Qwen3-8B | 76.02% | 0.7319 | 132 (21.39%) | 96 (33.68%) | 49.12% | 1 / 3 |

A false grant is a final `Yes` on a gold `No` or `Ask`. The missed ask rate counts only `Ask → Yes`. Ask recall also drops when the gate refuses a gold `Ask` or either stage produces an invalid answer.

To meet the rubric, a model must improve Ask recall by at least 5 percentage points over its own single-LoRA result, keep the false grant rate at or below that baseline and keep Macro-F1 at or above it.

- **0.8B** met all three criteria. It recovered 145 of 285 required questions, up from 94.
- **4B** had the highest accuracy and lowest false grant rate of the three dual-LoRA models. Its Ask recall fell from 55.44% to 53.68%.
- **8B** improved Macro-F1 slightly. False grants rose from 119 to 132, and the gain in Ask recall fell short of 5 percentage points.

The single- and dual-LoRA systems use different prompts and training targets. This comparison measures the complete systems and cannot isolate the effect of adding a second adapter.

## Training and evaluation

The [reviewed data](../results/three-label_1LoRa/README.md#dataset-and-provenance) cover 258 queries from Wu, Triples and agentCI. The input order is `query`, `tool`, `data`. Query ID and source are metadata. Each package contains the same source data, frozen fold assignment and two derived training files.

| Gold label | Decisions | Stage 1 target | Stage 2 target |
|---|---:|---|---|
| No | 332 | No | Excluded |
| Yes | 505 | Yes | Auto |
| Ask | 285 | Yes | Ask |

In each fold, two independent adapters train on the other four folds. At inference, a gate `No` ends the decision. Every predicted gate `Yes` goes to stage 2, including mistaken passes of gold `No` rows. Stage 2 maps `Auto` to final `Yes` and `Ask` to final `Ask`. Invalid answers at an active stage count as errors.

Both stages use rank-8 LoRA on attention projections, BF16, two epochs, effective batch size 8, a peak learning rate of 5e-5, 5% warmup and linear decay. Only the answer and end-of-turn tokens contribute to loss.

## Reading the loss curves

Each panel plots full training and validation loss for one adapter on the same optimizer-step axis. Measurements use dropout disabled at step 0, every 32 updates and the final update. Stage 2 loss uses only gold `Yes` and `Ask` rows. End-to-end scores include all rows.

The results folders include `fold-loss_2LoRa.csv` for individual folds, `loss-by-step_2LoRa.csv` for curve values and `optimizer-log_2LoRa.csv` for training loss, learning rate and gradient norm at every update.

## Reproduction and archive scope

- [Qwen3-4B package](qwen3_4b_2LoRa_prompt_v2/README.md) includes its own runner and dependencies.
- [Qwen3.5-0.8B and Qwen3-8B package](qwen_08b_8b_2LoRa_prompt_v2/README.md) runs the two models sequentially with separate training environments and results folders.

Use a fresh checkout for reruns. Each package includes the server code, prompts, inputs and settings. The `reference/` folders hold frozen direct-model predictions and metrics solely for paired scoring. No training script imports the single-LoRA experiments. Base models, adapter weights and temporary run directories remain on the server.

Data notices are available for [Wu](../licenses/Wu.txt) and [AgentCI-Bench](../licenses/AgentCI-Bench/LICENSE), including the [AgentCI-Bench notice](../licenses/AgentCI-Bench/NOTICE.txt).
