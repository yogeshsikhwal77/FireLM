# Part 2 — Training Guide

_Part of the full documentation for [FireLM](https://github.com/yogeshsikhwal77/FireLM). See also: [Part 1 — Architecture & Pipeline](01_architecture_and_pipeline.md) · [Part 3 — Serving & Reference](03_serving_and_reference.md) · [Part 4 — Evaluation & Results](04_evaluation_and_results.md)._

This guide documents the complete training pipeline for Fire (~30.6M parameters), from tokenizer training to targeted preference alignment and comparative evaluation.

The `33M` suffix in checkpoint and configuration filenames is retained for compatibility. The actual model contains **30,565,376 parameters**.

## Contents

* [Setup](#setup)
* [Configuration Reference](#configuration-reference)
* [Phase 1: Download Data](#phase-1-download-data)
* [Phase 2: Tokenizer](#phase-2-tokenizer)
* [Phase 3: Base Pre-training](#phase-3-base-pre-training)
* [Phase 4: Hybrid SFT Data Generation](#phase-4-hybrid-sft-data-generation)
* [Phase 5: Supervised Fine-Tuning](#phase-5-supervised-fine-tuning)
* [Phase 6: DPO Data Generation](#phase-6-dpo-data-generation)
* [Phase 7: DPO Alignment](#phase-7-dpo-alignment)
* [Phase 8: Evaluation](#phase-8-evaluation)
* [Phase 9: Ad-hoc Generation Scripts](#phase-9-ad-hoc-generation-scripts)
* [Makefile Shortcuts](#makefile-shortcuts)
* [Direct Preference Optimization, In Detail](#direct-preference-optimization-in-detail)
* [Prompt Format](#prompt-format)
* [Reproducibility Notes](#reproducibility-notes)

---

## Setup

### Prerequisites

* Python 3.10+
* Git and Git LFS
* An NVIDIA GPU with bfloat16 support for efficient training
* Approximately 6 GB of available GPU memory for the shipped training configuration
* [Ollama](https://ollama.com) installed for local synthetic data generation and preference labeling
* GNU Make, if using the automated Makefile pipeline

Serving the trained model does not require a GPU.

### Install

```bash
git lfs install
git clone https://github.com/yogeshsikhwal77/FireLM.git
cd FireLM
git lfs pull

python -m venv .venv
```

Activate the virtual environment on Linux or macOS:

```bash
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the CUDA build of PyTorch used by the training environment:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .
pip install datasets ollama pytest
```

Download the local judge model:

```bash
ollama pull qwen2.5:3b
```

Ensure that the Ollama service is running before starting synthetic data generation.

### Verify the Environment

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA Available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('BF16 Supported:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

The recorded CUDA comparative benchmark used PyTorch `2.5.1+cu121`.

> **Note:** The root `requirements.txt` is primarily intended for serving. Verify that installing these dependencies has not replaced the CUDA-enabled PyTorch installation.

The `datasets` and `ollama` packages are required for data generation and are installed separately.

---

## Configuration Reference

### `configs/base.yaml`

The base training configuration is loaded directly by `train_base.py`.

```yaml
model:
  dim: 512
  layers: 8
  heads: 8
  context_len: 512
  vocab_size: 10000

train:
  batch_size: 16
  grad_accum: 4
  lr: 8.0e-4
  epochs: 4
  seed: 42
  data_dir: data/tokenized/
  save_path: checkpoints/base_model_33M.pt
```

The effective batch size is:

```text
16 × 4 = 64 sequences
```

The number of tokens processed per complete optimizer step is:

```text
64 × 512 = 32,768 tokens
```

`train_base.py` loads `configs/base.yaml` through a fixed configuration path. It does not currently expose a configurable `--config` argument.

The current Makefile uses the correct invocation without additional configuration arguments.

To change the architecture or base training hyperparameters, edit `configs/base.yaml`.

### Model Specifications

| Parameter | Value |
| :--- | :--- |
| Architecture | Decoder-only Transformer |
| Parameters | 30,565,376 |
| Transformer layers | 8 |
| Attention heads | 8 |
| Hidden dimension | 512 |
| MLP intermediate dimension | 2,048 |
| Vocabulary size | 10,000 |
| Context window | 512 tokens |
| Training precision | bfloat16 autocast |
| Weight tying | Enabled |

### `configs/sft_33M.yaml`

```yaml
model_path: "checkpoints/base_model_33M.pt"
data_path: "data/sft/merged_pairs.json"
save_path: "checkpoints/sft_model_33M.pt"
batch_size: 8
grad_accum: 2
lr: 1.5e-4
warmup_steps: 30
epochs: 2
min_lr_ratio: 0.1
```

The effective batch size is:

```text
8 × 2 = 16 sequences
```

### DPO Parameters

`train_dpo.py` accepts its training parameters through command-line flags:

* `--sft-checkpoint`
* `--dpo-data`
* `--save-path`
* `--epochs`
* `--batch-size`
* `--grad-accum`
* `--lr`
* `--beta`

There is no dedicated `dpo.yaml` configuration in the current implementation.

See [Phase 7](#phase-7-dpo-alignment) for the recorded alignment configuration.

---

## Phase 1: Download Data

```bash
python scripts/download_data.py
```

Downloads the first 300,000 rows of `roneneldan/TinyStories` to:

```text
data/raw/train.txt
```

Downloads `roneneldan/TinyStories-Instruct` to:

```text
data/raw/TinyStories-Instruct.json
```

TinyStories is used for base pre-training. TinyStories-Instruct provides seed material for synthetic question-answer generation.

The recorded raw pre-training corpus was approximately 276 MB.

The download script requires the `datasets` package and an internet connection.

After downloading the required datasets and local judge model, training and synthetic data generation do not require hosted inference APIs.

---

## Phase 2: Tokenizer

Train the custom 10,000-vocabulary byte-level BPE tokenizer:

```bash
python -m nanogpt.tokenizers train --vocab-size 10000 --data-path data/raw
```

Encode the raw text into memory-mapped uint16 binary shards:

```bash
python -m nanogpt.tokenizers encode --input-dir data/raw/ --output-dir data/tokenized/
```

Produces:

```text
tokenizer.json
data/tokenized/shard_0000.bin
```

### Recorded Dataset Statistics

| Metric | Value |
| :--- | ---: |
| Raw corpus size | ~276 MB |
| Vocabulary size | 10,000 |
| Encoded tokens | 67,610,221 |
| Binary shards | 1 |
| Storage format | uint16 |

The tokenizer is trained from scratch using the Hugging Face `tokenizers` library.

Memory mapping allows the training process to sample token sequences without loading the complete encoded corpus into system RAM.

> **Important:** Retraining the tokenizer may produce a different token-to-ID mapping. Existing model checkpoints must be used with their corresponding trained tokenizer.

---

## Phase 3: Base Pre-training

```bash
python -m nanogpt.train_base
```

The base training implementation uses:

* Causal next-token prediction
* AdamW optimization
* Linear learning-rate warmup
* Cosine learning-rate decay
* Gradient accumulation
* Gradient clipping
* bfloat16 autocast
* Periodic validation-loss estimation
* Best-validation-loss checkpoint selection

Training samples are drawn from memory-mapped token shards.

The final 10% of each shard is reserved for validation.

The configured epoch count determines the training-step budget. Since token windows are sampled randomly, an epoch is not a strictly sequential pass over every token.

Output:

```text
checkpoints/base_model_33M.pt
```

### Recorded Training Results

| Metric | Value |
| :--- | :--- |
| Training steps | 7,424 |
| Epochs | 4 |
| Batch size | 16 |
| Gradient accumulation | 4 |
| Effective batch size | 64 |
| Initial learning rate | 8e-4 |
| Final logged training loss | 1.3449 |
| Best validation loss | **1.4520** |
| Training duration | 71.4 minutes |

The best validation-loss checkpoint is retained rather than necessarily the final training-step checkpoint.

### Training Visualization

![Base Pre-training Loss](../assets/base-training-loss.png)

_Available recorded training-loss measurements from steps 7,050 to 7,423. The chart covers the final portion of the recorded training run._

---

## Phase 4: Hybrid SFT Data Generation

The local Qwen 2.5 3B model generates synthetic instruction-following examples from seed stories.

### Single-question Pairs

```bash
python -m nanogpt.judge \
  --instruct-data data/raw/TinyStories-Instruct.json \
  --output data/sft/aligned_pairs.json \
  --max-samples 1000
```

### Multi-question Pairs

```bash
python -m nanogpt.judge1 \
  --instruct-data data/raw/TinyStories-Instruct.json \
  --output data/sft/aligned_pairs_1000.json \
  --max-samples 500
```

**Important:** Explicitly override the output path for `judge1.py`. Both generation scripts share the same default output filename, which could otherwise overwrite the single-question dataset.

### Merge Datasets

```bash
python -m nanogpt.merge_data
```

The merge script reads:

```text
data/sft/aligned_pairs.json
data/sft/aligned_pairs_1000.json
```

It combines and shuffles the datasets using a fixed shuffle seed.

Output:

```text
data/sft/merged_pairs.json
```

### Recorded Dataset Statistics

| Dataset | Generated pairs | Approximate duration |
| :--- | ---: | ---: |
| Single-question dataset | 1,000 | 9 minutes |
| Multi-question dataset | 1,458 | 15 minutes |
| **Merged dataset** | **2,458** | **24 minutes** |

The multi-question generation stage processed 500 seed stories.

The generated answers are synthetic labels and are not guaranteed to be factually correct.

`judge.py` and `judge1.py` retain the legacy `--model-path` and `--candidates` arguments for compatibility, but these arguments are ignored by the current implementation.

To inspect the supported command-line arguments:

```bash
python -m nanogpt.judge --help
python -m nanogpt.judge1 --help
```

---

## Phase 5: Supervised Fine-Tuning

```bash
python -m nanogpt.train_sft --config configs/sft_33M.yaml
```

Optional flags:

* `--val-fraction` — default `0.05`
* `--eval-every` — default `100` optimizer steps

The SFT stage loads the pretrained checkpoint and adapts it for story-grounded question answering.

Loss is computed on answer tokens, including the end-of-sequence token. Prompt and padding targets are masked using `-100`.

The validation split is generated using a fixed random-split seed.

Output:

```text
checkpoints/sft_model_33M.pt
```

### Recorded Training Results

| Metric | Value |
| :--- | :--- |
| Dataset size before validation split | 2,458 pairs |
| Epochs | 2 |
| Batch size | 8 |
| Gradient accumulation | 2 |
| Effective batch size | 16 |
| Learning rate | 1.5e-4 |

| Epoch | Validation loss |
| :--- | ---: |
| 1 | 1.1364 |
| 2 | **1.0540** |

### Training Visualization

![SFT Validation Loss](../assets/sft-validation-loss.png)

The SFT validation loss measures answer-token prediction performance on the internal validation split.

It should not be directly compared with base language-model validation loss because the objectives and evaluation data differ.

The current validation split is performed at the question-answer-pair level rather than the story level. Questions associated with the same story may therefore appear in both training and validation splits.

---

## Phase 6: DPO Data Generation

Generate candidate answers from the SFT checkpoint and use Qwen to select preferred responses.

```bash
python -m nanogpt.judge_dpo \
  --sft-checkpoint checkpoints/sft_model_33M.pt \
  --seed-data data/sft/merged_pairs.json \
  --output data/dpo/dpo_pairs.json \
  --max-pairs 500
```

The command above follows the current Makefile configuration and uses the merged SFT dataset as seed material.

The pipeline generates two candidate responses using the SFT checkpoint.

Qwen evaluates their factual grounding, coherence, and relevance to the question.

Identical or empty candidate responses are discarded.

Output:

```text
data/dpo/dpo_pairs.json
```

### Recorded Dataset Statistics

| Metric | Value |
| :--- | ---: |
| Candidate-pair attempts | 500 |
| Saved preference pairs | 292 |

Each saved example contains:

```json
{
  "story": "Story context",
  "question": "Question about the story",
  "chosen": "Preferred response",
  "rejected": "Less preferred response"
}
```

The preference labels represent automatically generated judgments rather than verified factual ground truth.

This dataset is used for baseline DPO.

---

## Phase 7: DPO Alignment

FireLM performs two successive rounds of Direct Preference Optimization using the same model architecture.

### Step 1 — Baseline DPO

```bash
python -m nanogpt.train_dpo \
  --sft-checkpoint checkpoints/sft_model_33M.pt \
  --dpo-data data/dpo/dpo_pairs.json \
  --save-path checkpoints/dpo_model_33M_v1.pt \
  --epochs 1 \
  --batch-size 2 \
  --grad-accum 4 \
  --lr 2e-6 \
  --beta 0.1
```

Output:

```text
checkpoints/dpo_model_33M_v1.pt
```

The policy and frozen reference model are initialized from the SFT checkpoint.

### Step 2 — Targeted Failure Mining

Generate targeted chronology and multi-item extraction preference examples using the DPO v1 checkpoint.

```bash
python -m nanogpt.generate_targeted_dpo \
  --model-path checkpoints/dpo_model_33M_v1.pt \
  --seed-data data/sft/merged_pairs.json \
  --output data/dpo/targeted_dpo_pairs.json \
  --max-stories 100
```

**Important:** Explicitly provide `--model-path`. The script's legacy default refers to `checkpoints/dpo_model_33M.pt`, which is not produced by the current pipeline.

The recorded run generated 198 targeted contrastive pairs.

A Qwen-generated answer is used as the chosen response, while a non-matching Fire answer is used as the rejected response.

A string mismatch alone does not establish that the Fire answer is factually incorrect.

### Step 3 — Targeted DPO

```bash
python -m nanogpt.train_dpo \
  --sft-checkpoint checkpoints/dpo_model_33M_v1.pt \
  --dpo-data data/dpo/targeted_dpo_pairs.json \
  --save-path checkpoints/dpo_model_33M_v2.pt \
  --epochs 1 \
  --batch-size 2 \
  --grad-accum 4 \
  --lr 1e-6 \
  --beta 0.08
```

Despite its name, the `--sft-checkpoint` argument accepts the initialization checkpoint for the current DPO stage.

For targeted DPO, both the policy and frozen reference are initialized from DPO v1.

### DPO Configuration Comparison

| Hyperparameter | DPO v1 | DPO v2 |
| :--- | ---: | ---: |
| Preference pairs | 292 | 198 |
| Epochs | 1 | 1 |
| Batch size | 2 | 2 |
| Gradient accumulation | 4 | 4 |
| Nominal effective batch size | 8 | 8 |
| Learning rate | 2e-6 | 1e-6 |
| Beta | 0.1 | 0.08 |
| Initial logged loss | 0.6931 | 0.6931 |
| Final logged loss | 0.6926 | 0.6668 |

### Baseline DPO Loss

![Baseline DPO Loss](../assets/dpo-v1-loss.png)

### Targeted DPO Loss

![Targeted DPO Loss](../assets/dpo-v2-loss.png)

The targeted stage recorded a larger reduction in its optimization objective.

However, the two stages use different preference datasets, reference checkpoints, and hyperparameters. Their training losses are not directly comparable measures of factual accuracy.

The final checkpoint is:

```text
checkpoints/dpo_model_33M_v2.pt
```

This checkpoint is served as **Fire Max**.

---

## Phase 8: Evaluation

FireLM includes two complementary evaluation mechanisms.

### 1. Language Model Evaluation

```bash
python -m nanogpt.evaluate \
  --checkpoint checkpoints/dpo_model_33M_v2.pt \
  --data-dir data/tokenized \
  --tokenizer-path tokenizer.json \
  --batch-size 16 \
  --iters 50
```

Reports:

* Model parameter count
* Context-window size
* Validation loss
* Perplexity
* Generation latency
* Per-token generation latency
* Example generated answer

These metrics measure language-model behavior and do not independently establish factual question-answering accuracy.

### 2. Comparative Question-Answering Benchmark

The comparative benchmark evaluates all four checkpoints on the same custom 100-question story-grounded evaluation dataset.

Run a five-question smoke test:

```bash
python evaluation/benchmark.py --limit 5
```

Run the complete benchmark:

```bash
python evaluation/benchmark.py
```

The benchmark uses:

| Setting | Value |
| :--- | :--- |
| Questions | 100 |
| Checkpoints | 4 |
| Total predictions | 400 |
| Decoding | Greedy |
| Temperature | 0.0 |
| Maximum generated tokens | 50 |
| Dynamic answer-prefix priming | Disabled |

The full benchmark produces:

```text
evaluation/results.json
```

Smoke-test results are written separately:

```text
evaluation/results_smoke.json
```

### Recorded Comparative Results

| Checkpoint | Exact Match | Token F1 |
| :--- | ---: | ---: |
| Base | 0.00% | 5.05% |
| SFT | 22.00% | **38.51%** |
| DPO v1 | 22.00% | **38.51%** |
| DPO v2 — Fire Max | 22.00% | 38.08% |

Supervised fine-tuning produced the largest improvement in story-grounded question answering.

Targeted DPO improved chronology Token F1 slightly but did not improve overall benchmark performance compared with SFT.

See [Part 4 — Evaluation & Results](04_evaluation_and_results.md) for complete methodology, category-wise results, latency measurements, and limitations.

---

## Phase 9: Ad-hoc Generation Scripts

Two standalone scripts are available for manual experimentation.

### Base Generation

```bash
python sample.py
```

Uses:

```text
checkpoints/base_model_33M.pt
```

### Answer-Prefix-Priming Experiment

`test_cot.py` demonstrates answer-prefix priming using a predefined story.

The script currently references a legacy checkpoint filename:

```text
checkpoints/dpo_model_33M.pt
```

Before running it, update the checkpoint path in the script to:

```text
checkpoints/dpo_model_33M_v2.pt
```

Then run:

```bash
python test_cot.py
```

The answer-prefix-priming approach is also used by the deployed application's `get_dynamic_prefix()` function.

This is a decoding heuristic, not an independently trained chain-of-thought reasoning mechanism.

See [Part 3 — Serving & Reference](03_serving_and_reference.md).

---

## Makefile Shortcuts

The current Makefile provides commands for the complete training, evaluation, and serving workflow.

### Available Targets

| Command | Purpose |
| :--- | :--- |
| `make help` | Display available commands |
| `make setup` | Install training dependencies and download Qwen |
| `make download` | Download the training datasets |
| `make tokenizer` | Train the BPE tokenizer |
| `make tokenize` | Encode the corpus into binary shards |
| `make train` | Run base pre-training |
| `make judge` | Generate and merge the SFT datasets |
| `make sft` | Run supervised fine-tuning |
| `make judge-dpo` | Generate baseline preference pairs |
| `make dpo-v1` | Run baseline DPO |
| `make targeted-dpo` | Generate targeted preference pairs |
| `make dpo-v2` | Run targeted DPO |
| `make evaluate` | Evaluate the final checkpoint |
| `make benchmark` | Compare all four checkpoints |
| `make serve` | Start the local FastAPI server |
| `make test` | Run the automated unit tests |
| `make all` | Execute the complete training and evaluation pipeline |

### Complete Pipeline

```bash
make setup
make download
make tokenizer
make tokenize
make train
make judge
make sft
make judge-dpo
make dpo-v1
make targeted-dpo
make dpo-v2
make evaluate
make benchmark
make test
```

Alternatively:

```bash
make all
```

### Start the Application

```bash
make serve
```

Open:

```text
http://127.0.0.1:8000
```

The current Makefile uses the correct Qwen model, SFT configuration, and checkpoint paths.

GNU Make must be installed separately when it is not available on the system. Windows users can execute the equivalent Python commands directly.

> **Warning:** Running the complete training pipeline can overwrite the existing tokenizer, generated datasets, and checkpoint files. Back up the released artifacts before retraining.

---

## Direct Preference Optimization, In Detail

```mermaid
flowchart TD
    Q["Input: Story + Question"] --> M[SFT Model Policy]

    M --> C1[Candidate 1]
    M --> C2[Candidate 2]

    C1 & C2 --> J{Qwen 2.5 3B Judge}

    J -->|Preferred answer| W[Chosen]
    J -->|Less preferred answer| L[Rejected]

    W & L --> P["data/dpo/dpo_pairs.json"]

    P --> T[train_dpo.py: DPO loss vs. frozen reference policy]

    T --> V[dpo_model_33M_v1.pt]

    V -->|Targeted failure mining| P2[targeted_dpo_pairs.json]

    P2 --> T2[train_dpo.py: Lower learning rate and beta]
    V --> T2

    T2 --> V2[dpo_model_33M_v2.pt - Fire Max]
```

### Why DPO Instead of RLHF with PPO?

DPO reformulates preference alignment as a classification-style objective between a trainable policy and a frozen reference model.

It learns from chosen and rejected response pairs without requiring a separately trained reward model or on-policy PPO rollouts.

This makes the alignment pipeline simpler to implement on consumer hardware.

### DPO Objective

The implemented objective follows:

$$
\mathcal{L}_{DPO}
=
-\mathbb{E}
\left[
\log \sigma
\left(
\beta
\left[
\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}
-
\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}
\right]
\right)
\right]
$$

Where:

* $x$ is the story-question prompt.
* $y_w$ is the preferred response.
* $y_l$ is the rejected response.
* $\pi_\theta$ is the trainable policy.
* $\pi_{ref}$ is the frozen reference policy.
* $\beta$ controls the preference optimization objective.
* $\sigma$ is the sigmoid function.

The implementation computes response-level log probabilities by summing token log probabilities over the unmasked response tokens.

### Frozen Reference Policy

`train_dpo.py` loads the initialization checkpoint twice:

* Once as the trainable policy.
* Once as the frozen reference policy.

The frozen reference does not require gradients or optimizer states, but it still requires a second copy of the model weights in memory.

Chosen and rejected sequences are processed in separate forward passes.

### Why a Targeted v2 Dataset?

The second alignment stage focuses on:

* Chronological ordering
* Multi-item list extraction
* Story-grounded factual responses

The targeted dataset is generated using Qwen and the DPO v1 checkpoint.

The second DPO stage uses a lower learning rate and beta.

The recorded training-objective reduction does not establish reduced hallucination or improved overall factual correctness.

The comparative benchmark in Part 4 provides the corresponding task-level evaluation.

---

## Prompt Format

SFT and inference use special-token boundaries:

```text
<|story|> {story} <|question|> {question} <|answer|> {answer} <|eos|>
```

DPO preference pairs share the same story-question prefix with two candidate continuations:

```text
Prompt:    <|story|> {story} <|question|> {question} <|answer|>
Chosen:    {preferred answer} <|eos|>
Rejected:  {less preferred answer} <|eos|>
```

At inference, the prompt stops at `<|answer|>` before any optional answer-prefix priming.

Generation proceeds autoregressively until `<|eos|>` or the configured generation limit is reached.

Combined prompts exceeding the 512-token context window are left-truncated.

Long inputs may therefore lose part of their original content.

---

## Reproducibility Notes

The repository includes the trained checkpoints, tokenizer, training scripts, model configurations, evaluation dataset, and comparative benchmark results.

The original generated training datasets are excluded from Git and must be regenerated through the provided pipeline.

The current training pipeline supports procedural reproduction, but identical checkpoints and metrics are not guaranteed.

Sources of variation include:

* Stochastic synthetic data generation
* Unpinned dataset and dependency revisions
* NumPy-based token-window sampling
* Hardware and runtime differences
* Automatically generated preference labels
* Question-pair-level rather than story-level SFT validation splitting

The DPO trainer does not currently flush incomplete gradient-accumulation groups at the end of training. Extremely long response sequences also require additional truncation safeguards.

Exact training-corpus separation from the comparative evaluation dataset has not been independently verified.

The recorded training results should therefore be interpreted as the results of the original experimental run rather than guarantees for every reproduction.

For the published evaluation methodology and benchmark artifacts, see [Part 4 — Evaluation & Results](04_evaluation_and_results.md).

---

## License

MIT — see [`LICENSE`](../LICENSE).

Copyright (c) 2026 Yogesh Sikhwal.