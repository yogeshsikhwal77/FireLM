# Part 2 — Training Guide

_Part of the full documentation for [nanoGPT](https://github.com/yogeshsikhwal77/nanoGPT). See also: [Part 1 — Architecture & Pipeline](01_architecture_and_pipeline.md) · [Part 3 — Serving & Reference](03_serving_and_reference.md)._

This guide documents the complete training pipeline for Fire (~30.6M parameters), from tokenizer training to targeted preference alignment.

The `33M` suffix in checkpoint and configuration filenames is retained for compatibility.

## Contents

* [Setup](#setup)
* [Configuration Reference](#configuration-reference)
* [Phase 1: Download Data](#phase-1-download-data)
* [Phase 2: Tokenizer](#phase-2-tokenizer)
* [Phase 3: Base Pre-training](#phase-3-base-pre-training)
* [Phase 4: Hybrid SFT Data Generation](#phase-4-hybrid-sft-data-generation)
* [Phase 5: Supervised Fine-Tuning (Medium tier)](#phase-5-supervised-fine-tuning-medium-tier)
* [Phase 6: DPO Data Generation](#phase-6-dpo-data-generation)
* [Phase 7: DPO Alignment (High & Max tiers)](#phase-7-dpo-alignment-high--max-tiers)
* [Phase 8: Evaluation](#phase-8-evaluation)
* [Phase 9: Ad-hoc Generation Scripts](#phase-9-ad-hoc-generation-scripts)
* [Makefile Shortcuts](#makefile-shortcuts)
* [Direct Preference Optimization, In Detail](#direct-preference-optimization-in-detail)
* [Prompt Format](#prompt-format)

---

## Setup

### Prerequisites

* Python 3.10+
* **Git LFS** — the `checkpoints/*.pt` files are LFS objects; without it you'll only get small pointer files.
* An NVIDIA GPU with bfloat16 support (e.g. RTX 3050+, RTX 4050+) for training.
* [Ollama](https://ollama.com) installed and on your system path for the data-generation phases.

Serving runs on CPU.

### Install

```bash
git lfs install
git clone https://github.com/yogeshsikhwal77/nanoGPT.git
cd nanoGPT

python -m venv .venv
source .venv/bin/activate
```

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the CUDA build of PyTorch for training:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install -e .

pip install datasets ollama

ollama pull qwen2.5:3b
```

Verify GPU visibility:

```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('BF16 Supported:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

> **Note:** `pyproject.toml` declares `torch`, `tokenizers`, `pyyaml`, `fastapi`, `uvicorn`, and `tqdm` as dependencies. The root `requirements.txt` is intended for CPU deployment. Verify that installing these requirements has not replaced your CUDA-enabled PyTorch installation.

Neither dependency file declares `datasets` or `ollama`, although they are required by the data-generation scripts. Install them manually as shown above.

---

## Configuration Reference

### `configs/base.yaml`

Read unconditionally by `train_base.py`.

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
16 × 4 = 64
```

**Important:** `train_base.py` calls `load_base_config("configs/base.yaml")` with a hardcoded path.

It does not accept a functional `--config` flag. The Makefile's `train` target passes one, but the script ignores it.

To change the model architecture or training hyperparameters, edit `configs/base.yaml` directly.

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
8 × 2 = 16
```

### DPO Parameters

`train_dpo.py` takes its hyperparameters as CLI flags:

* `--epochs`
* `--batch-size`
* `--grad-accum`
* `--lr`
* `--beta`

There is no `dpo.yaml` in this repository.

See [Phase 7](#phase-7-dpo-alignment-high--max-tiers) for the recorded training configuration.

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

Requires the `datasets` package.

---

## Phase 2: Tokenizer

```bash
# Train the 10k-vocab byte-level BPE tokenizer
python -m nanogpt.tokenizers train --vocab-size 10000 --data-path data/raw

# Encode raw text into memory-mapped uint16 shards
python -m nanogpt.tokenizers encode --input-dir data/raw/ --output-dir data/tokenized/
```

Produces:

```text
tokenizer.json
data/tokenized/shard_0000.bin
```

---

## Phase 3: Base Pre-training

```bash
# Fire — configs/base.yaml as shipped
python -m nanogpt.train_base
```

Trains with a cosine learning-rate schedule, checkpoints only on a new best validation loss, and prints elapsed time every 50 steps.

Output:

```text
checkpoints/base_model_33M.pt
```

Recorded training results:

| Metric | Value |
| :--- | :--- |
| Training steps | 7,424 |
| Validation loss | 1.4520 |
| Training time | 71.4 minutes |

---

## Phase 4: Hybrid SFT Data Generation

### Single-question pairs

```bash
python -m nanogpt.judge \
  --instruct-data data/raw/TinyStories-Instruct.json \
  --output data/sft/aligned_pairs.json \
  --max-samples 500
```

### Multi-question pairs

```bash
python -m nanogpt.judge1 \
  --instruct-data data/raw/TinyStories-Instruct.json \
  --output data/sft/aligned_pairs_1000.json \
  --max-samples 500
```

**Important:** Always override the output path for `judge1.py`. Its default output is the same as `judge.py`, which would overwrite the single-question dataset.

### Merge datasets

```bash
python -m nanogpt.merge_data
```

The merge script takes no CLI arguments and reads:

```text
data/sft/aligned_pairs.json
data/sft/aligned_pairs_1000.json
```

Output:

```text
data/sft/merged_pairs.json
```

`judge.py` and `judge1.py` also accept `--model-path` and `--candidates`, but these flags are ignored by the current implementation.

If running against a different revision, confirm the sample-limit flag with:

```bash
python -m nanogpt.judge --help
python -m nanogpt.judge1 --help
```

---

## Phase 5: Supervised Fine-Tuning (Medium tier)

```bash
python -m nanogpt.train_sft --config configs/sft_33M.yaml
```

Optional flags:

* `--val-fraction` — default `0.05`
* `--eval-every` — default `100` optimizer steps

Loss is computed on answer tokens, with the story/question span masked using `-100`.

Output:

```text
checkpoints/sft_model_33M.pt
```

Recorded validation loss:

| Epoch | Validation loss |
| :--- | :--- |
| 1 | 1.1364 |
| 2 | **1.0540** |

---

## Phase 6: DPO Data Generation

Generate candidate answers from the SFT checkpoint and have Qwen grade chosen/rejected responses:

```bash
python -m nanogpt.judge_dpo \
  --sft-checkpoint checkpoints/sft_model_33M.pt \
  --seed-data data/sft/aligned_pairs.json \
  --output data/dpo/dpo_pairs.json \
  --max-pairs 500
```

Output:

```text
data/dpo/dpo_pairs.json
```

Recorded run:

* Candidate pairs attempted: 500
* Graded preference pairs saved: 292

This dataset is used for baseline DPO (v1).

The targeted dataset for DPO v2 is generated after the v1 checkpoint exists.

---

## Phase 7: DPO Alignment (High & Max tiers)

### Step 1 — Baseline DPO (High tier)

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

### Step 2 — Targeted Failure Mining

Mine chronology and multi-item extraction failures from the DPO v1 checkpoint:

```bash
python -m nanogpt.generate_targeted_dpo \
  --model-path checkpoints/dpo_model_33M_v1.pt \
  --seed-data data/sft/aligned_pairs.json \
  --output data/dpo/targeted_dpo_pairs.json \
  --max-stories 100
```

**Important:** Override `--model-path`. Its default is `checkpoints/dpo_model_33M.pt`, which is not produced by this pipeline.

The recorded run generated 198 targeted contrastive pairs.

### Step 3 — Targeted DPO (Max tier)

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

### DPO Configuration Comparison

| Hyperparameter | DPO v1 (High) | DPO v2 (Max) |
| :--- | :---: | :---: |
| Epochs | 1 | 1 |
| Batch size | 2 | 2 |
| Gradient accumulation | 4 | 4 |
| Effective batch size | 8 | 8 |
| Learning rate | 2e-6 | 1e-6 |
| Beta | 0.1 | 0.08 |
| Recorded preference pairs | 292 | 198 |

The final Fire Max checkpoint is:

```text
checkpoints/dpo_model_33M_v2.pt
```

This is the checkpoint intended for deployment.

---

## Phase 8: Evaluation

```bash
python -m nanogpt.evaluate \
  --checkpoint checkpoints/dpo_model_33M_v2.pt \
  --data-dir data/tokenized \
  --tokenizer-path tokenizer.json \
  --batch-size 16 \
  --iters 50
```

Reports:

* Validation loss
* Perplexity
* Generation latency

These metrics do not independently establish improvements in factual question-answering accuracy.

A dedicated held-out evaluation set is required to measure factual grounding, chronology, and multi-item extraction accuracy across the training stages.

---

## Phase 9: Ad-hoc Generation Scripts

Two standalone scripts exist for quick manual checks:

```bash
python sample.py
python test_cot.py
```

* `sample.py` — unconditional generation from `checkpoints/base_model_33M.pt`.
* `test_cot.py` — Answer-Prefix-Priming demonstration using a hardcoded story.

**Heads up:** `test_cot.py` hardcodes `checkpoints/dpo_model_33M.pt`, which this pipeline never produces.

Update its checkpoint path to:

```text
checkpoints/dpo_model_33M_v2.pt
```

Alternatively, copy the desired checkpoint to the expected filename.

The Answer-Prefix-Priming idea has also been generalized into the live server through `app/main.py`'s `get_dynamic_prefix()`.

See [Part 3 — Serving & Reference](03_serving_and_reference.md).

---

## Makefile Shortcuts

```bash
make setup
make tokenize
make train
make judge
make sft
make serve
make test
```

### Known Makefile Issues

* `make setup` pulls `llama3.2:1b`, but the judge scripts use `qwen2.5:3b`.
* `make train` passes a `--config` flag that `train_base.py` ignores.
* `make judge` contains legacy arguments that are ignored by the current implementation.
* `make sft` points at `configs/sft.yaml`, which does not exist.
* There are no Makefile targets for the DPO phases.

Pull the correct judge model manually:

```bash
ollama pull qwen2.5:3b
```

Run SFT directly:

```bash
python -m nanogpt.train_sft --config configs/sft_33M.yaml
```

Use the explicit Python commands documented above for DPO training.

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

    T --> V[dpo_model_33M_v1.pt - High tier]

    V -->|Targeted failure mining| P2[targeted_dpo_pairs.json]

    P2 --> T2[train_dpo.py, lower lr/beta]
    V --> T2

    T2 --> V2[dpo_model_33M_v2.pt - Max tier]
```

### Why DPO instead of RLHF with PPO?

DPO reformulates preference alignment as a classification-style objective between a trainable policy and a frozen reference model, using chosen/rejected answer pairs.

It does not require a separately trained reward model or on-policy PPO rollouts.

This makes the alignment pipeline simpler to implement on consumer hardware.

`train_dpo.py` loads the same checkpoint twice:

* Once as the trainable policy.
* Once as the frozen reference (`requires_grad=False`).

The frozen reference does not require gradients or optimizer states. However, it still requires a second full copy of the model weights in memory.

Chosen and rejected sequences are processed in separate forward passes.

### Why a Targeted v2 Dataset?

After the first DPO pass, targeted data generation focuses on:

* Chronological ordering.
* Multi-item list extraction.
* Story-grounded factual answers.

`generate_targeted_dpo.py` uses the v1 checkpoint to identify candidate failures and construct a harder preference dataset.

A Qwen-generated answer is used as chosen and a non-matching Fire answer as rejected. A mismatch is not necessarily proof that the Fire answer is factually wrong.

The second DPO pass uses a lower learning rate and beta.

The recorded reduction in DPO training loss indicates a learned preference signal, but held-out evaluation is needed to quantify actual factual accuracy improvements.

---

## Prompt Format

SFT and inference use special-token boundaries:

```text
<|story|> {story} <|question|> {question} <|answer|> {answer} <|eos|>
```

DPO preference pairs share the same story/question prefix with two candidate continuations:

```text
Prompt:    <|story|> {story} <|question|> {question} <|answer|>
Chosen:    {preferred answer} <|eos|>
Rejected:  {less preferred answer} <|eos|>
```

At inference, the prompt stops at `<|answer|>` before any optional answer-prefix priming.

Generation proceeds autoregressively until `<|eos|>` or `max_tokens` is reached.

The combined prompt is left-truncated when it exceeds the 512-token context window. Very long inputs may therefore lose part of their original content.