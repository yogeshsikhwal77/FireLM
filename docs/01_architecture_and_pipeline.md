# Part 1 — Architecture & Pipeline

_Part of the full documentation for [FireLM](https://github.com/yogeshsikhwal77/FireLM). See also: [Part 2 — Training Guide](02_training_guide.md) · [Part 3 — Serving & Reference](03_serving_and_reference.md)._

## Contents

* [Overview](#overview)
* [Why This Project Matters](#why-this-project-matters)
* [Architecture](#architecture)
  * [Parameter Count](#parameter-count)
  * [Decoder Block](#decoder-block)
* [A Recorded Training Run](#a-recorded-training-run)
* [The RLAIF Pipeline](#the-rlaif-pipeline)
* [Project Structure](#project-structure)

---

## Overview

| | |
| :--- | :--- |
| **Task** | Answer factual questions about short children's stories, with alignment aimed at reducing hallucination |
| **Data** | [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) for pre-training; [TinyStories-Instruct](https://huggingface.co/datasets/roneneldan/TinyStories-Instruct) as seed material for synthetic Q&A and preference pairs |
| **Model** | **Fire** (~30.6M parameters, 512-token context), a decoder-only Transformer |
| **Alignment stages** | Medium (SFT) → High (DPO v1) → Max (targeted DPO v2) |
| **Data generation & judging** | Local Qwen 2.5 (3B) via Ollama — writes SFT Q&A pairs and grades DPO preference pairs |
| **Serving** | FastAPI backend (`app/main.py`) + a static HTML/CSS/JS chat UI, deployed on Render using the native Python runtime |
| **Live deployment** | https://firelm.onrender.com/ |
| **Offline** | Training and data generation run locally after downloading the required datasets and models; no hosted inference APIs |

---

## Why This Project Matters

* **Automated synthetic dataset creation** — a local LLM (Qwen 2.5 3B via Ollama) both writes the SFT question/answer data and judges preference pairs, with zero paid API calls and zero human labeling.

* **Targeted preference optimization** — the ~30.6M-parameter Fire model undergoes a second DPO stage targeting factual grounding, chronology, and multi-item extraction. Comparative evaluation showed a small improvement in chronology Token F1 but no improvement in overall benchmark performance. See [Part 4 — Evaluation & Results](04_evaluation_and_results.md).

* **Runs on consumer hardware** — the training pipeline is tuned to fit inside 6 GB of VRAM.

* **Production inference doesn't need a GPU** — the deployed app's `requirements.txt` uses the CPU PyTorch wheel index. Serving runs on CPU.

---

## Architecture

Fire uses a pre-norm decoder block design (`src/nanogpt/model.py`):

| Hyperparameter | Fire | Notes |
| :--- | :---: | :--- |
| Layers | 8 | Pre-norm decoder blocks |
| Attention heads | 8 | Head dimension: 64 |
| Hidden size (`dim`) | 512 | Residual stream width |
| MLP intermediate | 2,048 | 4× expansion, GELU activation, no bias |
| Context window | 512 | Tokens per sequence |
| Vocabulary size | 10,000 | Byte-level BPE (`tokenizer.json`) |
| Position embedding | Learned, absolute | `nn.Embedding(context_len, dim)` added to token embeddings |
| Precision | bfloat16 autocast | On supported hardware |
| Attention kernel | SDPA | `F.scaled_dot_product_attention(..., is_causal=True)`; fused backend when supported |
| Weight tying | Yes | `lm_head.weight = tok_emb.weight` |

### Parameter Count

| Component | Parameters |
| :--- | ---: |
| Transformer blocks (8 layers) | 25,182,208 |
| Token embeddings (10,000 × 512) | 5,120,000 |
| Position embeddings (512 × 512) | 262,144 |
| Final LayerNorm | 1,024 |
| **Total** | **30,565,376 (~30.6M)** |

The output head shares the token embedding weights and adds no separate parameters.

The `33M` suffix in checkpoint and config filenames is retained for compatibility; it is a naming label, not the exact parameter count.

You can calculate the parameter count for the shipped configuration using:

```bash
python -m nanogpt.model
```

Expected output:

```text
parameters: 30,565,376
```

Check the configuration stored in the actual trained checkpoint separately before claiming its exact parameter count.

### Decoder Block

```mermaid
flowchart LR
    A[Input] --> B[LayerNorm] --> C[Causal self-attention, SDPA] --> D((+))
    A --> D
    D --> E[LayerNorm] --> F["MLP: dim -> 4x -> dim, GELU"] --> G((+))
    D --> G
    G --> H[Output]
```

---

## A Recorded Training Run

Numbers below are from an actual recorded run of the Fire pipeline, end to end:

| Stage | Result |
| :--- | :--- |
| Tokenizer training | 10,000-vocab BPE tokenizer trained on ~276 MB of raw text |
| Base pre-training | 7,424 steps, **val_loss 1.4520**, 71.4 minutes |
| SFT data generation | 1,000 single-question pairs (~9 min) + 1,458 multi-question pairs from 500 stories (~15 min) |
| SFT (2 epochs) | Epoch 1 val_loss 1.1364 → Epoch 2 val_loss **1.0540** (best), new checkpoint saved each time |
| DPO preference generation | 500 candidate pairs attempted → **292 graded pairs saved** (judge skipped/discarded the rest) |
| DPO v1 (baseline) | DPO loss stayed close to `ln(2) ≈ 0.693` throughout |
| Targeted failure mining | 198 chronology/list-extraction contrastive pairs mined from the v1 checkpoint |
| DPO v2 (targeted, gentler lr/beta) | DPO loss dropped to **~0.667** by the end of the pass — a learned preference signal; training loss alone does not establish factual accuracy |

One observation worth checking if you rerun this: in the DPO-preference-generation log, the judge's chosen answer ("Winner") was **`B` for the large majority of the run** shown.

That's consistent with either a genuine quality difference between candidate generation strategies, or a positional/order bias in the judge prompt (`judge_dpo.py`).

A manual spot-check of a sample of "B" wins is recommended before trusting the resulting preference data.

The figures above are recorded training results, not held-out factual accuracy benchmarks.

Targeted pairs use a Qwen-generated answer as chosen and a non-matching Fire v1 answer as rejected. A string mismatch alone does not establish factual error.

---

## The RLAIF Pipeline

```mermaid
flowchart TD
    A[Raw TinyStories text] --> B[Byte-level BPE tokenizer, 10k vocab]
    B --> C[Memory-mapped uint16 binary shards]
    C --> D["Base pre-training - train_base.py (configs/base.yaml)"]

    S[TinyStories-Instruct seed stories] --> E1["judge.py - single-question pairs"]
    S --> E2["judge1.py - multi-question pairs"]

    Q[Local Qwen 2.5 3B via Ollama] --> E1
    Q --> E2

    E1 --> M[merge_data.py]
    E2 --> M

    M --> F["SFT - train_sft.py (Medium tier)"]
    D --> F

    F --> G1["judge_dpo.py - candidate answers + Qwen grading"]
    Q --> G1

    G1 --> G2["train_dpo.py - DPO v1 (High tier)"]

    G2 --> G0["generate_targeted_dpo.py - adversarial edge cases from DPO v1"]
    Q --> G0

    G0 --> G3["train_dpo.py on targeted pairs - DPO v2 (Max tier)"]
    G2 --> G3

    G3 --> I[FastAPI backend: POST /chat, dynamic prefix priming]
    I --> J[Static chat UI / live demo]
```

| Stage | Script(s) | Typical output |
| :--- | :--- | :--- |
| 1. Tokenizer | `tokenizers.py` | `tokenizer.json` |
| 2. Base pre-training | `train_base.py` | `checkpoints/base_model_33M.pt` |
| 3. Hybrid SFT data gen | `judge.py`, `judge1.py`, `merge_data.py` | `data/sft/merged_pairs.json` |
| 4. SFT | `train_sft.py` | `checkpoints/sft_model_33M.pt` |
| 5. Baseline DPO data gen | `judge_dpo.py` | `data/dpo/dpo_pairs.json` |
| 6. DPO v1 (High) | `train_dpo.py` | `checkpoints/dpo_model_33M_v1.pt` |
| 7. Targeted failure mining | `generate_targeted_dpo.py` | `data/dpo/targeted_dpo_pairs.json` |
| 8. DPO v2 (Max) | `train_dpo.py` | `checkpoints/dpo_model_33M_v2.pt` |
| 9. Evaluation | `evaluate.py`, `evaluation/benchmark.py` | Validation loss, perplexity, comparative QA metrics and generation latency |
| 10. Serving | `app/main.py`, `app/inference.py` | `POST /chat` |

Commands for each stage are in [Part 2 — Training Guide](02_training_guide.md).

---

## Project Structure

```text
FireLM/
├── app/
│   ├── main.py                   # FastAPI routes, engine registry, dynamic-prefix decoding
│   ├── schemas.py                # ChatRequest / ChatResponse / HealthResponse
│   ├── inference.py              # Checkpoint loader + raw autoregressive generation
│   └── static/
│       └── index.html            # Chat UI
│
├── src/nanogpt/
│   ├── config.py                 # ModelConfig / TrainConfig / SFTConfig
│   ├── tokenizers.py             # BPE tokenizer training and encoding
│   ├── dataset.py                # Memmap pretrain dataset, SFT dataset
│   ├── model.py                  # GPT architecture, SDPA, weight tying
│   ├── train_base.py             # Base pre-training loop
│   ├── judge.py                  # Single-question SFT pairs
│   ├── judge1.py                 # Multi-question SFT pairs
│   ├── merge_data.py             # Merges synthetic datasets
│   ├── train_sft.py              # Answer-only masked-loss fine-tuning
│   ├── judge_dpo.py              # Candidate generation + Qwen grading
│   ├── train_dpo.py              # Custom DPO trainer
│   ├── generate_targeted_dpo.py  # Targeted preference data generation
│   └── evaluate.py               # Loss, perplexity, latency benchmarking
│
├── configs/
│   ├── base.yaml                 # Fire architecture + pre-training
│   └── sft_33M.yaml               # Fire SFT configuration
│
├── scripts/
│   ├── download_data.py          # TinyStories dataset download
│   └── overfit_test.py           # Small-batch overfit sanity check
│
├── checkpoints/
│   ├── base_model_33M.pt
│   ├── sft_model_33M.pt
│   ├── dpo_model_33M_v1.pt
│   └── dpo_model_33M_v2.pt
│
├── tests/
│   └── test_model.py
│
├── docs/
│   ├── 01_architecture_and_pipeline.md
│   ├── 02_training_guide.md
│   └── 03_serving_and_reference.md
│
├── sample.py
├── test_cot.py
├── tokenizer.json
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
└── README.md
```

The tree above focuses on the complete Fire training pipeline.

`data/` is git-ignored entirely; `checkpoints/` deliberately is **not** — the deployed application needs the real `.pt` files for inference, so they're committed via Git LFS.

All four checkpoints represent successive training stages of the same Fire architecture. The final Fire Max checkpoint is used for production inference.