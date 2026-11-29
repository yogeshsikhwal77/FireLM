# FireLM — End-to-End Language Model from Scratch

**Fire** is a decoder-only Transformer with approximately **30.6 million parameters**, trained from scratch and aligned for story-grounded question answering.

The project implements a complete local LLM training pipeline: byte-level BPE tokenization, base pre-training, synthetic instruction-data generation, supervised fine-tuning (SFT), and two stages of Direct Preference Optimization (DPO).

Qwen 2.5 (3B), running locally through Ollama, generates training examples and provides AI feedback without paid inference APIs or manual training-data labeling.

![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-BF16-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5-000000?style=flat-square&logo=ollama&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

**Live Demo:** [FireLM — Story Q&A](https://firelm.onrender.com/)

> **Goal:** Build and understand a small language model end to end, and explore whether local preference alignment can improve factual question answering on consumer hardware.

## Live Demo

Experience FireLM's story-grounded question answering through
the interactive web interface.

**[Launch FireLM](https://firelm.onrender.com/)**

![FireLM Live Demo](assets/firelm_web.png)

*Fire Max — a 30.6M-parameter language model trained from scratch
and aligned through SFT and targeted DPO, running on CPU.*

## Contents

- [Why This Project Matters](#why-this-project-matters)
- [Model](#model)
- [Architecture](#architecture)
- [The Pipeline](#the-pipeline)
- [A Recorded Training Run](#a-recorded-training-run)
- [Quick Start](#quick-start)
- [Project Layout](#project-layout)
- [Documentation](#documentation)
- [API](#api)
- [Known Gaps](#known-gaps)
- [Acknowledgments](#acknowledgments)
- [License](#license)

---

## Why This Project Matters

- **Training from scratch:** Implements tokenization, causal attention, Transformer blocks, and the training loop in PyTorch.
- **Local RLAIF-style alignment:** Qwen 2.5 generates synthetic question-answer pairs and evaluates preference candidates.
- **Targeted DPO:** Focuses on chronological ordering, factual grounding, and multi-item extraction. Held-out evaluation is needed to measure actual accuracy gains.
- **Consumer hardware:** The training pipeline is designed for a 6 GB VRAM budget.
- **CPU deployment:** The deployed FastAPI service does not require a GPU.

---

## Model

FireLM contains a single language model, **Fire**, trained through four successive stages of the same architecture.

| Stage | Checkpoint | Current serving status |
| :--- | :--- | :--- |
| Base pre-training | `base_model_33M.pt` | Not served |
| Medium — SFT | `sft_model_33M.pt` | Not served separately |
| High — DPO v1 | `dpo_model_33M_v1.pt` | Not served separately |
| **Max — Targeted DPO v2** | `dpo_model_33M_v2.pt` | **Deployed** |

The checkpoints are tracked via Git LFS.

The `33M` suffix is retained for compatibility, while the current Fire configuration contains **30,565,376 parameters**.

Only Fire Max, the final aligned checkpoint, is exposed through the production chat interface.

---

## Architecture

| Hyperparameter | Fire |
| :--- | :--- |
| Architecture | Decoder-only, pre-norm Transformer |
| Parameters (current configuration) | 30,565,376 |
| Layers | 8 |
| Attention heads | 8 |
| Hidden dimension | 512 |
| Head dimension | 64 |
| MLP intermediate dimension | 2,048 |
| Context window | 512 tokens |
| Vocabulary size | 10,000 |
| Positional embeddings | Learned absolute |
| Attention | Causal PyTorch SDPA |
| Training precision | bfloat16 autocast |
| Weight tying | Yes |

To calculate the parameter count from `configs/base.yaml`:

```bash
python -m nanogpt.model
```

Expected output:

```text
parameters: 30,565,376
```

The trained checkpoint's stored configuration should also be checked independently.

See [Architecture & Pipeline](docs/01_architecture_and_pipeline.md#architecture) for the parameter breakdown and decoder-block diagram.

---

## The Pipeline

```mermaid
flowchart TD
    A[TinyStories] --> B[Byte-level BPE tokenizer]
    B --> C[Base pre-training]
    S[TinyStories-Instruct] --> D[Synthetic Q&A via Qwen]
    C --> E[Supervised fine-tuning - Medium]
    D --> E
    E --> F[Qwen-graded preference pairs]
    F --> G[DPO v1 - High]
    G --> H[Targeted preference data]
    H --> I[DPO v2 - Max]
    G --> I
    I --> J[FastAPI and chat UI]
```

See [the full pipeline](docs/01_architecture_and_pipeline.md#the-rlaif-pipeline) for script names and outputs.

---

## A Recorded Training Run

| Stage | Recorded result |
| :--- | :--- |
| Tokenizer training | 10,000 vocabulary, ~276 MB raw text |
| Base pre-training | 7,424 steps; validation loss **1.4520**; 71.4 minutes |
| Synthetic SFT data | 1,000 single-question + 1,458 multi-question pairs |
| SFT (2 epochs) | Best validation loss **1.0540** |
| Baseline DPO data | 292 accepted pairs out of 500 attempts |
| DPO v1 | Training loss near ln(2) ≈ 0.693 |
| Targeted preference data | 198 contrastive pairs |
| DPO v2 | Training loss ~**0.667** |

These are recorded training metrics, not independently reproduced results or held-out factual accuracy scores.

See [the detailed training run](docs/01_architecture_and_pipeline.md#a-recorded-training-run) for the judge-bias caveat.

---

## Quick Start

### Installation

```bash
git lfs install
git clone https://github.com/yogeshsikhwal77/FireLM.git
cd FireLM
git lfs pull

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

For Windows PowerShell, activate the virtual environment using:

```powershell
.venv\Scripts\Activate.ps1
```

### Start the Server

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

Choose a preset story or enter your own story, then ask a question.

The chat interface uses **Fire Max** for inference.

For GPU training, use the CUDA setup and additional `datasets` and `ollama` dependencies described in the [Training Guide](docs/02_training_guide.md#setup).

---

## Project Layout

```text
FireLM/
├── app/              # FastAPI, inference, schemas and static chat UI
├── src/nanogpt/      # Tokenizer, Transformer, training and alignment
├── configs/          # Fire model and training configuration
├── scripts/          # Data download and overfit sanity check
├── checkpoints/     # Fire base, SFT and DPO checkpoints (Git LFS)
├── tests/           # Model unit tests
├── docs/            # Technical documentation
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── sample.py
├── test_cot.py
├── tokenizer.json
└── README.md
```

The `data/` directory is ignored by Git and must be regenerated locally using the [Training Guide](docs/02_training_guide.md).

---

## Documentation

| Document | Description |
| :--- | :--- |
| [Architecture & Pipeline](docs/01_architecture_and_pipeline.md) | Model design, parameter count, training results, RLAIF pipeline and repository structure |
| [Training Guide](docs/02_training_guide.md) | Installation, configurations and phase-by-phase training commands |
| [Serving & Reference](docs/03_serving_and_reference.md) | Deployment, API, memory budget, testing, troubleshooting and roadmap |

---

## API

### POST /chat

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "story": "Tim lost his red ball in the garden. He found it under the oak tree.",
    "question": "Where did Tim find his ball?",
    "model_name": "fire-max"
  }'
```

Example response:

```json
{
  "answer": "Under the oak tree.",
  "tokens_generated": 6,
  "inference_time_ms": 27.4
}
```

The response contains `answer`, `tokens_generated`, and `inference_time_ms`.

Production endpoints:

- **Chat API:** https://firelm.onrender.com/chat
- **Health Check:** https://firelm.onrender.com/health
- **Interactive Demo:** https://firelm.onrender.com/

See the [API Reference](docs/03_serving_and_reference.md#api-reference) for all fields, routes and error behavior.

---

## Known Gaps

- Only Fire Max is loaded for inference; earlier training checkpoints are not served separately.
- The current health endpoint can report readiness when the registry contains only unloaded aliases.
- The model is limited to short story Q&A.
- Held-out factual accuracy and preference win-rate evaluation remain future work.
- `train_base.py` always reads `configs/base.yaml`.
- The Makefile contains outdated setup and SFT defaults.

See [Limitations and Roadmap](docs/03_serving_and_reference.md#limitations) for more details.

---

## Acknowledgments

- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) for pre-training data.
- [TinyStories-Instruct](https://huggingface.co/datasets/roneneldan/TinyStories-Instruct) for synthetic data generation.
- [Qwen 2.5](https://huggingface.co/Qwen) and [Ollama](https://ollama.com) for local synthetic data generation and preference judging.

## License

MIT — see [LICENSE](LICENSE).

Copyright (c) 2026 Yogesh Sikhwal.