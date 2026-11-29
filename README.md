# FireLM — End-to-End Language Model from Scratch

**FireLM** is an end-to-end language model project implementing the complete lifecycle of a small language model — from tokenizer training and pre-training to preference alignment and production deployment.

Its core model, **Fire**, is a decoder-only Transformer with approximately **30.6 million parameters**, trained from scratch using PyTorch and aligned for story-grounded question answering.

The entire training pipeline runs locally on consumer hardware, using Qwen 2.5 (3B) through Ollama for synthetic instruction-data generation and preference labeling, without paid inference APIs or manual training-data labeling.

![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
[![FireLM CI](https://github.com/yogeshsikhwal77/FireLM/actions/workflows/ci.yml/badge.svg)](https://github.com/yogeshsikhwal77/FireLM/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-BF16-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5-000000?style=flat-square&logo=ollama&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Render](https://img.shields.io/badge/Render-Deployed-46E3B7?style=flat-square&logo=render&logoColor=white)
![Parameters](https://img.shields.io/badge/Parameters-30.6M-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

**[Live Demo](https://firelm.onrender.com/)** ·
**[Technical Documentation](docs/FireLM_documentation.pdf)** ·
**[Architecture Walkthrough Source](model.html)** ·
**[API Documentation](https://firelm.onrender.com/docs)**

---

## Live Demo

Experience FireLM's story-grounded question answering through the interactive web interface.

**[Launch FireLM](https://firelm.onrender.com/)**

![FireLM Live Demo](assets/firelm-demo.png)

*Fire Max — a 30.6M-parameter language model trained from scratch and aligned through supervised fine-tuning and targeted DPO, running on CPU.*

### Features

- Story-grounded question answering.
- Built-in story presets and custom story input.
- Adjustable temperature and generation length.
- Inference latency and generated token statistics.
- Responsive chat interface.
- Light and dark themes.
- CPU-based production inference.

The deployed application uses Render's free instance, so the first request after inactivity may experience a cold-start delay.

---

## Project at a Glance

| Metric | Value |
| :--- | :--- |
| Model architecture | Decoder-only Transformer |
| Parameters | 30,565,376 (~30.6M) |
| Vocabulary size | 10,000 |
| Context window | 512 tokens |
| Raw training corpus | ~276 MB |
| Encoded corpus | 67,610,221 tokens |
| Base training steps | 7,424 |
| Base training duration | 71.4 minutes |
| Synthetic SFT dataset | 2,458 Q&A pairs |
| Baseline DPO dataset | 292 preference pairs |
| Targeted DPO dataset | 198 contrastive pairs |
| Training VRAM budget | 6 GB |
| Production inference | CPU |
| Deployment | Render |

---

## Contents

- [Why This Project Matters](#why-this-project-matters)
- [Model](#model)
- [Architecture](#architecture)
- [Interactive Architecture Walkthrough](#interactive-architecture-walkthrough)
- [Training Pipeline](#training-pipeline)
- [Dataset Statistics](#dataset-statistics)
- [Training Results](#training-results)
- [Training Visualizations](#training-visualizations)
- [Evaluation](#evaluation)
- [Quick Start](#quick-start)
- [Project Layout](#project-layout)
- [Documentation](#documentation)
- [API Reference](#api-reference)
- [Deployment](#deployment)
- [Testing](#testing)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Acknowledgments](#acknowledgments)
- [License](#license)

---

## Why This Project Matters

FireLM explores the complete lifecycle of a language model rather than relying on an existing pretrained model.

- **Training from scratch:** Implements byte-level BPE tokenization, causal self-attention, Transformer blocks and the training loop using PyTorch.

- **Local RLAIF-style alignment:** Uses Qwen 2.5 through Ollama to generate synthetic instruction data and evaluate preference candidates.

- **Supervised fine-tuning:** Adapts the base language model for story-grounded question answering using answer-only masked loss.

- **Targeted preference optimization:** A second DPO stage focuses on chronology, factual grounding and multi-item extraction.

- **Consumer hardware:** The training pipeline is designed around a 6 GB VRAM budget.

- **End-to-end engineering:** Includes model architecture, data processing, training, inference, API development and frontend deployment.

- **CPU deployment:** Serves the final trained model without requiring a production GPU.

---

## Model

FireLM contains a single language model, **Fire**, trained through four successive stages of the same architecture.

| Training stage | Checkpoint | Serving status |
| :--- | :--- | :--- |
| Base pre-training | `base_model_33M.pt` | Retained |
| Supervised fine-tuning | `sft_model_33M.pt` | Retained |
| Baseline DPO (v1) | `dpo_model_33M_v1.pt` | Retained |
| **Targeted DPO (v2) — Fire Max** | `dpo_model_33M_v2.pt` | **Deployed** |

These checkpoints represent successive training stages of the same model architecture, not four different models.

The checkpoints are tracked via Git LFS.

The `33M` filename suffix is retained for compatibility. The current Fire architecture contains **30,565,376 parameters**.

Only Fire Max, the final aligned checkpoint, is exposed through the production chat interface.

---

## Architecture

Fire uses a pre-norm decoder-only Transformer implemented in PyTorch.

| Hyperparameter | Fire |
| :--- | :--- |
| Architecture | Decoder-only Transformer |
| Parameters | 30,565,376 |
| Transformer layers | 8 |
| Attention heads | 8 |
| Hidden dimension | 512 |
| Head dimension | 64 |
| MLP intermediate dimension | 2,048 |
| Activation function | GELU |
| Context window | 512 |
| Vocabulary size | 10,000 |
| Positional embeddings | Learned absolute |
| Attention | Causal PyTorch SDPA |
| Normalization | Pre-norm LayerNorm |
| Training precision | bfloat16 autocast |
| Weight tying | Yes |

### Parameter Breakdown

| Component | Parameters |
| :--- | ---: |
| Transformer blocks | 25,182,208 |
| Token embeddings | 5,120,000 |
| Position embeddings | 262,144 |
| Final LayerNorm | 1,024 |
| **Total** | **30,565,376** |

The output projection shares weights with the token embeddings, avoiding a separate output embedding matrix.

### Decoder Block

```mermaid
flowchart LR
    A[Input] --> B[LayerNorm]
    B --> C[Causal Self-Attention]
    C --> D((+))
    A --> D
    D --> E[LayerNorm]
    E --> F[MLP: 512 → 2048 → 512]
    F --> G((+))
    D --> G
    G --> H[Output]
```

PyTorch Scaled Dot-Product Attention (SDPA) uses optimized attention kernels, including FlashAttention when supported by the hardware and runtime configuration.

To calculate the parameter count for the shipped configuration:

```bash
python -m nanogpt.model
```

Expected output:

```text
parameters: 30,565,376
```

The trained checkpoint's stored configuration should also be checked independently.

See [Architecture & Pipeline](docs/01_architecture_and_pipeline.md) for the complete architecture explanation.

---

## Interactive Architecture Walkthrough

The repository includes an interactive HTML visualization of the Transformer architecture.

**[View Architecture Walkthrough Source](model.html)**

The walkthrough illustrates:

- Tokenization.
- Token and positional embeddings.
- Multi-head self-attention.
- Causal attention masking.
- Transformer decoder blocks.
- Feed-forward networks.
- Output projection.
- Parameter calculation.
- Autoregressive token generation.

To open it locally on Windows:

```powershell
start model.html
```

The simplified numerical examples are educational illustrations rather than activations extracted from the trained Fire checkpoint.

---

## Training Pipeline

FireLM implements the complete training and alignment pipeline locally.

```mermaid
flowchart TD
    A[Raw TinyStories Corpus] --> B[Byte-level BPE Tokenizer]
    B --> C[Tokenized Binary Shards]
    C --> D[Base Pre-training]

    S[TinyStories-Instruct] --> E1[Single-question Generation]
    S --> E2[Multi-question Generation]

    Q[Qwen 2.5 3B via Ollama] --> E1
    Q --> E2

    E1 --> F[Merge and Shuffle]
    E2 --> F

    F --> G[Supervised Fine-tuning]
    D --> G

    G --> H[Preference Candidate Generation]
    Q --> H

    H --> I[Baseline DPO v1]

    I --> J[Targeted Failure Mining]
    Q --> J

    J --> K[Targeted DPO v2]
    I --> K

    K --> L[Fire Max]
    L --> M[FastAPI Backend]
    M --> N[Interactive Web Interface]
```

### Pipeline Stages

| Stage | Implementation | Output |
| :--- | :--- | :--- |
| 1. Tokenizer training | `tokenizers.py` | `tokenizer.json` |
| 2. Corpus encoding | `tokenizers.py` | Binary token shards |
| 3. Base pre-training | `train_base.py` | Base checkpoint |
| 4. Single-question generation | `judge.py` | 1,000 Q&A pairs |
| 5. Multi-question generation | `judge1.py` | 1,458 Q&A pairs |
| 6. Dataset merging | `merge_data.py` | 2,458 merged pairs |
| 7. Supervised fine-tuning | `train_sft.py` | SFT checkpoint |
| 8. Preference labeling | `judge_dpo.py` | 292 preference pairs |
| 9. Baseline alignment | `train_dpo.py` | DPO v1 checkpoint |
| 10. Targeted failure mining | `generate_targeted_dpo.py` | 198 targeted pairs |
| 11. Targeted alignment | `train_dpo.py` | Fire Max checkpoint |
| 12. Production serving | `app/main.py` | REST API and chat interface |

For complete reproduction commands, see the [Training Guide](docs/02_training_guide.md).

---

## Dataset Statistics

### Base Pre-training Dataset

The base language model is pretrained using the TinyStories corpus.

| Metric | Recorded value |
| :--- | ---: |
| Raw corpus size | ~276 MB |
| Tokenizer vocabulary | 10,000 |
| Encoded tokens | 67,610,221 |
| Binary shards | 1 |
| Tokenized format | Memory-mapped uint16 |

The encoded dataset is stored as:

```text
data/tokenized/shard_0000.bin
```

Memory mapping avoids loading the entire tokenized corpus into system RAM at once.

### Synthetic Instruction Dataset

Qwen 2.5 (3B), running locally through Ollama, generates question-answer pairs from seed stories.

| Dataset | Generated pairs | Approximate time |
| :--- | ---: | ---: |
| Single-question dataset | 1,000 | 9 minutes |
| Multi-question dataset | 1,458 | 15 minutes |
| **Merged SFT dataset** | **2,458** | **24 minutes** |

The multi-question generation stage processed 500 stories.

The datasets are merged and shuffled before supervised fine-tuning.

### Preference Datasets

| Dataset | Recorded pairs |
| :--- | ---: |
| Baseline DPO | 292 |
| Targeted DPO | 198 |

The baseline preference-generation stage attempted up to 500 items.

The targeted preference-generation stage focuses on errors involving chronological ordering, list extraction and story-grounded answers.

Automatically generated preference labels are not guaranteed factual ground truth.

---

## Training Results

The following measurements are taken from a recorded end-to-end training run.

### Base Pre-training

| Metric | Result |
| :--- | ---: |
| Training steps | 7,424 |
| Training duration | 71.4 minutes |
| Final logged training loss | 1.3449 |
| Best validation loss | **1.4520** |
| Batch size | 16 |
| Gradient accumulation | 4 |
| Effective batch size | 64 |
| Initial learning rate | 8e-4 |
| Epochs | 4 |

### Supervised Fine-tuning

| Metric | Result |
| :--- | ---: |
| Synthetic training dataset before validation split | 2,458 pairs |
| Epochs | 2 |
| Batch size | 8 |
| Gradient accumulation | 2 |
| Effective batch size | 16 |
| Learning rate | 1.5e-4 |

| Epoch | Recorded validation loss |
| :--- | ---: |
| Epoch 1 | 1.1364 |
| Epoch 2 | **1.0540** |

SFT uses answer-only loss masking, so the story and question tokens do not contribute directly to the supervised loss.

### Direct Preference Optimization

FireLM uses two successive rounds of DPO.

| Hyperparameter | Baseline DPO v1 | Targeted DPO v2 |
| :--- | ---: | ---: |
| Preference pairs | 292 | 198 |
| Epochs | 1 | 1 |
| Batch size | 2 | 2 |
| Gradient accumulation | 4 | 4 |
| Effective batch size | 8 | 8 |
| Learning rate | 2e-6 | 1e-6 |
| Beta | 0.1 | 0.08 |
| Initial logged loss | 0.6931 | 0.6931 |
| Final logged loss | 0.6926 | **0.6668** |

The targeted DPO stage recorded a larger reduction in its training objective than the baseline DPO stage.

However, these stages use different preference datasets, reference checkpoints and hyperparameters. Their losses should not be interpreted as directly comparable factual-accuracy measurements.

---

## Training Visualizations

The following charts are generated from the available recorded training logs.

### Base Pre-training Loss

![Base Pre-training Loss](assets/base-training-loss.png)

*Available training-loss measurements from steps 7,050 to 7,423. This chart represents the final portion of the recorded base training run, not the entire training history.*

### SFT Validation Loss

![SFT Validation Loss](assets/sft-validation-loss.png)

*Validation loss recorded at the end of each SFT epoch.*

### Baseline DPO Loss

![Baseline DPO Loss](assets/dpo-v1-loss.png)

*Available logged measurements from the first preference-alignment stage.*

### Targeted DPO Loss

![Targeted DPO Loss](assets/dpo-v2-loss.png)

*Available logged measurements from the targeted preference-alignment stage.*

The charts show only recorded data points. Missing intermediate training measurements have not been fabricated.

---

## Evaluation

FireLM includes an evaluation script for measuring validation loss, perplexity and generation latency.

```bash
python -m nanogpt.evaluate \
  --checkpoint checkpoints/dpo_model_33M_v2.pt \
  --data-dir data/tokenized \
  --tokenizer-path tokenizer.json \
  --batch-size 16 \
  --iters 50
```

### Planned Held-out Evaluation

A dedicated held-out evaluation dataset will be used to compare the four successive training checkpoints.

| Checkpoint | Factual accuracy | Chronology | List extraction |
| :--- | :---: | :---: | :---: |
| Base | Pending | Pending | Pending |
| SFT | Pending | Pending | Pending |
| DPO v1 | Pending | Pending | Pending |
| DPO v2 | Pending | Pending | Pending |

The planned evaluation will investigate:

- Exact-match answer accuracy.
- Token-level F1 score.
- Chronological ordering accuracy.
- Multi-item extraction accuracy.
- Preference win rate.
- Inference latency.

Recorded training losses do not independently establish factual accuracy or hallucination reduction.

No unsupported accuracy benchmarks are claimed.

---

## Quick Start

### Prerequisites

- Python 3.10+
- Git LFS
- PyTorch
- NVIDIA GPU for CUDA training
- Ollama for local synthetic data generation

A GPU is not required for serving the final checkpoint.

### Installation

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

Install serving dependencies:

```bash
pip install -r requirements.txt
```

### Start the Application

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

Choose a preset story or enter your own story and ask a question.

The chat interface uses the final Fire Max checkpoint.

### Training Setup

For CUDA training and data generation, follow the complete instructions in the [Training Guide](docs/02_training_guide.md).

---

## Project Layout

```text
FireLM/
├── app/
│   ├── main.py
│   ├── inference.py
│   ├── schemas.py
│   └── static/
│       └── index.html
│
├── assets/
│   ├── firelm-demo.png
│   ├── base-training-loss.png
│   ├── sft-validation-loss.png
│   ├── dpo-v1-loss.png
│   └── dpo-v2-loss.png
│
├── src/nanogpt/
│   ├── config.py
│   ├── tokenizers.py
│   ├── dataset.py
│   ├── model.py
│   ├── train_base.py
│   ├── judge.py
│   ├── judge1.py
│   ├── merge_data.py
│   ├── train_sft.py
│   ├── judge_dpo.py
│   ├── train_dpo.py
│   ├── generate_targeted_dpo.py
│   └── evaluate.py
│
├── configs/
│   ├── base.yaml
│   └── sft_33M.yaml
│
├── checkpoints/
│   ├── base_model_33M.pt
│   ├── sft_model_33M.pt
│   ├── dpo_model_33M_v1.pt
│   └── dpo_model_33M_v2.pt
│
├── docs/
│   ├── 01_architecture_and_pipeline.md
│   ├── 02_training_guide.md
│   ├── 03_serving_and_reference.md
│   └── FireLM_documentation.pdf
│
├── scripts/
│   ├── download_data.py
│   └── overfit_test.py
│
├── tests/
│   └── test_model.py
│
├── Dockerfile
├── Makefile
├── model.html
├── pyproject.toml
├── requirements.txt
├── sample.py
├── test_cot.py
├── tokenizer.json
├── LICENSE
└── README.md
```

The `data/` directory is excluded from Git and can be regenerated using the training pipeline.

Model checkpoints are tracked via Git LFS.

---

## Documentation

### Complete Technical Documentation

**[Read the FireLM Technical Documentation (PDF)](docs/FireLM_documentation.pdf)**

The complete 23-page technical reference covers the architecture, training pipeline, implementation, deployment and known limitations.

### Detailed Markdown Documentation

| Document | Description |
| :--- | :--- |
| [Architecture & Pipeline](docs/01_architecture_and_pipeline.md) | Architecture, parameter breakdown, training results and project structure |
| [Training Guide](docs/02_training_guide.md) | Installation, configuration and complete training commands |
| [Serving & Reference](docs/03_serving_and_reference.md) | Deployment, API, hardware, testing and troubleshooting |
| [Architecture Walkthrough](model.html) | Interactive Transformer visualization source |

---

## API Reference

The production API is available at:

```text
https://firelm.onrender.com
```

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | GET | Interactive chat interface |
| `/chat` | POST | Story-grounded question answering |
| `/health` | GET | Service health information |
| `/docs` | GET | Interactive FastAPI documentation |

### Example Request

```bash
curl -X POST https://firelm.onrender.com/chat \
  -H "Content-Type: application/json" \
  -d '{
    "story": "Tim lost his red ball in the garden. He found it under the oak tree.",
    "question": "Where did Tim find his ball?",
    "temperature": 0.2,
    "max_tokens": 50,
    "model_name": "fire-max"
  }'
```

### Example Response

```json
{
  "answer": "Under the oak tree.",
  "tokens_generated": 6,
  "inference_time_ms": 27.4
}
```

The response is illustrative. Actual generated answers, token counts and latency may vary.

For complete API request fields and error behavior, see the [API Reference](docs/03_serving_and_reference.md#api-reference).

---

## Deployment

FireLM is deployed on Render using its native Python runtime.

| Setting | Value |
| :--- | :--- |
| Hosting | Render |
| Runtime | Python 3 |
| Branch | main |
| Region | Oregon (US West) |
| Instance | Free |
| Inference | CPU |
| Auto-deploy | On Commit |
| Checkpoint | `dpo_model_33M_v2.pt` |

### Build Command

```bash
pip install --no-cache-dir -r requirements.txt
```

### Start Command

```bash
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

The repository also contains a Dockerfile for alternative container-based deployment.

---

## Testing

Run the model unit tests:

```bash
pytest -q
```

| Test | Purpose |
| :--- | :--- |
| `test_shapes` | Forward-pass tensor shape validation |
| `test_weight_tying` | Shared embedding and output projection verification |
| `test_causality` | Causal attention verification |
| `test_ignore_index` | Masked target loss verification |

Tests are located in:

```text
tests/test_model.py
```

---

## Limitations

- Fire is a small, domain-specific language model rather than a general-purpose assistant.
- The model is primarily trained for simple story-grounded question answering.
- The 512-token context window limits long inputs.
- The model may hallucinate details, make ordering errors or produce incomplete answers.
- Automatically generated training labels may contain inaccuracies or positional bias.
- Held-out factual-accuracy evaluation is not yet available.
- DPO training loss does not directly measure factual correctness.
- Earlier checkpoints are retained for experimentation but are not served separately in production.
- Render's free instance may introduce cold-start delays.
- Backend readiness and model-registry behavior require continued testing.

FireLM is intended for education, research and experimentation, not production-critical decision-making.

---

## Roadmap

- [x] Implement byte-level BPE tokenizer.
- [x] Implement decoder-only Transformer.
- [x] Complete base pre-training.
- [x] Generate synthetic instruction data locally.
- [x] Complete supervised fine-tuning.
- [x] Complete baseline DPO.
- [x] Complete targeted DPO.
- [x] Build FastAPI inference service.
- [x] Build interactive chat interface.
- [x] Deploy Fire Max on Render.
- [x] Publish technical documentation.
- [x] Visualize recorded training metrics.
- [ ] Publish held-out evaluation results.
- [ ] Compare all four training checkpoints.
- [ ] Add automated GitHub Actions testing.
- [ ] Improve tokenizer and masking test coverage.
- [ ] Implement KV-cache.
- [ ] Implement streaming responses.
- [ ] Improve backend readiness validation.
- [ ] Investigate candidate-ordering bias.
- [ ] Evaluate a larger local judge.
- [ ] Publish version 1.0.0.

---

## Acknowledgments

- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) — Base pre-training corpus.
- [TinyStories-Instruct](https://huggingface.co/datasets/roneneldan/TinyStories-Instruct) — Seed instruction data.
- [Qwen](https://huggingface.co/Qwen) — Local synthetic data generation and preference judging.
- [Ollama](https://ollama.com/) — Local language model inference.
- [PyTorch](https://pytorch.org/) — Deep learning framework.
- [FastAPI](https://fastapi.tiangolo.com/) — Inference API.
- [Render](https://render.com/) — Production hosting.

---

## License

MIT — see [LICENSE](LICENSE).

Copyright (c) 2026 Yogesh Sikhwal.