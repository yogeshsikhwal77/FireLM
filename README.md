# FireLM — End-to-End Language Model from Scratch

**FireLM** is an end-to-end language model project implementing the complete lifecycle of a small language model — from tokenizer training and pre-training to supervised fine-tuning, preference alignment, comparative evaluation and deployment.

Its core model, **Fire**, is a decoder-only Transformer with approximately **30.6 million parameters**, trained from scratch using PyTorch and aligned for story-grounded question answering.

The training pipeline runs locally on consumer hardware, using Qwen 2.5 (3B) through Ollama for synthetic instruction-data generation and preference labeling, without paid inference APIs.

![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-BF16-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5-000000?style=flat-square&logo=ollama&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Render](https://img.shields.io/badge/Render-Deployed-46E3B7?style=flat-square&logo=render&logoColor=white)
![Parameters](https://img.shields.io/badge/Parameters-30.6M-orange?style=flat-square)
[![FireLM CI](https://github.com/yogeshsikhwal77/FireLM/actions/workflows/ci.yml/badge.svg)](https://github.com/yogeshsikhwal77/FireLM/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v1.0.0-blue?style=flat-square)](https://github.com/yogeshsikhwal77/FireLM/releases/tag/v1.0.0)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

**[Live Demo](https://firelm.onrender.com/)** ·
**[Technical Documentation](docs/FireLM_documentation.pdf)** ·
**[Interactive Architecture Walkthrough](https://yogeshsikhwal77.github.io/FireLM/model.html)** ·
**[API Documentation](https://firelm.onrender.com/docs)** ·
**[Evaluation Report](docs/04_evaluation_and_results.md)** ·
**[Benchmark Results](evaluation/results.json)**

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
- CPU-based inference.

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
| Evaluation dataset | 100 questions |
| Checkpoints evaluated | 4 |
| Total benchmark predictions | 400 |
| Fire Max Exact Match | 22.00% |
| Fire Max Token F1 | 38.08% |
| Fire Max mean CUDA generation latency | 14.90 ms |
| Training VRAM budget | 6 GB |
| Deployed inference | CPU |
| Deployment | Render |
| Continuous integration | GitHub Actions |
| Release | v1.0.0 |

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
- [Testing and Continuous Integration](#testing-and-continuous-integration)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Acknowledgments](#acknowledgments)
- [License](#license)

---

## Why This Project Matters

FireLM explores the complete lifecycle of a language model rather than building an application around an existing pretrained model.

- **Training from scratch:** Implements a decoder-only Transformer, causal self-attention, feed-forward networks and training loops using PyTorch, with randomly initialized model weights.

- **Custom-trained tokenizer:** Trains a 10,000-vocabulary byte-level BPE tokenizer using the Hugging Face `tokenizers` library.

- **Local RLAIF-style alignment:** Uses Qwen 2.5 through Ollama to generate synthetic instruction data and evaluate preference candidates.

- **Supervised fine-tuning:** Adapts the base language model for story-grounded question answering using answer-only masked loss.

- **Targeted preference optimization:** A second DPO stage focuses on chronology, factual grounding and multi-item extraction.

- **Consumer hardware:** The training pipeline is designed around a 6 GB VRAM budget.

- **End-to-end engineering:** Includes model architecture, data processing, training, inference, API development, frontend deployment and automated testing.

- **Comparative evaluation:** Evaluates all four training checkpoints on the same custom 100-question benchmark.

- **Transparent experimental results:** Reports both successful improvements and limitations of preference alignment, rather than relying exclusively on training-loss reductions.

- **CPU deployment:** Serves the final trained checkpoint without requiring a deployment GPU.

---

## Model

FireLM contains a single language model, **Fire**, trained through four successive stages of the same architecture.

| Training stage | Checkpoint | Serving status |
| :--- | :--- | :--- |
| Base pre-training | `base_model_33M.pt` | Retained |
| Supervised fine-tuning | `sft_model_33M.pt` | Retained |
| Baseline DPO (v1) | `dpo_model_33M_v1.pt` | Retained |
| **Targeted DPO (v2) — Fire Max** | `dpo_model_33M_v2.pt` | **Deployed** |

These checkpoints represent successive training stages of the same model architecture, not four independently designed models.

The checkpoints are tracked via Git LFS.

The `33M` filename suffix is retained for compatibility. The current Fire architecture contains **30,565,376 parameters**.

The parameter count of all four trained checkpoints was confirmed during comparative evaluation.

Only Fire Max, the final aligned checkpoint, is exposed through the deployed chat interface.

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

See [Architecture & Pipeline](docs/01_architecture_and_pipeline.md) for the complete architecture explanation.

---

## Interactive Architecture Walkthrough

The repository includes an interactive HTML visualization of the Transformer architecture.

**[Interactive Architecture Walkthrough](https://yogeshsikhwal77.github.io/FireLM/model.html)**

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

    D --> O[Comparative Evaluation]
    G --> O
    I --> O
    K --> O

    O --> P[Benchmark Results]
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
| 12. Comparative evaluation | `evaluation/benchmark.py` | 400 predictions and benchmark metrics |
| 13. Model serving | `app/main.py` | REST API and chat interface |

For complete reproduction commands, see the [Training Guide](docs/02_training_guide.md).

---

## Dataset Statistics

### Base Pre-training Dataset

The base language model is pretrained using the TinyStories corpus.

| Metric | Recorded value |
| :--- | :--- |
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
| Synthetic dataset before validation split | 2,458 pairs |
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

Base pre-training and SFT validation losses are not directly comparable because they use different objectives and evaluation data.

### Direct Preference Optimization

FireLM uses two successive rounds of DPO.

| Hyperparameter | Baseline DPO v1 | Targeted DPO v2 |
| :--- | ---: | ---: |
| Preference pairs | 292 | 198 |
| Epochs | 1 | 1 |
| Batch size | 2 | 2 |
| Gradient accumulation | 4 | 4 |
| Nominal effective batch size | 8 | 8 |
| Learning rate | 2e-6 | 1e-6 |
| Beta | 0.1 | 0.08 |
| Initial logged loss | 0.6931 | 0.6931 |
| Final logged loss | 0.6926 | **0.6668** |

The targeted DPO stage recorded a larger reduction in its training objective than the baseline DPO stage.

However, these stages use different preference datasets, reference checkpoints and hyperparameters. Their losses should not be interpreted as directly comparable factual-accuracy measurements.

The comparative evaluation below investigates whether these training changes translate into improved question-answering performance.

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

FireLM v1.0.0 includes a comparative checkpoint benchmark designed to measure story-grounded question-answering performance across successive training stages.

All four checkpoints were evaluated using identical questions, reference answers and decoding parameters.

**[Read the Complete Evaluation Report](docs/04_evaluation_and_results.md)**

### Benchmark Configuration

| Setting | Value |
| :--- | :--- |
| Evaluation samples | 100 |
| Checkpoints evaluated | 4 |
| Total generated predictions | 400 |
| Decoding strategy | Greedy decoding |
| Temperature | 0.0 |
| Maximum generated tokens | 50 |
| Dynamic answer-prefix priming | Disabled |
| Inference device | CUDA |
| PyTorch version | 2.5.1+cu121 |
| Parameters per checkpoint | 30,565,376 |

### Evaluation Dataset

The custom evaluation dataset contains newly authored short stories and question-answer pairs covering five categories.

| Category | Samples |
| :--- | ---: |
| Factual extraction | 25 |
| Chronological ordering | 25 |
| Multi-item extraction | 25 |
| Causal reasoning | 15 |
| Location and time | 10 |
| **Total** | **100** |

The dataset is available in [`evaluation/heldout_qa.json`](evaluation/heldout_qa.json).

### Evaluation Metrics

- **Exact Match (EM):** Percentage of predictions matching a normalized reference answer exactly.
- **Token F1:** Harmonic mean of token-level precision and recall between predictions and reference answers.
- **Category-wise performance:** Exact Match and Token F1 measured independently across question categories.
- **Mean generation latency:** Average recorded generation time per question.
- **Mean generated tokens:** Average number of model tokens produced per response.

The benchmark records both aggregate metrics and individual predictions for transparency.

Exact Match and Token F1 measure normalized text overlap rather than independently verified semantic correctness.

### Checkpoint Comparison

| Checkpoint | Exact Match | Token F1 | Mean Latency |
| :--- | ---: | ---: | ---: |
| Base | 0.00% | 5.05% | 172.21 ms |
| SFT | 22.00% | **38.51%** | 15.67 ms |
| DPO v1 | 22.00% | **38.51%** | 15.21 ms |
| DPO v2 — Fire Max | 22.00% | 38.08% | 14.90 ms |

![Checkpoint Comparison](assets/checkpoint-comparison.png)

Supervised fine-tuning produced the largest improvement in question-answering performance.

Compared with the base checkpoint, Fire Max achieved:

- **22 percentage-point improvement in Exact Match.**
- **33.03 percentage-point improvement in Token F1.**
- Substantially shorter generated responses.
- Lower observed generation latency.

These improvements are specific to the custom evaluation dataset and should not be generalized to unrelated language-model benchmarks.

### Category-wise Exact Match

| Category | Base | SFT | DPO v1 | DPO v2 |
| :--- | ---: | ---: | ---: | ---: |
| Factual | 0.00% | 48.00% | 48.00% | 48.00% |
| Chronology | 0.00% | 8.00% | 8.00% | 8.00% |
| Multi-item | 0.00% | 8.00% | 8.00% | 8.00% |
| Causal | 0.00% | 13.33% | 13.33% | 13.33% |
| Location and time | 0.00% | 40.00% | 40.00% | 40.00% |
| **Overall** | **0.00%** | **22.00%** | **22.00%** | **22.00%** |

### Category-wise Token F1

| Category | Base | SFT | DPO v1 | DPO v2 |
| :--- | ---: | ---: | ---: | ---: |
| Factual | 2.34% | 48.00% | 48.00% | 48.00% |
| Chronology | 8.59% | 34.59% | 34.59% | **36.19%** |
| Multi-item | 6.00% | **40.00%** | **40.00%** | 36.67% |
| Causal | 5.48% | 25.74% | 25.74% | 25.74% |
| Location and time | 0.00% | 40.00% | 40.00% | 40.00% |
| **Overall** | **5.05%** | **38.51%** | **38.51%** | **38.08%** |

![Category-wise Evaluation](assets/category-comparison.png)

Targeted DPO produced a small improvement in chronological Token F1, while multi-item extraction performance declined.

### Inference Performance

| Checkpoint | Mean Generated Tokens | Mean Latency |
| :--- | ---: | ---: |
| Base | 50.00 | 172.21 ms |
| SFT | 4.38 | 15.67 ms |
| DPO v1 | 4.32 | 15.21 ms |
| DPO v2 | 4.23 | 14.90 ms |

![Inference Latency](assets/inference-latency.png)

The base model reached the maximum generation length on every evaluation sample, frequently continuing the story instead of answering the question directly.

Supervised fine-tuning substantially reduced generated answer length and improved question-answering behavior.

The final checkpoint recorded approximately 11.6 times lower mean generation duration than the base checkpoint under these benchmark settings.

However, latency differences are primarily associated with generation length and should not be interpreted as an equivalent improvement in per-token computational throughput.

These latency measurements were recorded locally on CUDA, not on the deployed Render CPU instance.

### Experimental Findings

#### Base → SFT

Supervised fine-tuning produced the most substantial improvements:

- Exact Match increased from 0.00% to 22.00%.
- Token F1 increased from 5.05% to 38.51%.
- Mean generated tokens decreased from 50.00 to 4.38.
- Responses became shorter and more directly related to the question.

The base model primarily exhibited text-continuation behavior, while SFT adapted it toward question answering.

#### SFT → DPO v1

Baseline DPO produced no observed improvement in aggregate benchmark scores.

- Exact Match remained at 22.00%.
- Token F1 remained at 38.51%.

The baseline DPO training loss also remained close to the initial preference-loss value of ln(2).

This motivates further investigation into preference-data quality, candidate diversity and optimization settings.

#### DPO v1 → DPO v2

Targeted DPO produced mixed results:

| Metric | DPO v1 | DPO v2 | Change |
| :--- | ---: | ---: | ---: |
| Overall Exact Match | 22.00% | 22.00% | 0.00 pp |
| Overall Token F1 | 38.51% | 38.08% | -0.43 pp |
| Chronology Token F1 | 34.59% | 36.19% | +1.60 pp |
| Multi-item Token F1 | 40.00% | 36.67% | -3.33 pp |

The targeted DPO objective decreased during training, but this did not translate into an improvement in overall Exact Match or Token F1.

### Key Takeaway

The benchmark suggests that supervised fine-tuning was the primary contributor to the observed question-answering improvements.

Targeted preference alignment produced a small category-specific improvement in chronology, but did not outperform SFT overall on this evaluation dataset.

Fire Max remains deployed as the final experimental checkpoint, rather than because it has been established as the highest-accuracy checkpoint.

These findings highlight the importance of evaluating preference-alignment methods through task-level metrics rather than relying exclusively on training-loss reductions.

### Evaluation Limitations

- The evaluation dataset contains only 100 questions and is partly template-based.
- Exact Match and Token F1 do not capture every semantically correct answer.
- Training-corpus overlap has not been independently verified.
- The benchmark does not measure general-purpose reasoning ability or broad world knowledge.
- Dynamic answer-prefix priming is disabled, so these results do not represent the complete deployed inference pipeline.
- The base checkpoint was not instruction-tuned, making it primarily a baseline for measuring instruction-adaptation gains.
- The benchmark reports a single greedy-decoding evaluation run.
- Small category-level changes have not been established as statistically significant.
- Additional human-verified evaluation is required before making broader factual-accuracy or hallucination-reduction claims.

For detailed methodology, research questions, metric definitions and experimental limitations, see [Evaluation & Results](docs/04_evaluation_and_results.md).

### Reproduce the Benchmark

Run a five-sample smoke test:

```bash
python evaluation/benchmark.py --limit 5
```

Run the full checkpoint comparison:

```bash
python evaluation/benchmark.py
```

The benchmark loads each checkpoint separately, generates predictions and saves aggregate metrics, category-wise scores, latency measurements and individual predictions.

The complete results are saved to:

```text
evaluation/results.json
```

The benchmark supports CPU inference and CUDA when available.

Back up the original results file before running the full benchmark if the published results must be preserved.

Exact reproduction of metrics and latency is not guaranteed across different hardware and runtime environments.

### Evaluation Artifacts

| Artifact | Description |
| :--- | :--- |
| [Evaluation Report](docs/04_evaluation_and_results.md) | Complete methodology, results and experimental analysis |
| [Evaluation Dataset](evaluation/heldout_qa.json) | 100 story-grounded evaluation questions |
| [Benchmark Script](evaluation/benchmark.py) | Comparative checkpoint evaluation |
| [Complete Benchmark Results](evaluation/results.json) | Aggregate scores and all 400 predictions |
| [Checkpoint Comparison Chart](assets/checkpoint-comparison.png) | Exact Match and Token F1 comparison |
| [Category Comparison Chart](assets/category-comparison.png) | Category-wise Token F1 |
| [Inference Latency Chart](assets/inference-latency.png) | Mean generation latency |

The full prediction-level results are included for transparency and independent inspection.

---

## Quick Start

### Prerequisites

- Python 3.10+
- Git and Git LFS
- PyTorch
- NVIDIA GPU for CUDA training
- Ollama for local synthetic data generation

A GPU and Ollama are not required for serving the final checkpoint.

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

Install the project package:

```bash
pip install -e .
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

The original generated training datasets are excluded from Git and can be regenerated using the provided scripts.

The repository supports procedural reproduction of the training pipeline, but identical trained weights and metrics are not guaranteed.

---

## Project Layout

```text
FireLM/
├── .github/
│   └── workflows/
│       └── ci.yml
│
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
│   ├── dpo-v2-loss.png
│   ├── checkpoint-comparison.png
│   ├── category-comparison.png
│   └── inference-latency.png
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
│   ├── 04_evaluation_and_results.md
│   └── FireLM_documentation.pdf
│
├── evaluation/
│   ├── heldout_qa.json
│   ├── benchmark.py
│   └── results.json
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

The evaluation dataset and benchmark results are retained in the repository for reproducibility.

The internal Python package name `nanogpt` and historical checkpoint filenames are retained for compatibility.

---

## Documentation

### Complete Technical Documentation

**[Read the FireLM Technical Documentation (PDF)](docs/FireLM_documentation.pdf)**

The 23-page technical reference covers the architecture, training pipeline, implementation, deployment and known limitations.

The Markdown documentation contains the latest implementation details and should be treated as the current reference where it differs from the PDF.

### Detailed Markdown Documentation

| Document | Description |
| :--- | :--- |
| [Part 1 — Architecture & Pipeline](docs/01_architecture_and_pipeline.md) | Architecture, parameter breakdown, training pipeline and project structure |
| [Part 2 — Training Guide](docs/02_training_guide.md) | Installation, configuration, complete training commands and reproducibility notes |
| [Part 3 — Serving & Reference](docs/03_serving_and_reference.md) | Deployment, API, hardware, testing, troubleshooting and limitations |
| [Part 4 — Evaluation & Results](docs/04_evaluation_and_results.md) | Evaluation methodology, metric definitions, checkpoint comparison, experimental findings and threats to validity |

### Additional Resources

| Resource | Description |
| :--- | :--- |
| [Architecture Walkthrough](https://yogeshsikhwal77.github.io/FireLM/model.html) | Interactive Transformer visualization |
| [Architecture Source](model.html) | Standalone HTML visualization |
| [Live Demo](https://firelm.onrender.com/) | Interactive story-grounded question answering |
| [API Documentation](https://firelm.onrender.com/docs) | Interactive FastAPI reference |
| [Benchmark Results](evaluation/results.json) | Comparative evaluation of all four checkpoints |
| [Release v1.0.0](https://github.com/yogeshsikhwal77/FireLM/releases/tag/v1.0.0) | Published model release |

---

## API Reference

The deployed API is available at:

```text
https://firelm.onrender.com
```

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | GET | Interactive chat interface |
| `/chat` | POST | Story-grounded question answering |
| `/health` | GET | Model availability and device information |
| `/docs` | GET | Interactive FastAPI documentation |
| `/openapi.json` | GET | OpenAPI schema |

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

### Request Fields

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `story` | string | Required | Story context |
| `question` | string | Required | Question regarding the story |
| `temperature` | float | 0.2 | Generation randomness |
| `max_tokens` | integer | 50 | Maximum generated tokens |
| `model_name` | string | `fire-max` | Recommended model identifier |

### Example Response

```json
{
  "answer": "Under the oak tree.",
  "tokens_generated": 6,
  "inference_time_ms": 27.4
}
```

The response is illustrative. Actual generated answers, token counts and latency may vary.

### Health Check

```bash
curl https://firelm.onrender.com/health
```

Example successful response:

```json
{
  "status": "ok",
  "device": "cpu",
  "vram_used_mb": 0.0
}
```

The health endpoint returns HTTP 503 if the Fire Max inference engine is unavailable.

### Guided Generation

The deployed application uses dynamic answer-prefix priming for supported question patterns.

These heuristics encourage more structured responses but do not guarantee factual correctness.

The comparative benchmark disables these heuristics to evaluate all four checkpoints under a common generation configuration.

For complete API request fields, model aliases, generation behavior and error handling, see the [API Reference](docs/03_serving_and_reference.md#api-reference).

---

## Deployment

FireLM is deployed on Render using its native Python runtime.

| Setting | Value |
| :--- | :--- |
| Hosting | Render |
| Service name | firelm |
| Runtime | Python 3 |
| Repository | `yogeshsikhwal77/FireLM` |
| Branch | main |
| Region | Oregon (US West) |
| Instance | Free |
| Inference | CPU |
| Auto-deploy | On Commit |
| Checkpoint | `dpo_model_33M_v2.pt` |
| Deployment URL | https://firelm.onrender.com/ |

### Build Command

```bash
pip install --no-cache-dir -r requirements.txt
```

### Start Command

```bash
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

Render supplies the `PORT` environment variable.

The repository also contains a Dockerfile for alternative container-based deployment.

### Deployment Architecture

```mermaid
flowchart LR
    U[User] --> W[Web Interface]
    W --> A[FastAPI]
    A --> I[Inference Engine]
    I --> M[Fire Max Checkpoint]
    M --> I
    I --> A
    A --> W
```

Only one model instance is loaded to minimize memory consumption.

Compatibility model aliases reference the same inference engine.

The free Render instance may introduce cold-start delays after inactivity.

FireLM is deployed as an experimental inference prototype rather than a production-critical AI service.

---

## Testing and Continuous Integration

FireLM includes automated model unit tests and a GitHub Actions continuous integration workflow.

[![FireLM CI](https://github.com/yogeshsikhwal77/FireLM/actions/workflows/ci.yml/badge.svg)](https://github.com/yogeshsikhwal77/FireLM/actions/workflows/ci.yml)

### Unit Tests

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

To run them locally:

```bash
pip install pytest
python -m pytest tests/ -v
```

### GitHub Actions

The CI workflow is defined in:

```text
.github/workflows/ci.yml
```

The workflow runs automatically on:

- Pushes to the `main` branch.
- Pull requests targeting `main`.
- Manual workflow dispatch.

### CI Pipeline

```mermaid
flowchart TD
    A[Push or Pull Request] --> B[Checkout Repository]
    B --> C[Set Up Python 3.11]
    C --> D[Install CPU PyTorch]
    D --> E[Install Project Dependencies]
    E --> F[Run Pytest]
    F --> G{Tests Passed?}
    G -->|Yes| H[Successful CI]
    G -->|No| I[Failed CI]
```

The workflow runs on an Ubuntu runner and uses CPU-based PyTorch.

Git LFS checkpoint downloads are disabled because the model architecture unit tests do not require trained checkpoints.

GPU access, Ollama and training datasets are not required for CI.

**[View GitHub Actions Runs](https://github.com/yogeshsikhwal77/FireLM/actions)**

The automated tests validate core model architecture behavior.

Checkpoint inference and question-answering performance are evaluated separately through the comparative benchmark.

Full training, tokenizer, preference optimization and API integration test coverage remain future improvements.

---

## Limitations

### Model Capability

- Fire is a small, domain-specific language model rather than a general-purpose assistant.
- The model is primarily trained for simple story-grounded question answering.
- The 512-token context window limits long inputs.
- The model may hallucinate details, make ordering errors or produce incomplete answers.
- Complex reasoning, arithmetic and broad factual knowledge remain limited.

### Training and Alignment

- Automatically generated training labels may contain inaccuracies or positional bias.
- The SFT validation split is performed at the question-answer-pair level rather than the story level.
- Targeted preference construction may incorrectly reject semantically valid answers.
- DPO training loss does not directly measure factual correctness.
- Targeted DPO did not improve overall benchmark performance compared with SFT.
- Original training datasets and complete training logs are not included.
- Identical training results are not guaranteed when regenerating synthetic datasets.

### Evaluation

- Evaluation is limited to a custom 100-question, partly template-based benchmark.
- Fire Max achieved 22.00% Exact Match and 38.08% Token F1 on the current benchmark.
- Exact Match and Token F1 do not fully capture semantic answer correctness.
- Training-corpus overlap has not been independently verified.
- Small category-level changes have not been established as statistically significant.
- Production answer-prefix priming has not yet been evaluated independently.
- Recorded CUDA generation latency does not represent deployed CPU API latency.

### Deployment

- Earlier checkpoints are retained for experimentation but are not served separately.
- Render's free instance may introduce cold-start delays.
- KV caching and streaming responses are not implemented.
- Explicit application-level rate limiting and input-length validation remain future improvements.

FireLM is intended for education, research and experimentation, not production-critical decision-making.

---

## Roadmap

### Completed

- [x] Train a custom byte-level BPE tokenizer.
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
- [x] Build interactive architecture visualization.
- [x] Visualize recorded training metrics.
- [x] Add automated GitHub Actions testing.
- [x] Create a custom 100-question evaluation dataset.
- [x] Implement comparative checkpoint benchmarking.
- [x] Compare Base, SFT, DPO v1 and DPO v2.
- [x] Generate comparative evaluation results.
- [x] Publish detailed evaluation documentation.
- [x] Host the interactive architecture walkthrough.
- [x] Publish version 1.0.0.

### Future Work

- [ ] Expand the benchmark with more diverse evaluation samples.
- [ ] Add human-verified semantic answer evaluation.
- [ ] Verify evaluation-data separation from training corpora.
- [ ] Introduce story-level validation splitting.
- [ ] Improve synthetic preference-data quality.
- [ ] Investigate candidate-ordering bias.
- [ ] Improve DPO effectiveness through controlled ablation studies.
- [ ] Evaluate production answer-prefix priming separately.
- [ ] Measure deployed CPU inference latency.
- [ ] Improve tokenizer, masking and DPO test coverage.
- [ ] Add API integration tests.
- [ ] Improve training reproducibility.
- [ ] Correct remaining legacy script defaults.
- [ ] Implement KV caching for faster generation.
- [ ] Implement streaming responses.
- [ ] Add input-length validation and rate limiting.
- [ ] Evaluate a larger local judge.

---

## Acknowledgments

- [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) — Base pre-training corpus.
- [TinyStories-Instruct](https://huggingface.co/datasets/roneneldan/TinyStories-Instruct) — Seed instruction data.
- [Qwen](https://huggingface.co/Qwen) — Local synthetic data generation and preference judging.
- [Ollama](https://ollama.com/) — Local language model inference.
- [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) — Byte-level BPE tokenizer training.
- [PyTorch](https://pytorch.org/) — Deep learning framework.
- [FastAPI](https://fastapi.tiangolo.com/) — Inference API.
- [Render](https://render.com/) — Deployment hosting.
- [GitHub Actions](https://github.com/features/actions) — Continuous integration.

### Research References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Vaswani et al.
- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759) — Eldan and Li.
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) — Rafailov et al.

---

## License

MIT — see [LICENSE](LICENSE).

Copyright (c) 2026 Yogesh Sikhwal.