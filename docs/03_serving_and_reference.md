# Part 3 — Serving & Reference

_Part of the full documentation for [FireLM](https://github.com/yogeshsikhwal77/FireLM). See also: [Part 1 — Architecture & Pipeline](01_architecture_and_pipeline.md) · [Part 2 — Training Guide](02_training_guide.md) · [Part 4 — Evaluation & Results](04_evaluation_and_results.md)._

## Contents

* [Deployment Notes](#deployment-notes)
* [API Reference](#api-reference)
* [Hardware and Memory Budget](#hardware-and-memory-budget)
* [Testing and Continuous Integration](#testing-and-continuous-integration)
* [Troubleshooting](#troubleshooting)
* [Limitations](#limitations)
* [Roadmap](#roadmap)
* [License](#license)

---

## Deployment Notes

The live demo (**https://firelm.onrender.com/**) runs the FastAPI application defined in `app/main.py`.

FireLM is deployed on Render using the native Python runtime, CPU-based inference, and automatic deployments from the GitHub repository's `main` branch.

### Production Configuration

| Setting | Value |
| :--- | :--- |
| Hosting platform | Render |
| Service name | firelm |
| Repository | `yogeshsikhwal77/FireLM` |
| Branch | `main` |
| Runtime | Python 3 |
| Region | Oregon (US West) |
| Root directory | Repository root |
| Instance type | Free |
| Auto-deploy | On Commit |
| Inference device | CPU |
| Model architecture | Decoder-only Transformer |
| Model parameters | 30,565,376 |
| Deployed checkpoint | `checkpoints/dpo_model_33M_v2.pt` |
| Production URL | https://firelm.onrender.com/ |

### Live Interface

![FireLM Live Demo](../assets/firelm-demo.png)

The interface supports:

* Story-grounded question answering
* Built-in story presets
* Custom story input
* Adjustable temperature
* Adjustable maximum generation length
* Inference-latency statistics
* Generated-token statistics
* Light and dark themes

### Build Command

```bash
pip install --no-cache-dir -r requirements.txt
```

The serving environment requires PyTorch, NumPy, FastAPI, Uvicorn, Tokenizers, Pydantic, and PyYAML.

PyYAML is required because the model configuration module imports `yaml`.

If the serving requirements do not already include it, add `pyyaml` before performing a fresh deployment.

### Start Command

```bash
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

The `$PORT` environment variable is supplied by Render.

The root `requirements.txt` specifies the CPU PyTorch wheel repository as an additional package index.

This supports CPU-based deployment, although the extra-index configuration alone does not strictly guarantee selection of a CPU-only PyTorch wheel.

The deployed application does not require GPU acceleration.

The free instance may spin down after inactivity, resulting in a slower initial response while the service starts.

### Local Serving

Clone the repository and retrieve the actual checkpoint files:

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

Install the required dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Start the server:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

Ollama and the original training datasets are not required for serving the trained Fire checkpoint.

### Docker Support

The repository also includes a Dockerfile for alternative container-based deployment:

```dockerfile
FROM python:3.11-slim

WORKDIR /code

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Hugging Face Spaces routes traffic to port 7860 by default
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
```

The port comment references Hugging Face Spaces conventions.

The current Render deployment uses the native Python runtime rather than this Dockerfile.

Before building the container, ensure that the Git LFS checkpoint objects have been downloaded and the serving dependency list is complete.

### Deployment Architecture

```mermaid
flowchart LR
    U[User] --> W[Web Interface]
    W --> A[FastAPI Backend]
    A --> I[StoryQA Inference Engine]
    I --> T[Custom BPE Tokenizer]
    T --> M[Fire Max Checkpoint]
    M --> I
    I --> A
    A --> W
```

The application loads one model instance and reuses it across inference requests.

---

## Model Loading and Selection

FireLM contains a single trained language model, **Fire**, with approximately 30.6 million parameters.

The deployed application loads the final Fire Max checkpoint:

```text
checkpoints/dpo_model_33M_v2.pt
```

This checkpoint represents the final stage of targeted Direct Preference Optimization.

The chat interface exposes only Fire Max.

### Engine Registry

`app/schemas.py` defines `ChatRequest.model_name` as a string field rather than a strictly validated enumeration.

The engine registry in `app/main.py` determines the supported model identifiers.

After loading Fire Max successfully, the application registers:

```python
engines["fire-max"] = engine

engines["fire"] = engine
engines["fire-medium"] = engine
engines["fire-high"] = engine
```

These compatibility aliases reference the same Fire Max inference engine.

They do not load separate checkpoint instances.

| Model identifier | Actual checkpoint |
| :--- | :--- |
| `fire-max` | `dpo_model_33M_v2.pt` |
| `fire` | Alias to Fire Max |
| `fire-medium` | Alias to Fire Max |
| `fire-high` | Alias to Fire Max |

The recommended model identifier for API requests is `fire-max`.

The registry is populated only after the final checkpoint has been loaded successfully.

### Available Training Checkpoints

The repository retains four successive checkpoints of the same Fire architecture:

```text
checkpoints/base_model_33M.pt
checkpoints/sft_model_33M.pt
checkpoints/dpo_model_33M_v1.pt
checkpoints/dpo_model_33M_v2.pt
```

| Checkpoint | Training stage | Serving status |
| :--- | :--- | :--- |
| `base_model_33M.pt` | Base pre-training | Retained |
| `sft_model_33M.pt` | Supervised fine-tuning | Retained |
| `dpo_model_33M_v1.pt` | Baseline preference alignment | Retained |
| `dpo_model_33M_v2.pt` | Targeted preference alignment | Deployed |

These are not four independently designed models.

All four checkpoints contain the same 30,565,376-parameter architecture.

The checkpoints are tracked through Git LFS.

The earlier checkpoints are retained for experimentation and comparative evaluation.

### Generation Behavior in Production

Every `/chat` request passes through `app/main.py`'s `generate_guided()` function.

This is an extension of the answer-prefix-priming experiment in `test_cot.py`.

`get_dynamic_prefix()` inspects the question and applies natural-language answer prefixes for supported question patterns.

Examples include:

| Question pattern | Prefix behavior |
| :--- | :--- |
| `what two...` | Starts with `A` |
| `name two...` | Starts with `A` |
| `why...` | Starts with `Because` |
| `when...` | Starts with `When` |
| `where did X go` | Starts with `X went to the` |
| `what did X do after Y` | Starts with `After Y, X` |
| `what did X do before...` | Starts with the actor's name |

The application falls back to unprimed decoding if the primed attempt produces no usable continuation.

List-style questions use a minimum generation threshold of six tokens before EOS is allowed.

This discourages premature termination but does not guarantee that every requested item is returned.

The model generates tokens autoregressively until EOS or the requested generation limit is reached.

### Production vs. Benchmark Generation

| Setting | Production application | Comparative benchmark |
| :--- | :--- | :--- |
| Checkpoints | Fire Max only | All four |
| Device | CPU deployment | Recorded on CUDA |
| Temperature | Configurable | 0.0 |
| Answer-prefix priming | Enabled for supported questions | Disabled |
| Minimum-token heuristics | Enabled for list-style questions | Disabled |
| Generation limit | Configurable | 50 tokens |
| Evaluation | Interactive usage | Fixed 100-question dataset |

The benchmark evaluates the underlying checkpoints using unprimed greedy decoding.

The production decoding heuristics have not yet been independently evaluated on the same benchmark.

Production CPU latency should not be inferred from the recorded CUDA benchmark results.

---

## API Reference

Request and response schemas are defined in `app/schemas.py`.

### Base URLs

| Environment | Base URL |
| :--- | :--- |
| Local development | `http://127.0.0.1:8000` |
| Production | `https://firelm.onrender.com` |

### Available Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | GET | Interactive chat interface |
| `/chat` | POST | Story-grounded question answering |
| `/health` | GET | Model availability and device information |
| `/docs` | GET | Interactive FastAPI documentation |
| `/openapi.json` | GET | OpenAPI schema |

### `POST /chat`

Generates an answer to a question using the supplied story context.

#### Local Request

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "story": "Tim lost his red ball in the garden. He searched behind the shed and found it under the oak tree.",
    "question": "Where did Tim find his ball?",
    "temperature": 0.2,
    "max_tokens": 60,
    "model_name": "fire-max"
  }'
```

#### Production Request

```bash
curl -X POST https://firelm.onrender.com/chat \
  -H "Content-Type: application/json" \
  -d '{
    "story": "Tim lost his red ball in the garden. He searched behind the shed and found it under the oak tree.",
    "question": "Where did Tim find his ball?",
    "temperature": 0.2,
    "max_tokens": 60,
    "model_name": "fire-max"
  }'
```

### Request Fields

| Field | Type | Default | Notes |
| :--- | :--- | :--- | :--- |
| `story` | string | Required | Story context |
| `question` | string | Required | Question about the supplied story |
| `temperature` | float | `0.2` | Range `0.0`–`2.0`; `0` enables greedy decoding |
| `max_tokens` | integer | `50` | Range `1`–`128` |
| `model_name` | string | `"fire-max"` | Recommended model identifier |

The combined tokenized prompt is left-truncated when it exceeds the 512-token context window.

### Example Response

```json
{
  "answer": "Under the oak tree.",
  "tokens_generated": 6,
  "inference_time_ms": 27.4
}
```

`ChatResponse` contains exactly these three fields.

There is no `model_stage` field in the current implementation.

The response above is illustrative. Actual generated text, token counts, and inference latency may vary.

For prefix-primed responses, `tokens_generated` measures the generated continuation rather than all text displayed in the final answer.

Inference timing measures the generation routine rather than full HTTP request latency.

### Errors

| Status | When |
| :--- | :--- |
| `422` | Missing or invalid request fields |
| `404` | Requested model identifier is not registered |
| `500` | Unexpected server-side inference error |

If Fire Max is not loaded, its identifier and compatibility aliases are not registered. Requests for unavailable models return HTTP 404.

For production requests, use `fire-max`.

### `GET /health`

Production endpoint:

```text
https://firelm.onrender.com/health
```

Example request:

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

`HealthResponse` contains exactly these three fields.

There is no `loaded_checkpoint` field in the current implementation.

The health endpoint checks whether the Fire Max inference engine is available:

```python
engine = engines.get("fire-max")

if engine is None:
    raise HTTPException(
        status_code=503,
        detail="Fire Max is not loaded"
    )
```

If the model is unavailable, the endpoint returns HTTP 503:

```json
{
  "detail": "Fire Max is not loaded"
}
```

This prevents reporting successful model availability when no Fire Max engine has been registered.

The endpoint verifies model registration, but it does not perform a complete inference test for every request.

### `GET /`

Serves:

```text
app/static/index.html
```

through FastAPI's `FileResponse`.

Returns HTTP 404 if the HTML file is missing.

### `GET /docs`

Interactive API documentation is available at:

```text
https://firelm.onrender.com/docs
```

The interface allows users to inspect request schemas and manually test API endpoints.

### CORS Configuration

The current application uses permissive CORS settings:

```python
allow_origins=["*"]
allow_credentials=True
allow_methods=["*"]
allow_headers=["*"]
```

This configuration is intended for the experimental public demo.

A production-critical deployment should restrict allowed origins, review credential handling, and introduce appropriate authentication and request-rate controls.

---

## Hardware and Memory Budget

The training configuration is designed around a 6 GB GPU memory budget.

### bfloat16 Autocast

bfloat16 autocast reduces memory requirements for eligible operations compared with float32.

It provides a wider exponent range than float16 and can improve training efficiency on supported hardware.

The recorded training pipeline uses bfloat16 autocast rather than converting every stored parameter to bfloat16.

### Scaled Dot-Product Attention

The Transformer implementation uses:

```python
F.scaled_dot_product_attention(
    q, k, v,
    is_causal=True
)
```

PyTorch may select optimized attention kernels, including FlashAttention, depending on the hardware and runtime configuration.

The implementation does not guarantee that FlashAttention is selected on every device.

### Memory-Mapped Pre-tokenization

The training dataset is accessed through:

```python
np.memmap(dtype=np.uint16)
```

This avoids loading the entire encoded corpus into system RAM.

### Tied Embeddings

The output projection shares weights with the token embedding matrix:

```python
self.lm_head.weight = self.tok_emb.weight
```

Weight tying reduces the number of distinct trainable parameters by avoiding a separate output embedding matrix.

### Frozen Reference Policy for DPO

The DPO reference model runs without gradients or optimizer states.

However, it still requires a second copy of the model weights in memory.

Chosen and rejected sequences are processed in separate forward passes.

### Local Judge

Qwen 2.5 3B runs through Ollama.

Synthetic instruction generation and preference labeling do not require paid hosted inference APIs.

The local judge is not part of the deployed inference application.

### Out-of-Memory Handling

If CUDA runs out of memory during training, reduce `batch_size` and increase `grad_accum` to maintain a similar effective batch size.

For example:

```text
batch_size = 16
grad_accum = 4
effective batch size = 64

batch_size = 8
grad_accum = 8
effective batch size = 64
```

Changing these settings can affect training behavior and runtime.

### CPU Serving

The deployed application uses CPU-based inference.

Only the Fire Max checkpoint is loaded.

Compatibility aliases share the same engine rather than loading additional model copies.

This reduces memory consumption and supports deployment within the free-instance memory budget.

---

## Testing and Continuous Integration

FireLM includes automated architecture-level unit tests.

### Run Tests Locally

```bash
pip install pytest
python -m pytest tests/ -v
```

Alternatively:

```bash
make test
```

### Unit Tests

| Test | Purpose |
| :--- | :--- |
| `test_shapes` | Verifies forward-pass tensor shapes and scalar loss |
| `test_weight_tying` | Verifies shared input and output embedding weights |
| `test_causality` | Verifies that changes to future tokens do not affect earlier positions |
| `test_ignore_index` | Checks that forward loss remains finite with masked targets |

Tests are defined in:

```text
tests/test_model.py
```

These tests validate core architecture behavior.

They do not independently establish model factual accuracy, training convergence, or complete serving reliability.

### GitHub Actions

The continuous integration workflow is defined in:

```text
.github/workflows/ci.yml
```

[![FireLM CI](https://github.com/yogeshsikhwal77/FireLM/actions/workflows/ci.yml/badge.svg)](https://github.com/yogeshsikhwal77/FireLM/actions/workflows/ci.yml)

The workflow runs on:

* Pushes to `main`
* Pull requests targeting `main`
* Manual workflow dispatch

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

The CI workflow uses CPU-based PyTorch.

Git LFS checkpoint downloads are disabled because architecture unit tests do not require trained checkpoint files.

GPU access, Ollama, and training datasets are not required for the CI tests.

[View GitHub Actions Runs](https://github.com/yogeshsikhwal77/FireLM/actions)

### Comparative Model Evaluation

The separate evaluation benchmark compares all four trained checkpoints on 100 story-grounded questions.

```bash
python evaluation/benchmark.py
```

See [Part 4 — Evaluation & Results](04_evaluation_and_results.md) for complete benchmark details.

Tokenizer round-trip tests, detailed SFT masking tests, DPO tests, and API integration tests remain planned improvements.

---

## Troubleshooting

| Issue | Root cause | Solution |
| :--- | :--- | :--- |
| Checkpoint files are approximately 130 bytes | Git LFS pointer files instead of actual weights | Run `git lfs install` and `git lfs pull` |
| `ModuleNotFoundError: yaml` | PyYAML is missing from the environment | Run `pip install pyyaml` |
| `train_base.py` does not support `--config` | Configuration path is fixed | Edit `configs/base.yaml` |
| `train_sft.py` cannot find its default configuration | Legacy `configs/sft.yaml` path | Pass `--config configs/sft_33M.yaml` |
| `judge1.py` overwrites single-question output | Shared default output filename | Pass `--output data/sft/aligned_pairs_1000.json` |
| `merge_data.py` cannot find input files | Input paths are fixed | Use the expected dataset filenames |
| `generate_targeted_dpo.py` cannot load the checkpoint | Legacy default checkpoint path | Pass `--model-path checkpoints/dpo_model_33M_v1.pt` |
| `test_cot.py` cannot load its checkpoint | Legacy checkpoint filename | Update the script to use `dpo_model_33M_v2.pt` |
| Missing `datasets` or `ollama` modules | Optional training dependencies are not installed | Run `pip install datasets ollama` |
| Judge model is unavailable | Qwen has not been downloaded or Ollama is not running | Run `ollama pull qwen2.5:3b` and start Ollama |
| Error loading the model state dictionary | Architecture or checkpoint mismatch | Verify the checkpoint configuration |
| Generated text is corrupted | Tokenizer and checkpoint mismatch | Use the tokenizer corresponding to the trained checkpoint |
| DPO loss remains near 0.693 | Weak preference signal or insufficient optimization | Review preference labels, learning rate, gradients, and training configuration |
| Judge favors one candidate position | Potential positional bias or inconsistent judgments | Randomize candidate order and manually inspect a subset of labels |
| CUDA is unavailable | Incompatible PyTorch build, driver, or hardware | Install compatible CUDA-enabled PyTorch |
| Byte-level symbols appear in generated text | Missing ByteLevel decoder | Set `tokenizer.decoder = ByteLevel()` |
| Slow first production response | Free-instance cold start | Allow the service to initialize and retry |
| Production checkpoint fails to load | Missing weights or invalid checkpoint | Verify Git LFS objects and checkpoint paths |
| `/health` returns HTTP 503 | Fire Max has not been registered | Check startup logs and checkpoint availability |
| `/chat` returns HTTP 404 | Model identifier is not registered | Use `fire-max` and verify `/health` |
| CPU inference is slow | CPU execution and repeated autoregressive forward passes | Reduce generation length and use a shorter prompt |

---

## Limitations

### Model Capability

* Fire is a small, domain-specific language model.
* The model is primarily trained for simple story-grounded question answering.
* It does not provide reliable general-purpose assistant capabilities.
* It may hallucinate details, repeat text, or generate incomplete answers.
* Multi-step reasoning and arithmetic remain weak.
* The 512-token context window limits long inputs.

### Training and Alignment

* Synthetic training labels may contain factual inaccuracies.
* Candidate-ordering bias in the local judge requires further investigation.
* Targeted preference pairs may include semantically correct responses labeled as rejected.
* DPO training loss does not directly measure factual correctness.
* Targeted DPO did not improve overall benchmark performance compared with SFT.

### Evaluation

* The comparative benchmark contains 100 questions.
* Some evaluation questions are template-based.
* Exact Match and Token F1 do not fully measure semantic correctness.
* Training-corpus overlap has not been independently verified.
* The benchmark uses one greedy-decoding configuration.
* Production answer-prefix priming has not been separately evaluated.
* Recorded CUDA latency is not equivalent to production CPU latency.

### Deployment

* Only Fire Max is exposed through the interactive interface.
* Earlier checkpoints are retained but not independently served.
* Render's free instance may introduce cold-start delays.
* The current generation implementation does not use KV caching.
* Streaming responses are not implemented.
* The demo does not implement explicit application-level rate limiting.
* Story and question fields do not currently enforce explicit input-length limits before tokenization.
* Checkpoint loading uses trusted PyTorch checkpoint files. Untrusted serialized checkpoint files should not be loaded.

FireLM is intended for education, experimentation, and research-oriented development rather than production-critical decision-making.

---

## Roadmap

### Completed

* [x] Deploy Fire Max through FastAPI.
* [x] Build the interactive chat interface.
* [x] Support CPU-based model inference.
* [x] Add configurable generation settings.
* [x] Provide inference-latency and token statistics.
* [x] Retain all four training checkpoints through Git LFS.
* [x] Register compatibility aliases only after successful model loading.
* [x] Check Fire Max availability through `/health`.
* [x] Add automated model unit tests.
* [x] Configure GitHub Actions continuous integration.
* [x] Create a custom 100-question evaluation dataset.
* [x] Implement comparative checkpoint benchmarking.
* [x] Publish category-wise evaluation results.
* [x] Host the interactive architecture walkthrough.
* [x] Publish FireLM v1.0.0.

### Future Work

* [ ] Simplify the backend model registry.
* [ ] Strictly validate supported model identifiers.
* [ ] Expose a configurable base training configuration path.
* [ ] Add a dedicated DPO configuration file.
* [ ] Correct remaining legacy script defaults.
* [ ] Improve tokenizer, SFT masking, and DPO test coverage.
* [ ] Add API integration tests.
* [ ] Expand the evaluation dataset.
* [ ] Add human-verified semantic evaluation.
* [ ] Verify training and evaluation dataset separation.
* [ ] Investigate candidate-ordering bias.
* [ ] Improve synthetic preference-data quality.
* [ ] Conduct controlled DPO ablation experiments.
* [ ] Evaluate production answer-prefix priming.
* [ ] Benchmark production CPU inference latency.
* [ ] Implement KV caching.
* [ ] Implement streaming responses.
* [ ] Add input-length validation and rate limiting.
* [ ] Evaluate a larger local judge model.

---

## License

MIT — see [`LICENSE`](../LICENSE).

Copyright (c) 2026 Yogesh Sikhwal.