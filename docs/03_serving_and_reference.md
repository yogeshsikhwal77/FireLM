# Part 3 — Serving & Reference

_Part of the full documentation for [FireLM](https://github.com/yogeshsikhwal77/FireLM). See also: [Part 1 — Architecture & Pipeline](01_architecture_and_pipeline.md) · [Part 2 — Training Guide](02_training_guide.md)._

## Contents

* [Deployment Notes](#deployment-notes)
* [API Reference](#api-reference)
* [Hardware and Memory Budget](#hardware-and-memory-budget)
* [Testing](#testing)
* [Troubleshooting](#troubleshooting)
* [Limitations](#limitations)
* [Roadmap](#roadmap)
* [License](#license)

---

## Deployment Notes

The live demo (**https://firelm.onrender.com/**) runs the FastAPI application defined in `app/main.py`.

FireLM is deployed on Render using the native Python runtime, with CPU-based inference and automatic deployments from the GitHub repository's `main` branch.

### Production Configuration

| Setting | Value |
| :--- | :--- |
| Hosting platform | Render |
| Service name | FireLM |
| Repository | `yogeshsikhwal77/FireLM` |
| Branch | `main` |
| Runtime | Python 3 |
| Region | Oregon (US West) |
| Root directory | Repository root |
| Instance type | Free |
| Auto-deploy | On Commit |
| Inference device | CPU |
| Deployed checkpoint | `checkpoints/dpo_model_33M_v2.pt` |
| Production URL | https://firelm.onrender.com/ |

### Build Command

```bash
pip install --no-cache-dir -r requirements.txt
```

### Start Command

```bash
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

The `$PORT` environment variable is supplied by Render.

The root `requirements.txt` uses the CPU PyTorch wheel index (`--extra-index-url https://download.pytorch.org/whl/cpu`), so the deployed application is intended to perform inference on CPU.

The free instance may spin down after inactivity, resulting in a slower initial response while the service starts.

### Docker Support

The repository also includes a Dockerfile for container-based deployment:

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

### Model Loading and Selection

FireLM contains a single trained language model, **Fire**, with approximately 30.6 million parameters.

The production application loads the final Fire Max checkpoint:

```text
checkpoints/dpo_model_33M_v2.pt
```

This checkpoint represents the final stage of targeted Direct Preference Optimization (DPO v2).

The chat interface exposes only Fire Max.

`app/schemas.py`'s `ChatRequest.model_name` is a plain string field, not a strictly validated enumeration.

The engine registry in `app/main.py` determines which model names work.

For Fire inference, the relevant checkpoint mapping is:

```python
"fire-max": "checkpoints/dpo_model_33M_v2.pt"
```

The backend retains the following Fire compatibility aliases:

```python
engines["fire"] = engines["fire-medium"] = engines["fire-high"] = engines.get("fire-max")
```

These aliases point to the same Fire Max inference engine rather than loading separate model instances.

| Model identifier | Actual checkpoint |
| :--- | :--- |
| `fire-max` | `dpo_model_33M_v2.pt` |
| `fire` | Alias to Fire Max |
| `fire-medium` | Alias to Fire Max |
| `fire-high` | Alias to Fire Max |

The recommended model identifier for all API requests is `fire-max`.

Only one model instance is intended to be loaded in production. This is a memory-saving measure designed around Render's 512 MB free-tier memory budget.

### Available Training Checkpoints

The repository contains four successive checkpoints of the Fire architecture:

```text
checkpoints/base_model_33M.pt
checkpoints/sft_model_33M.pt
checkpoints/dpo_model_33M_v1.pt
checkpoints/dpo_model_33M_v2.pt
```

| Checkpoint | Training stage |
| :--- | :--- |
| `base_model_33M.pt` | Base pre-training |
| `sft_model_33M.pt` | Supervised fine-tuning |
| `dpo_model_33M_v1.pt` | Baseline preference alignment |
| `dpo_model_33M_v2.pt` | Targeted preference alignment |

They are tracked via Git LFS.

The earlier checkpoints are retained for reproducibility, experimentation, and future comparative evaluation.

The final Fire Max checkpoint is used for production inference.

### Generation Behavior in Production

Every `/chat` request goes through `app/main.py`'s `generate_guided()`.

This is an extension of the Answer-Prefix-Priming idea from `test_cot.py`.

`get_dynamic_prefix()` inspects the question and applies natural-language answer prefixes for several question patterns:

* `what two...`
* `name two...`
* `why...`
* `when...`
* `where did X go`
* `what did X do after/before Y`

The application falls back to unprimed decoding if the primed attempt produces nothing.

List-style questions use a minimum generation threshold of six tokens before EOS is allowed.

This discourages early termination but does not guarantee that both requested items are returned.

---

## API Reference

The request and response schemas are defined in `app/schemas.py`.

### Base URLs

| Environment | Base URL |
| :--- | :--- |
| Local development | `http://127.0.0.1:8000` |
| Production | `https://firelm.onrender.com` |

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
| `story` | string | required | Combined prompt is left-truncated if it exceeds the context window |
| `question` | string | required | Question about the supplied story |
| `temperature` | float | `0.2` | Range `0.0`–`2.0`; `0` means greedy decoding |
| `max_tokens` | int | `50` | Range `1`–`128` |
| `model_name` | string | `"fire-max"` | Recommended identifier for the deployed Fire model |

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

The response above is illustrative; actual output and inference latency may vary.

### Errors

| Status | When |
| :--- | :--- |
| `422` | Missing or invalid field (standard FastAPI/Pydantic validation) |
| `404` | `model_name` is not a key in the engine registry |
| `500` | An unloaded alias can point to `None`, causing an unhandled inference error |

The engine names listed in error responses may include unloaded aliases.

For production requests, use `fire-max`.

### `GET /health`

Production endpoint:

```text
https://firelm.onrender.com/health
```

Example response:

```json
{
  "status": "ok",
  "device": "cpu",
  "vram_used_mb": 0.0
}
```

`HealthResponse` contains exactly these three fields.

There is no `loaded_checkpoint` field in the implementation.

Returns `503 No models loaded yet` if the `engines` dictionary is empty.

**Known issue:** Startup creates aliases even if their checkpoint is missing, so the current health check can report `ok` without a usable engine.

It is not a reliable readiness check until this behavior is corrected.

### `GET /`

Serves `app/static/index.html` through `FileResponse`.

Returns `404` if the HTML file is missing.

CORS is open (`allow_origins=["*"]`) on every route.

The interactive chat interface is available at:

https://firelm.onrender.com/

---

## Hardware and Memory Budget

Training is engineered around a 6 GB VRAM budget, including DPO.

### bfloat16 Autocast

Reduces memory requirements for eligible operations compared with float32 and provides a wider exponent range than float16.

### Scaled Dot-Product Attention

`F.scaled_dot_product_attention` can use fused attention kernels, including FlashAttention, when supported by the hardware and PyTorch configuration.

Otherwise, PyTorch selects another supported attention backend.

### Memory-Mapped Pre-tokenization

The training dataset is accessed directly from disk through:

```python
np.memmap(dtype=np.uint16)
```

This avoids loading the entire tokenized corpus into system RAM.

### Tied Embeddings

Sharing weights between `tok_emb` and `lm_head` reduces the parameter count and checkpoint size.

### Frozen Reference Policy for DPO

The DPO reference model runs without gradients or optimizer states.

However, it still requires a second copy of the model weights in memory.

Chosen and rejected sequences use separate forward passes.

### Local Judge

Qwen 2.5 3B runs through Ollama on the same machine.

Synthetic data generation and preference judging do not require a hosted inference API.

### Out-of-Memory Handling

If CUDA runs out of memory during training, lower `batch_size` and increase `grad_accum` to maintain the same effective batch size.

For example:

```text
batch_size = 16, grad_accum = 4
effective batch size = 64

batch_size = 8, grad_accum = 8
effective batch size = 64
```

### Serving

Serving runs on CPU by design.

Only the Fire Max (~30.6M-parameter) checkpoint is intended to be loaded in the current deployment.

Compatibility aliases share the same inference engine rather than loading additional checkpoint copies.

This reduces memory consumption and allows the application to run on Render's free instance.

---

## Testing

Run the unit tests:

```bash
pytest -q
```

| Test | Purpose |
| :--- | :--- |
| `test_shapes` | Verifies forward-pass tensor shapes |
| `test_weight_tying` | Verifies shared token embedding and output head weights |
| `test_causality` | Verifies that a token cannot attend to future tokens |
| `test_ignore_index` | Verifies that loss ignores targets masked with `-100` |

These tests are defined in:

```text
tests/test_model.py
```

Tokenizer round-trip tests and SFT-masking-specific tests are planned additions.

---

## Troubleshooting

| Issue | Root cause | Solution |
| :--- | :--- | :--- |
| Checkpoints are ~130 bytes of text | Git LFS pointer files instead of actual weights | Run `git lfs install` and `git lfs pull` |
| `train_base.py` ignores `--config` | Hardcoded `configs/base.yaml` path | Edit `configs/base.yaml` directly |
| `judge1.py` overwrites `judge.py` output | Both scripts share the same default output path | Pass `--output data/sft/aligned_pairs_1000.json` explicitly |
| `merge_data.py` cannot find files | Input paths are hardcoded | Use the expected single-question and multi-question filenames |
| `generate_targeted_dpo.py` cannot find its checkpoint | Default path has no `_v1` or `_v2` suffix | Pass `--model-path checkpoints/dpo_model_33M_v1.pt` |
| `test_cot.py` fails to load a checkpoint | Hardcoded `dpo_model_33M.pt` path | Update the path or copy the desired checkpoint to the expected filename |
| `ModuleNotFoundError: datasets` or `ollama` | Dependencies are not declared in the existing dependency files | Run `pip install datasets ollama` |
| Judge scripts cannot find their Ollama model | Makefile pulls `llama3.2:1b` instead of Qwen | Run `ollama pull qwen2.5:3b` |
| Error loading GPT `state_dict` | Architecture mismatch | Verify `dim`, `layers`, `heads`, `context_len`, and vocabulary size |
| DPO loss stays near `ln(2) ≈ 0.693` | Weak preference signal or optimization issue | Check learning rate, beta, gradients, preference data and frozen reference |
| Qwen judge favors one candidate position | Candidate-order bias or inconsistent judging | Use temperature `0`, randomize candidate order and manually spot-check results |
| `torch.cuda.is_available()` returns `False` | CPU PyTorch build or missing CUDA support | Install a compatible CUDA-enabled PyTorch build |
| ByteLevel characters (`Ġ`, `Ċ`) appear in generated text | Missing ByteLevel decoder | Set `tokenizer.decoder = ByteLevel()` |
| Slow initial production response | Render free-instance cold start | Allow the service to initialize and retry if necessary |
| Production model fails to load | Missing checkpoint or invalid checkpoint path | Verify `checkpoints/dpo_model_33M_v2.pt` and Git LFS files |
| `/health` reports `ok` without a loaded checkpoint | Registry contains unloaded aliases | Check for a usable, non-`None` engine before reporting readiness |

---

## Limitations

* Domain-bound to simple children's stories; no broad world knowledge.
* No held-out factual accuracy evaluation yet.
* DPO training loss is a preference signal, not a factual-accuracy score.
* Weak at multi-step arithmetic even after DPO.
* Alignment targets factual extraction and chronology rather than deeper reasoning.
* The 512-token context window truncates longer inputs.
* SFT and DPO data quality depend on a local 3B judge, which may produce incorrect or biased labels.
* Candidate-ordering bias requires further investigation.
* Earlier training checkpoints are not served separately in production.
* Only Fire Max is exposed through the production chat interface.
* Render's free instance may introduce cold-start delays.
* Much smaller than modern general-purpose LLMs; intended for learning and experimentation, not production-critical use.

---

## Roadmap

* [ ] Simplify the backend model registry and validate supported model identifiers
* [ ] Guard unloaded aliases and make `/health` check for a usable engine
* [ ] Add held-out evaluation for factual accuracy, chronology, and list extraction
* [ ] Give `train_base.py` a `--config` flag instead of a hardcoded path
* [ ] Add a `configs/dpo.yaml` for DPO hyperparameters
* [ ] Fix the default paths in `judge1.py` and `generate_targeted_dpo.py`
* [ ] Publish full DPO win-rate ablations (Base vs. SFT vs. DPO v1 vs. DPO v2)
* [ ] Add tokenizer round-trip and SFT-masking tests
* [ ] Implement KV-cache for faster generation
* [ ] Add streaming responses to the chat UI
* [ ] Evaluate Qwen 2.5 7B as an alternative local judge
* [ ] Investigate and reduce candidate-ordering bias

---

## License

MIT — see [`LICENSE`](../LICENSE).

Copyright (c) 2026 Yogesh Sikhwal.