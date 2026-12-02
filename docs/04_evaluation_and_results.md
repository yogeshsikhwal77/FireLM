# Part 4 — Evaluation & Results

_Part of the full documentation for [FireLM](https://github.com/yogeshsikhwal77/FireLM). See also: [Part 1 — Architecture & Pipeline](01_architecture_and_pipeline.md) · [Part 2 — Training Guide](02_training_guide.md) · [Part 3 — Serving & Reference](03_serving_and_reference.md)._

This document describes the evaluation methodology, comparative checkpoint performance, category-wise results, inference measurements, and experimental limitations of FireLM v1.0.0.

The evaluation compares four successive training checkpoints of the same 30.6M-parameter language model.

All reported comparative results are taken from the published benchmark artifacts.

## Contents

* [Evaluation Overview](#evaluation-overview)
* [Research Questions](#research-questions)
* [Model Checkpoints](#model-checkpoints)
* [Evaluation Dataset](#evaluation-dataset)
* [Experimental Configuration](#experimental-configuration)
* [Evaluation Pipeline](#evaluation-pipeline)
* [Evaluation Metrics](#evaluation-metrics)
* [Training Results](#training-results)
* [Comparative Benchmark Results](#comparative-benchmark-results)
* [Category-wise Evaluation](#category-wise-evaluation)
* [Inference Performance](#inference-performance)
* [Experimental Findings](#experimental-findings)
* [Reproducing the Evaluation](#reproducing-the-evaluation)
* [Evaluation Artifacts](#evaluation-artifacts)
* [Limitations and Threats to Validity](#limitations-and-threats-to-validity)
* [Future Evaluation Work](#future-evaluation-work)
* [Conclusion](#conclusion)

---

## Evaluation Overview

FireLM implements a complete language-model training and alignment pipeline consisting of:

1. Base language-model pre-training
2. Supervised fine-tuning
3. Baseline Direct Preference Optimization
4. Targeted Direct Preference Optimization

The evaluation investigates how these successive training stages affect story-grounded question-answering performance.

| Metric | Value |
| :--- | :--- |
| Model architecture | Decoder-only Transformer |
| Parameters per checkpoint | 30,565,376 |
| Evaluated checkpoints | 4 |
| Evaluation questions | 100 |
| Question categories | 5 |
| Total generated predictions | 400 |
| Primary metrics | Exact Match and Token F1 |
| Additional measurements | Generation latency and token count |
| Recorded evaluation device | CUDA |
| Decoding strategy | Greedy |

The evaluation does not attempt to establish competitiveness with modern general-purpose language models.

Its purpose is to measure the effect of different training stages within the FireLM experimental pipeline.

---

## Research Questions

The evaluation investigates the following questions:

### RQ1 — Effect of Supervised Fine-Tuning

Does supervised fine-tuning improve story-grounded question answering compared with the pretrained base model?

### RQ2 — Effect of Baseline DPO

Does preference optimization using locally generated preference labels improve performance beyond supervised fine-tuning?

### RQ3 — Effect of Targeted DPO

Does targeted preference optimization improve chronological reasoning and multi-item extraction?

### RQ4 — Generation Behavior

How do successive training stages affect generated answer length and observed inference latency?

The experiments are intended as an internal comparative study rather than a comprehensive evaluation of general language-model capability.

---

## Model Checkpoints

All four checkpoints share the same architecture and parameter count.

| Checkpoint | Filename | Training objective |
| :--- | :--- | :--- |
| Base | `base_model_33M.pt` | Causal next-token prediction |
| SFT | `sft_model_33M.pt` | Answer-only supervised fine-tuning |
| DPO v1 | `dpo_model_33M_v1.pt` | Baseline preference optimization |
| DPO v2 | `dpo_model_33M_v2.pt` | Targeted preference optimization |

The DPO v2 checkpoint is deployed as **Fire Max**.

### Shared Architecture

| Hyperparameter | Value |
| :--- | ---: |
| Parameters | 30,565,376 |
| Transformer layers | 8 |
| Attention heads | 8 |
| Hidden dimension | 512 |
| MLP intermediate dimension | 2,048 |
| Context window | 512 |
| Vocabulary size | 10,000 |
| Weight tying | Enabled |

The parameter count was recorded independently for each checkpoint during comparative evaluation.

The `33M` suffix is a historical filename convention.

---

## Evaluation Dataset

The comparative evaluation uses a custom story-grounded question-answering dataset containing 100 samples.

Dataset location:

```text
evaluation/heldout_qa.json
```

The dataset consists of newly authored short stories and corresponding questions with reference answers.

### Category Distribution

| Category | Questions | Percentage |
| :--- | ---: | ---: |
| Factual extraction | 25 | 25% |
| Chronological ordering | 25 | 25% |
| Multi-item extraction | 25 | 25% |
| Causal reasoning | 15 | 15% |
| Location and time | 10 | 10% |
| **Total** | **100** | **100%** |

### Category Definitions

#### Factual Extraction

Measures whether the model can identify explicitly stated facts, objects, characters, or attributes from the story.

#### Chronological Ordering

Measures whether the model can identify events occurring before or after other events.

#### Multi-item Extraction

Measures whether the model can retrieve multiple requested entities or facts from the same story.

#### Causal Reasoning

Measures whether the model can identify explicitly stated reasons or causal relationships.

#### Location and Time

Measures whether the model can recover location and temporal information from the story.

### Sample Structure

Each evaluation item contains a story, question, reference answers, category, and identifying metadata where provided.

Illustrative example:

```json
{
  "category": "location_time",
  "story": "Tim lost his red ball in the garden. He found it under the oak tree.",
  "question": "Where did Tim find his ball?",
  "answers": [
    "Under the oak tree"
  ]
}
```

This example illustrates the evaluation format rather than claiming to reproduce a specific benchmark sample.

Multiple acceptable reference answers can be supplied for the same question.

### Dataset Fingerprint

The benchmark records a SHA-256 fingerprint of the evaluation dataset.

Recorded fingerprint:

```text
a82fdbcffc7005b27fced6f4f47b2c0a816e2226a4229d54e278f1e2d4d600d5
```

The fingerprint allows users to identify the exact dataset bytes used for the recorded comparative benchmark.

It does not establish dataset quality or absence of training-data contamination.

---

## Experimental Configuration

All four checkpoints are evaluated using identical questions, reference answers, tokenizer, and generation settings.

| Setting | Value |
| :--- | :--- |
| Evaluation samples | 100 |
| Checkpoints | 4 |
| Total predictions | 400 |
| Decoding method | Greedy |
| Temperature | 0.0 |
| Maximum generated tokens | 50 |
| Dynamic answer-prefix priming | Disabled |
| Production minimum-token heuristics | Disabled |
| Recorded inference device | CUDA |
| Recorded PyTorch version | `2.5.1+cu121` |
| Parameters per checkpoint | 30,565,376 |

The benchmark loads one checkpoint at a time.

Before evaluating each checkpoint, the inference engine performs a short warmup generation.

The generation function uses the shared story-question prompt format:

```text
<|story|> {story} <|question|> {question} <|answer|>
```

Generation terminates when the end-of-sequence token is produced or the generation limit is reached.

Greedy decoding is used to avoid sampling-temperature differences between checkpoints.

The benchmark uses the raw `StoryQAInference.generate()` implementation rather than the production application's guided decoding pipeline.

---

## Evaluation Pipeline

```mermaid
flowchart TD
    A[100-question Evaluation Dataset] --> B[Shared Prompt Construction]

    B --> C1[Base Checkpoint]
    B --> C2[SFT Checkpoint]
    B --> C3[DPO v1 Checkpoint]
    B --> C4[DPO v2 Checkpoint]

    C1 --> D[Greedy Generation]
    C2 --> D
    C3 --> D
    C4 --> D

    D --> E[400 Generated Predictions]

    E --> F[Prediction Normalization]
    F --> G[Exact Match and Token F1]

    G --> H[Aggregate Metrics]
    G --> I[Category-wise Metrics]

    E --> J[Latency and Token Statistics]

    H --> K[results.json]
    I --> K
    J --> K
```

The benchmark implementation is located at:

```text
evaluation/benchmark.py
```

The resulting JSON artifact records aggregate results and prediction-level information.

---

## Evaluation Metrics

### Exact Match

Exact Match measures whether the normalized prediction exactly matches at least one normalized reference answer.

$$
EM_i =
\begin{cases}
1, & \text{if prediction matches a reference} \\
0, & \text{otherwise}
\end{cases}
$$

Overall Exact Match is calculated as:

$$
EM =
\frac{1}{N}
\sum_{i=1}^{N} EM_i
\times 100
$$

Where $N$ is the number of evaluation questions.

### Token F1

Token F1 measures lexical overlap between the generated answer and a reference answer.

Precision:

$$
P =
\frac{\text{Number of overlapping tokens}}
{\text{Number of predicted tokens}}
$$

Recall:

$$
R =
\frac{\text{Number of overlapping tokens}}
{\text{Number of reference tokens}}
$$

F1:

$$
F1 =
\frac{2PR}{P+R}
$$

For evaluation items with multiple reference answers, the maximum F1 score across the available references is retained.

The benchmark uses token counts rather than treating repeated tokens as unique set members.

Overall Token F1 is the mean sample-level F1 multiplied by 100.

### Text Normalization

Before scoring, the benchmark:

1. Converts text to lowercase.
2. Replaces punctuation and other non-word characters with spaces.
3. Removes the English articles `a`, `an`, and `the`.
4. Normalizes whitespace.

The resulting strings are used for Exact Match and whitespace-delimited token overlap.

The term Token F1 refers to these normalized text tokens rather than the model's BPE token IDs.

### Interpretation

Exact Match is stricter than Token F1.

A partially correct answer may receive a nonzero F1 score without receiving an Exact Match.

Neither metric guarantees semantic correctness.

A factually incorrect response can receive partial lexical-overlap credit, while a correct paraphrase may receive a low score.

The current benchmark does not use an LLM judge or human semantic grading for evaluation.

### Mean Generation Latency

Mean generation latency is calculated as:

$$
T_{mean} =
\frac{1}{N}
\sum_{i=1}^{N} T_i
$$

Where $T_i$ is the measured generation duration for question $i$.

CUDA synchronization is used before and after the timed generation loop when running on GPU.

The recorded timing measures model generation rather than complete HTTP request latency.

### Mean Generated Tokens

The inference engine records the number of generated model tokens for each question.

The generated-token count includes the EOS token when produced.

Mean generated tokens provides an indication of response length and generation behavior across checkpoints.

---

## Training Results

The following measurements are from the recorded FireLM training run.

### Base Pre-training

| Metric | Value |
| :--- | :--- |
| Raw corpus size | ~276 MB |
| Encoded corpus | 67,610,221 tokens |
| Training steps | 7,424 |
| Epochs | 4 |
| Training duration | 71.4 minutes |
| Final logged training loss | 1.3449 |
| Best validation loss | 1.4520 |

![Base Pre-training Loss](../assets/base-training-loss.png)

The available chart covers recorded measurements from steps 7,050 to 7,423 rather than the full training history.

### Supervised Fine-Tuning

| Metric | Value |
| :--- | :--- |
| Synthetic Q&A dataset | 2,458 pairs |
| Epochs | 2 |
| Learning rate | 1.5e-4 |
| Epoch 1 validation loss | 1.1364 |
| Epoch 2 validation loss | 1.0540 |

![SFT Validation Loss](../assets/sft-validation-loss.png)

SFT validation loss is computed over the answer-token prediction objective.

It is not directly comparable with base pre-training validation loss.

### Direct Preference Optimization

| Metric | DPO v1 | DPO v2 |
| :--- | ---: | ---: |
| Preference pairs | 292 | 198 |
| Epochs | 1 | 1 |
| Learning rate | 2e-6 | 1e-6 |
| Beta | 0.1 | 0.08 |
| Initial logged loss | 0.6931 | 0.6931 |
| Final logged loss | 0.6926 | 0.6668 |

#### Baseline DPO

![Baseline DPO Loss](../assets/dpo-v1-loss.png)

#### Targeted DPO

![Targeted DPO Loss](../assets/dpo-v2-loss.png)

The targeted DPO stage recorded a larger reduction in its own training objective.

However, the stages differ in preference datasets, reference checkpoints, and hyperparameters.

DPO training loss alone cannot establish factual accuracy or hallucination reduction.

---

## Comparative Benchmark Results

### Overall Checkpoint Comparison

| Checkpoint | Exact Match | Token F1 | Mean latency |
| :--- | ---: | ---: | ---: |
| Base | 0.00% | 5.05% | 172.21 ms |
| SFT | 22.00% | **38.51%** | 15.67 ms |
| DPO v1 | 22.00% | **38.51%** | 15.21 ms |
| DPO v2 — Fire Max | 22.00% | 38.08% | 14.90 ms |

![Checkpoint Comparison](../assets/checkpoint-comparison.png)

### Stage-by-stage Changes

| Transition | Exact Match change | Token F1 change |
| :--- | ---: | ---: |
| Base → SFT | +22.00 pp | +33.46 pp |
| SFT → DPO v1 | 0.00 pp | 0.00 pp |
| DPO v1 → DPO v2 | 0.00 pp | -0.43 pp |
| Base → Fire Max | +22.00 pp | +33.03 pp |

_pp = percentage points._

### Interpretation

Supervised fine-tuning produced the largest observed improvement in question-answering performance.

Baseline DPO did not change the aggregate Exact Match or Token F1 scores at the reported precision.

Targeted DPO maintained the same Exact Match but slightly reduced overall Token F1.

The final Fire Max checkpoint achieved:

* 22.00% Exact Match
* 38.08% Token F1
* 33.03 percentage-point Token F1 improvement over the base checkpoint

However, Fire Max did not outperform SFT in overall benchmark accuracy.

SFT and DPO v1 achieved the highest recorded overall Token F1.

Fire Max is deployed because it represents the final experimental alignment stage, not because it demonstrated superior overall benchmark accuracy.

---

## Category-wise Evaluation

### Exact Match

| Category | Base | SFT | DPO v1 | DPO v2 |
| :--- | ---: | ---: | ---: | ---: |
| Factual | 0.00% | 48.00% | 48.00% | 48.00% |
| Chronology | 0.00% | 8.00% | 8.00% | 8.00% |
| Multi-item | 0.00% | 8.00% | 8.00% | 8.00% |
| Causal | 0.00% | 13.33% | 13.33% | 13.33% |
| Location and time | 0.00% | 40.00% | 40.00% | 40.00% |
| **Overall** | **0.00%** | **22.00%** | **22.00%** | **22.00%** |

### Token F1

| Category | Base | SFT | DPO v1 | DPO v2 |
| :--- | ---: | ---: | ---: | ---: |
| Factual | 2.34% | 48.00% | 48.00% | 48.00% |
| Chronology | 8.59% | 34.59% | 34.59% | **36.19%** |
| Multi-item | 6.00% | **40.00%** | **40.00%** | 36.67% |
| Causal | 5.48% | 25.74% | 25.74% | 25.74% |
| Location and time | 0.00% | 40.00% | 40.00% | 40.00% |
| **Overall** | **5.05%** | **38.51%** | **38.51%** | **38.08%** |

![Category-wise Evaluation](../assets/category-comparison.png)

### Targeted DPO Analysis

| Category | DPO v1 F1 | DPO v2 F1 | Change |
| :--- | ---: | ---: | ---: |
| Factual | 48.00% | 48.00% | 0.00 pp |
| Chronology | 34.59% | 36.19% | +1.60 pp |
| Multi-item | 40.00% | 36.67% | -3.33 pp |
| Causal | 25.74% | 25.74% | 0.00 pp |
| Location and time | 40.00% | 40.00% | 0.00 pp |
| **Overall** | **38.51%** | **38.08%** | **-0.43 pp** |

Targeted DPO produced a small improvement in chronological answer overlap.

However, multi-item extraction performance declined.

The changes have not been established as statistically significant.

The current evaluation therefore provides limited evidence of category-specific behavioral changes but does not establish a general improvement in reasoning ability.

---

## Inference Performance

### Recorded Generation Measurements

| Checkpoint | Mean generated tokens | Mean CUDA generation latency |
| :--- | ---: | ---: |
| Base | 50.00 | 172.21 ms |
| SFT | 4.38 | 15.67 ms |
| DPO v1 | 4.32 | 15.21 ms |
| DPO v2 | 4.23 | 14.90 ms |

![Inference Latency](../assets/inference-latency.png)

### Base Model Behavior

The base model reached the maximum generation length on every evaluation question.

It frequently continued the story rather than producing a direct question-answering response.

This is consistent with its next-token prediction training objective and lack of instruction fine-tuning.

### SFT Model Behavior

Supervised fine-tuning substantially reduced the mean generated answer length.

The model became more likely to produce short answers followed by an end-of-sequence token.

### Fire Max Behavior

The final checkpoint recorded a mean generation latency of 14.90 ms on the recorded CUDA benchmark.

Compared with the base checkpoint:

$$
\frac{172.21}{14.90} \approx 11.56
$$

The final checkpoint had approximately 11.6 times lower mean generation duration under the evaluated configuration.

This result is primarily associated with shorter generated responses rather than a change in architecture or parameter count.

The experiment does not establish an 11.6 times improvement in per-token inference throughput.

### Production Latency

The published latency measurements were recorded on CUDA.

The deployed application runs on CPU and uses additional generation heuristics.

Production latency can differ due to:

* CPU execution
* Hosting resource constraints
* Concurrent requests
* Input sequence length
* Generation length
* Network latency
* Cold-start behavior
* Answer-prefix priming

The CUDA benchmark results should not be presented as measured production API latency.

---

## Experimental Findings

### RQ1 — Effect of Supervised Fine-Tuning

SFT improved Exact Match from 0.00% to 22.00% and Token F1 from 5.05% to 38.51%.

The largest observed improvement occurred during supervised fine-tuning.

This indicates that instruction adaptation was important for converting the pretrained language model into a story-grounded question-answering model.

The comparison includes both improved answer extraction and improved adherence to the expected response format.

### RQ2 — Effect of Baseline DPO

Baseline DPO produced no observed aggregate improvement over SFT under the current benchmark configuration.

Possible explanations include:

* Limited preference-dataset size
* Weak or noisy preference signals
* Candidate-ordering bias
* Conservative optimization settings
* Limited benchmark sensitivity to behavioral changes

These explanations are hypotheses rather than experimentally established causes.

### RQ3 — Effect of Targeted DPO

Targeted DPO increased chronology Token F1 from 34.59% to 36.19%.

However, multi-item Token F1 declined from 40.00% to 36.67%.

Overall Token F1 decreased by 0.43 percentage points.

The current results do not establish improved overall factual correctness after targeted preference optimization.

### RQ4 — Generation Behavior

The base checkpoint generated substantially longer responses than the aligned checkpoints.

SFT and preference alignment produced shorter answers and lower observed generation duration.

Since the model architecture remained unchanged, the latency difference should primarily be interpreted in the context of generation length.

### Summary of Findings

| Research question | Observed outcome |
| :--- | :--- |
| Does SFT improve task performance? | Yes, on the current benchmark |
| Does baseline DPO improve overall scores? | No observed improvement |
| Does targeted DPO improve chronology F1? | Small observed improvement |
| Does targeted DPO improve overall performance? | No |
| Do aligned checkpoints generate shorter answers? | Yes |
| Does the benchmark establish hallucination reduction? | No |
| Does the benchmark establish general-purpose LLM capability? | No |

---

## Reproducing the Evaluation

### Step 1 — Clone the Repository

```bash
git lfs install
git clone https://github.com/yogeshsikhwal77/FireLM.git
cd FireLM
git checkout v1.0.0
git lfs pull
```

### Step 2 — Set Up the Environment

```bash
python -m venv .venv
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

For a compatible CUDA environment matching the recorded benchmark:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

Install the remaining dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

Verify the installed PyTorch version and CUDA availability:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

CPU evaluation is also supported, but its generation-latency measurements will differ from the published CUDA results.

### Step 3 — Verify the Checkpoints

The following files must contain the actual model weights rather than Git LFS pointers:

```text
checkpoints/base_model_33M.pt
checkpoints/sft_model_33M.pt
checkpoints/dpo_model_33M_v1.pt
checkpoints/dpo_model_33M_v2.pt
```

The benchmark performs an initial file-existence and minimum-size check.

The inference engine subsequently loads each checkpoint and its stored model configuration.

Only load checkpoints obtained from trusted sources.

### Step 4 — Run a Smoke Test

```bash
python evaluation/benchmark.py --limit 5
```

Output:

```text
evaluation/results_smoke.json
```

The smoke test evaluates the first five dataset samples across all four checkpoints.

It verifies basic checkpoint loading, generation, and scoring behavior.

It should not be used to draw general conclusions about model accuracy.

### Step 5 — Run the Full Benchmark

```bash
python evaluation/benchmark.py
```

Alternatively:

```bash
make benchmark
```

Output:

```text
evaluation/results.json
```

> **Note:** A complete benchmark run writes to `evaluation/results.json`. Back up the original published artifact if it must be preserved separately.

### Expected Output Format

```text
Checkpoint | Exact match (%) | Token F1 (%) | Mean latency (ms)
Base       |            0.00 |         5.05 |            172.21
SFT        |           22.00 |        38.51 |             15.67
DPO v1     |           22.00 |        38.51 |             15.21
DPO v2     |           22.00 |        38.08 |             14.90
```

The table above reproduces the recorded benchmark results.

Exact reproduction is not guaranteed across different PyTorch versions, hardware configurations, or runtime environments.

Latency measurements are particularly hardware-dependent.

---

## Evaluation Artifacts

| Artifact | Description |
| :--- | :--- |
| [Evaluation Dataset](../evaluation/heldout_qa.json) | Custom 100-question story-grounded dataset |
| [Benchmark Implementation](../evaluation/benchmark.py) | Comparative checkpoint evaluation script |
| [Benchmark Results](../evaluation/results.json) | Aggregate metrics, category results, and all 400 predictions |
| [Base Training Loss](../assets/base-training-loss.png) | Available base pre-training loss measurements |
| [SFT Validation Loss](../assets/sft-validation-loss.png) | Recorded SFT validation losses |
| [Baseline DPO Loss](../assets/dpo-v1-loss.png) | Baseline preference optimization measurements |
| [Targeted DPO Loss](../assets/dpo-v2-loss.png) | Targeted preference optimization measurements |
| [Checkpoint Comparison](../assets/checkpoint-comparison.png) | Overall Exact Match and Token F1 comparison |
| [Category Comparison](../assets/category-comparison.png) | Category-wise Token F1 results |
| [Inference Latency](../assets/inference-latency.png) | Mean generation-latency comparison |

### Recorded Result Metadata

The full benchmark artifact records:

* Evaluation dataset SHA-256 fingerprint
* Evaluation sample count
* Generation temperature
* Maximum generated tokens
* Prefix-priming configuration
* PyTorch version
* Checkpoint filenames
* Inference device
* Model parameter counts
* Overall evaluation metrics
* Category-wise metrics
* Individual predictions
* Reference answers
* Prediction-level Exact Match and Token F1
* Generated-token counts
* Generation latency

Prediction-level artifacts are retained to support independent inspection and error analysis.

---

## Limitations and Threats to Validity

### Evaluation Dataset Size

The benchmark contains only 100 questions.

This limits the strength of conclusions, particularly when interpreting small category-level differences.

### Dataset Diversity

The evaluation focuses on simple story-grounded questions.

Some samples are partly template-based.

Performance on this dataset should not be generalized to unrelated domains or general-purpose assistant tasks.

### Training-Data Contamination

The evaluation dataset is maintained separately from the training-data pipeline.

However, exact and near-duplicate overlap with all pre-training and synthetic training datasets has not been independently verified.

The current results should not be described as a fully contamination-verified benchmark.

### Semantic Correctness

Exact Match and Token F1 measure normalized text overlap.

They do not independently establish factual correctness, semantic equivalence, or reasoning quality.

Human-verified semantic evaluation remains future work.

### Baseline Comparability

The base checkpoint is not instruction-tuned.

Its poor question-answering results reflect both task-adaptation limitations and difficulty producing the expected answer format.

The comparison does not establish equivalent differences in general language-model quality.

### Preference-Data Quality

The baseline and targeted preference datasets are relatively small.

Qwen-generated labels may contain inaccuracies or positional bias.

Targeted preference construction also uses string mismatch as a failure-selection criterion, which can incorrectly reject semantically valid answers.

### DPO Experimental Controls

The two DPO stages differ in:

* Preference datasets
* Reference checkpoints
* Learning rates
* Beta values

The evaluation does not isolate the independent effect of each variable.

Controlled ablation studies are required for stronger causal conclusions.

### Statistical Reliability

The benchmark records a single greedy-decoding evaluation run.

Repeated training runs, confidence intervals, and statistical significance tests have not been performed.

Small observed changes should not be interpreted as statistically established improvements.

### Deployment Differences

The production application uses CPU inference and guided decoding.

The comparative benchmark uses unprimed generation and was recorded on CUDA.

The effects of production decoding heuristics have not been measured independently.

### Reproducibility

The benchmark dataset, checkpoints, tokenizer, evaluation script, and results are available in the repository.

However, the original generated training datasets and complete training logs are not included.

The repository supports reproduction of the evaluation procedure, but exact reproduction of the complete original training run is not guaranteed.

---

## Future Evaluation Work

* [ ] Expand the benchmark with more diverse story-grounded questions.
* [ ] Add separate development and final test datasets.
* [ ] Verify exact and near-duplicate overlap with training data.
* [ ] Add story-level separation during supervised fine-tuning.
* [ ] Introduce human-verified semantic answer evaluation.
* [ ] Evaluate LLM-based semantic judging against human judgments.
* [ ] Add explicit unanswerable-question evaluation.
* [ ] Evaluate hallucination and unsupported-answer rates.
* [ ] Investigate candidate-ordering bias in preference labels.
* [ ] Conduct controlled preference-optimization ablations.
* [ ] Report statistical uncertainty and confidence intervals.
* [ ] Evaluate production answer-prefix priming.
* [ ] Benchmark production CPU latency.
* [ ] Measure per-token generation throughput.
* [ ] Add external baseline comparisons.
* [ ] Evaluate larger model configurations.

---

## Conclusion

FireLM v1.0.0 demonstrates the complete lifecycle of a small language model, including tokenizer training, base pre-training, supervised fine-tuning, preference alignment, comparative evaluation, and deployment.

The evaluation shows that supervised fine-tuning produced the largest improvement in story-grounded question answering.

The final Fire Max checkpoint achieved 22.00% Exact Match and 38.08% Token F1 on the custom 100-question benchmark, compared with 0.00% Exact Match and 5.05% Token F1 for the pretrained base checkpoint.

Baseline DPO did not improve the recorded aggregate metrics beyond SFT.

Targeted DPO produced a small improvement in chronology Token F1 but reduced multi-item extraction performance and did not improve overall benchmark accuracy.

These results highlight the importance of evaluating alignment methods through task-level metrics rather than relying exclusively on training-loss reductions.

FireLM is intended as a transparent, reproducible experimental language-model engineering project, with both successful outcomes and current limitations documented for future development.

---

## References and Resources

* [FireLM Repository](https://github.com/yogeshsikhwal77/FireLM)
* [FireLM v1.0.0 Release](https://github.com/yogeshsikhwal77/FireLM/releases/tag/v1.0.0)
* [Live Demo](https://firelm.onrender.com/)
* [Interactive Architecture Walkthrough](https://yogeshsikhwal77.github.io/FireLM/model.html)
* [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
* [TinyStories-Instruct](https://huggingface.co/datasets/roneneldan/TinyStories-Instruct)
* [Direct Preference Optimization — Rafailov et al.](https://arxiv.org/abs/2305.18290)
* [Attention Is All You Need — Vaswani et al.](https://arxiv.org/abs/1706.03762)

---

## License

MIT — see [`LICENSE`](../LICENSE).

Copyright (c) 2026 Yogesh Sikhwal.