<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
    <img alt="nc-GPT" src="assets/logo-light.svg" width="360" />
  </picture>

  <p><strong>Single-GPU Bilingual (ZH / EN) GPT Pretraining from Scratch in PyTorch</strong><br />
  <sub>Clean, transparent, end-to-end pretraining code — from raw web corpora to billion-parameter base models</sub></p>

  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20(Code%20Only)-2563EB?style=flat" alt="License: Apache-2.0 (Code Only)" /></a>
    <a href="https://github.com/shenmin/nc-gpt/actions/workflows/ci.yml"><img src="https://github.com/shenmin/nc-gpt/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/PyTorch-2.11%2B%20BF16-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch 2.11+ BF16" />
    <a href="DATA_LICENSE_AUDIT.md"><img src="https://img.shields.io/badge/Release-Code--Only%20Policy-0EA5E9?style=flat" alt="Code-Only Release Policy" /></a>
  </p>

  <p>
    <a href="README.CN.md"><strong>中文说明</strong></a> ·
    <a href="#highlights">Highlights</a> ·
    <a href="#model-generations">Model Generations</a> ·
    <a href="#nc-gpt-1--rtx-4090">nc-GPT 1</a> ·
    <a href="#nc-gpt-2--colab-g4">nc-GPT 2</a> ·
    <a href="#bilingual-corpus--tokenizer">Corpus</a> ·
    <a href="#quick-start">Quick Start</a> ·
    <a href="#license--data-policy">License</a>
  </p>
</div>

---

**nc-GPT** is an open-source PyTorch project for training Chinese-English GPT base language models **from scratch on a single GPU**. Rather than hiding details behind heavy training frameworks or distributed clusters, the codebase keeps every stage readable and inspectable: streaming corpus curation, 64K SentencePiece BPE tokenizer training, `uint16` memory-mapped token packing, BF16 pretraining, fixed-window statistical evaluation, text generation, and optimizer-free weight export.

- **nc-GPT 1 (1.235B parameters)** completed full base pretraining locally on a single **NVIDIA GeForce RTX 4090 (24 GB VRAM)**, processing **32.768 billion tokens** over **500,000 optimizer updates**.
- **nc-GPT 2 (2.152B parameters)** scales hidden width and doubles context length to **2,048 tokens**, and is currently pretraining from scratch on a single **Google Colab G4 GPU (NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB VRAM)** toward **523,786 updates** (~34.33 billion tokens).

> [!IMPORTANT]
> **Code-Only Open-Source Release**
> Both generations are base text-completion models that predict the next token in a passage—not instruction-tuned chat assistants. This repository distributes **source code, configurations, tests, and documentation only** under Apache-2.0. It does **not** distribute raw or processed corpora, trained tokenizers, checkpoints, or model weights. Reproducers obtain upstream datasets directly under their original terms; see the [Data License Audit](DATA_LICENSE_AUDIT.md) for the full compliance record.

---

## Highlights

- **Minimal, Readable Architecture:** A clean dense decoder-only Transformer inspired by [nanoGPT](https://github.com/karpathy/nanoGPT), using Pre-LN blocks, bias-free linear/normalization layers, tied token embeddings and output head, and PyTorch's native `F.scaled_dot_product_attention` causal kernel.
- **Single-GPU Memory Discipline:** Native BF16 parameters and autocast, Fused AdamW, gradient accumulation, and optional activation checkpointing allow a 1.235B model to train reliably within 24 GB VRAM and scale smoothly to 2.152B on higher-memory GPUs.
- **Memory-Mapped Streaming Data Pipeline:** Public Hugging Face datasets are streamed, cleaned, deduplicated, provenance-tagged, encoded with a 65,536-entry bilingual SentencePiece BPE tokenizer, and stored as flat `uint16` arrays read on demand via `numpy.memmap`.
- **Verified Resume & Fair Evaluation:** Training checkpoints capture Python, NumPy, PyTorch, and CUDA RNG states alongside model and AdamW states. Final checkpoint selection compares candidates on identical fixed validation windows before touching the held-out test split once.

```mermaid
flowchart LR
    A["Public HF Datasets<br/>6 Bilingual Sources"] --> B["prepare_corpus.py<br/>Clean · Dedup · Split"]
    B --> C["train_tokenizer.py<br/>64K SentencePiece BPE"]
    C --> D["pack_tokens.py<br/>uint16 memmap (.bin)"]
    D --> E["train.py<br/>Single-GPU BF16 Training"]
    E --> F["evaluate_checkpoints.py<br/>Fixed-Window Val & Test"]
    F --> G["export_release.py<br/>Optimizer-Free Weights"]
```

---

## Model Generations

Both generations share the same bilingual corpus splits, 64K tokenizer design, and per-update token budget (`65,536` tokens/update), while scaling capacity and context length across hardware tiers.

| Specification | nc-GPT 1 | nc-GPT 2 |
| --- | ---: | ---: |
| **Status** | Completed (Aug 2026) | Pretraining in progress |
| **Training Hardware** | Single **NVIDIA RTX 4090** (24 GB) | Single **Colab G4 · RTX PRO 6000 Blackwell** (96 GB) |
| **Parameters** | `1,234,822,656` (1.235B) | `2,151,843,840` (2.152B) |
| **Transformer Layers** | `40` | `40` |
| **Hidden Width / Heads** | `1,536` / `24` (head dim 64) | `2,048` / `32` (head dim 64) |
| **Context Length** | `1,024` tokens | `2,048` tokens (2×) |
| **Vocabulary Size** | `65,536` (`uint16`) | `65,536` (`uint16`) |
| **Microbatch × Grad Accum** | `1 × 64` (64 seqs / step) | `4 × 8` (32 seqs / step) |
| **Tokens per Update** | `65,536` | `65,536` |
| **Activation Checkpointing** | Enabled | Enabled in config; disabled on 96 GB G4 |
| **Precision / Optimizer** | BF16 · Fused AdamW | BF16 · Fused AdamW |
| **LR Schedule (Cosine)** | `1.5e-4 → 1.5e-5` (warmup `2,000`) | `1.5e-4 → 1.5e-5` (warmup `100`) |
| **Optimizer Updates** | `500,000` completed | `523,786` target |
| **Training Tokens** | `32,768,000,000` processed | `34,326,839,296` target |
| **Single-GPU Config** | [`train_1p2b_4090.yaml`](configs/train_1p2b_4090.yaml) | [`train_2p15b.yaml`](configs/train_2p15b.yaml) |

> [!TIP]
> **How does a billion-parameter model fit on a single GPU?**
> Training memory is dominated by weights, gradients, optimizer states, and intermediate activations. **Gradient accumulation** breaks one 65,536-token update into smaller microbatches (for example, `1 × 64` on a 24 GB RTX 4090, or `4 × 8` on a 96 GB Colab G4) so the GPU never holds all sequences in memory simultaneously. **Activation checkpointing** goes one step further when memory is tight, discarding intermediate layer activations during the forward pass and recomputing them during backpropagation.

---

## nc-GPT 1 — RTX 4090

nc-GPT 1 finished pretraining locally on a single **24 GB NVIDIA GeForce RTX 4090** on **August 12, 2026**, processing **32.768 billion tokens** across **500,000 updates**. Active GPU training took **41 days, 3 hours, 25 minutes, and 41 seconds** (~42 days and 8 hours wall-clock including pauses and resumes).

### Fixed-Window Evaluation: Why `latest.pt` Won Over `best.pt`

During training, periodic validation sampled 50 random batches and saved the lowest-loss snapshot as `best.pt`. Because random text windows vary in difficulty, an unusually low online validation score does not guarantee a stronger model overall.

After training completed, both `best.pt` (step 439,000) and `latest.pt` (step 500,000) were scored on the **exact same 1,000 fixed validation windows** (`1,024` tokens each = `1,024,000` tokens). Only the validation winner proceeded to an independent 1,000-window held-out test split (`1,024,000` tokens):

| Checkpoint | Step | Fixed Val Loss | Val Perplexity (PPL) | Held-Out Test Loss / PPL |
| --- | ---: | ---: | ---: | --- |
| `best.pt` | 439,000 | 3.038289 | 20.869 | — |
| **`latest.pt` (selected)** | **500,000** | **3.037422** | **20.851** | **`3.044250` / `20.994`** |

- **What is perplexity (PPL)?** Think of perplexity as the model's average "branching uncertainty" when predicting the next token. Given the same tokenizer and evaluation text, lower perplexity means the model assigns higher probability to what actually comes next—though base perplexity does not directly measure chat or instruction-following quality.
- **Full report & local export notes:** See [`reports/pretrain_final_eval.json`](reports/pretrain_final_eval.json) and [`releases/ncgpt-1p2b-base/README.md`](releases/ncgpt-1p2b-base/README.md).

---

## nc-GPT 2 — Colab G4

nc-GPT 2 starts from fresh random weights while reusing the 64K bilingual tokenizer and corpus splits. Keeping 40 layers and 64 dimensions per attention head, it widens the network from 24 to **32 heads** (`1,536 → 2,048` hidden width) and doubles the context window from `1,024` to **`2,048` tokens**—allowing the model to track longer passages in one pass.

Pretraining runs on a single **Google Colab G4** GPU (**NVIDIA RTX PRO 6000 Blackwell Server Edition**, 96 GB VRAM, native BF16). The larger VRAM accommodates `4 × 8` microbatching at 2,048 context while keeping the exact same `65,536` tokens per optimizer update (`32 sequences × 2,048 tokens`). Note that the standalone [`configs/train_2p15b.yaml`](configs/train_2p15b.yaml) keeps `gradient_checkpointing: true` by default as a conservative setting for lower-VRAM GPUs, whereas the actual Colab G4 pretraining disables activation recomputation on the 96 GB card for higher throughput.

### Why 523,786 Updates?

The training target matches roughly one pass worth of tokens across the `34,326,810,540`-token training split:

$$\lceil 34{,}326{,}810{,}540 \div 65{,}536 \rceil = 523{,}786 \text{ updates} \quad (\approx 34.33\text{B tokens})$$

Because the `memmap` loader draws random contiguous passages, some passages may be sampled more than once and others skipped—so this is a token-budget target rather than an exact deduplicated single epoch.

### Standalone Colab GPU Throughput Probe

Before downloading a large corpus or committing to a cloud GPU, you can benchmark nc-GPT 2's exact 2.152B architecture on any BF16-capable GPU using synthetic tokens (no corpus download, Drive mount, or credentials required):

```bash
python scripts/build_colab_probe.py
```

Upload the generated `build/nc-gpt2-gpu-probe.ipynb` to Google Colab, choose a GPU with native BF16 support, and run all cells. After 3 warm-up steps it times 12 full optimizer updates and reports peak VRAM allocation and `tokens_per_second`. Enter the runtime's hourly compute unit (`CU_PER_HOUR`) rate to compare `tokens_per_cu` across cards.

> If VRAM is tight on smaller GPUs, lower `MICRO_BATCH` from `4` to `2` (or `1`). For local training in `configs/train_2p15b.yaml`, scale `gradient_accumulation_steps` proportionally (`8 → 16 → 32`) to preserve `65,536` tokens per update.

---

## Bilingual Corpus & Tokenizer

Both models share [`configs/base_corpus.yaml`](configs/base_corpus.yaml) and [`configs/tokenizer.yaml`](configs/tokenizer.yaml), pinning immutable Hugging Face revisions and recording source provenance for every document.

| Source | Hugging Face Dataset | Language | Train Token Share |
| --- | --- | :---: | ---: |
| `fineweb_edu_chinese_v21` | `opencsg/Fineweb-Edu-Chinese-V2.1` | Chinese | 38.31% |
| `ultra_fineweb_zh` | `openbmb/Ultra-FineWeb` (`zh`) | Chinese | 16.13% |
| `fineweb_edu_en` | `HuggingFaceFW/fineweb-edu` (`int_score >= 3`) | English | 22.23% |
| `fineweb_en` | `HuggingFaceFW/fineweb` (`sample-10BT`) | English | 12.70% |
| `wikipedia_en` | `wikimedia/wikipedia` (`20231101.en`) | English | 8.71% |
| `wikipedia_zh` | `wikimedia/wikipedia` (`20231101.zh`) | Chinese | 1.92% |

A **SentencePiece BPE** tokenizer with a **65,536-token** vocabulary (`<|endoftext|>` separator, byte fallback enabled) converts text into numeric IDs packed as flat 16-bit unsigned integers (`uint16`). During training, `numpy.memmap` slices passages directly from disk without loading the 69 GB dataset into RAM.

| Split | Documents | Tokens | Packed Size (`uint16`) |
| --- | ---: | ---: | ---: |
| `train` | 33,657,468 | 34,326,810,540 | 68.65 GB |
| `val` | 135,280 | 139,033,818 | 278 MB |
| `test` | 33,800 | 34,615,191 | 69 MB |
| **Total** | **33,826,548** | **34,500,459,549** | **69.00 GB** |

---

## Quick Start

### 1. Install & Inspect Models

Use a Python `3.10+` virtual environment from the repository root (example uses CUDA 12.8 PyTorch). Neither inspection command downloads datasets or allocates model weights:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

python scripts/inspect_model.py --config configs/train_1p2b_4090.yaml
python scripts/inspect_model.py --config configs/train_2p15b.yaml
```

### 2. Prepare Corpus, Tokenizer & Token Arrays

Review the [Data License Audit](DATA_LICENSE_AUDIT.md) and satisfy upstream access terms first. To verify source connectivity before running the full pipeline, test with `python scripts/prepare_corpus.py --profile smoke`.

```bash
python scripts/prepare_corpus.py --profile full --output-dir data/corpus_full
python scripts/train_tokenizer.py --config configs/tokenizer.yaml
python scripts/pack_tokens.py --config configs/tokenizer.yaml --splits val test train
```

> Plan for ~58 GB for the compressed `.jsonl.zst` corpus and ~69 GB for packed `uint16` tokens, plus headroom for Hugging Face download caches (`.hf_cache/`) and checkpoints.

### 3. Train on a Single GPU

First run a 3-step tiny smoke test to verify data loading, backpropagation, and checkpoint saving:

```bash
python scripts/train.py --config configs/train_smoke.yaml
```

**nc-GPT 1 (1.235B, RTX 4090 24 GB):** Run the one-step memory probe (writes no large checkpoint), then start full pretraining:

```bash
python scripts/train.py --config configs/train_1p2b_probe.yaml
python scripts/train.py --config configs/train_1p2b_4090.yaml
```

**nc-GPT 2 (2.152B, single high-VRAM GPU):**

```bash
python scripts/train.py --config configs/train_2p15b.yaml
```

Checkpoints are written to `checkpoints/ncgpt_1p2b_4090/` and `checkpoints/ncgpt_2p15b/`. Re-running the same command automatically resumes from `latest.pt`, restoring model, AdamW, step, and RNG states. Change `train.out_dir` to start a fresh run.

### 4. Evaluate, Sample & Export

Example using nc-GPT 1 checkpoints (substitute your selected checkpoint from evaluation):

```bash
# Compare best.pt vs latest.pt on identical fixed validation windows, then test the winner
python scripts/evaluate_checkpoints.py \
  --config configs/train_1p2b_4090.yaml \
  --checkpoints checkpoints/ncgpt_1p2b_4090/best.pt checkpoints/ncgpt_1p2b_4090/latest.pt \
  --output build/evaluation.json

# Generate text continuation from a checkpoint
python scripts/sample.py --checkpoint checkpoints/ncgpt_1p2b_4090/latest.pt --max-new-tokens 80

# Export optimizer-free weights (~67% smaller) and run reload/generation validation
python scripts/export_release.py \
  --checkpoint checkpoints/ncgpt_1p2b_4090/latest.pt \
  --tokenizer data/tokenizer/nc_bpe_64k.model \
  --tokenizer-vocab data/tokenizer/nc_bpe_64k.vocab \
  --output-dir build/nc-gpt-1

python scripts/validate_release.py --release-dir build/nc-gpt-1 --device cuda
```

### 5. Domain Continued Pretraining & Chat Audit Utilities

- **Continued Pretraining (CPT):** Prepare your own domain text with [`scripts/prepare_continued_data.py`](scripts/prepare_continued_data.py) and adapt [`configs/train_1p2b_cpt.yaml`](configs/train_1p2b_cpt.yaml) by pointing `train.init_from` at your exported optimizer-free `model.pt` (model structure is strictly verified and AdamW is reset).
- **Chat Schema & PII Audit:** [`scripts/audit_chat_data.py`](scripts/audit_chat_data.py) audits JSONL chat structure and flags potential PII without copying message text (audit utility only; no SFT loop is included).

---

## Repository Structure

```text
assets/                  # Adaptive light/dark SVG project logos
configs/                 # Corpus, tokenizer, 1.2B (4090), 2.15B, CPT, probe & smoke YAML configs
ncgpt/                   # Core PyTorch library (model, memmap data, tokenizer, utils, private_data, chat_audit)
notebooks/               # Standalone Colab GPU throughput probe template
releases/                # Local release metadata & validation schema (weights excluded from Git)
reports/                 # Fixed-window evaluation report for nc-GPT 1
scripts/                 # CLI tools for data prep, tokenization, training, evaluation, sampling & export
tests/                   # Automated unit tests for model, data, training schedule & GPU probe
```

### Running Tests

```bash
python -m compileall -q ncgpt scripts tests
python -m unittest discover -s tests -v
```

---

## License & Data Policy

- **Code & Documentation License:** Licensed under the **[Apache License 2.0](LICENSE)**. See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution (model and training conventions are inspired by Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT), MIT License).
- **Data & Weights Exclusion:** Apache-2.0 applies **only** to repository code and documentation. It grants no rights to upstream datasets, derived corpora, trained tokenizers, checkpoints, or model weights. Review [DATA_LICENSE_AUDIT.md](DATA_LICENSE_AUDIT.md) before training or redistributing derived artifacts.

<div align="center">
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="CODE_OF_CONDUCT.md">Code of Conduct</a> ·
  <a href="SECURITY.md">Security</a> ·
  <a href="DATA_LICENSE_AUDIT.md">Data License Audit</a> ·
  <a href="THIRD_PARTY_NOTICES.md">Third-Party Notices</a>
</div>
