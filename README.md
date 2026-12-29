# nc-GPT

[中文说明](README.CN.md) · [nc-GPT 1](#nc-gpt-1) · [nc-GPT 2](#nc-gpt-2) · [Reproduce the training](#reproduce-the-training)

I built nc-GPT to train Chinese-English language models from scratch on a single GPU. I pretrained **nc-GPT 1** on an RTX 4090 with 24 GB of VRAM. For **nc-GPT 2**, I increased the parameter count from 1.235B to 2.152B and doubled the context length from 1,024 to 2,048 tokens.

I share the training code, configurations and reproduction steps here. Both generations are base models for text completion. This repository does not distribute training data, trained tokenizers or model weights.

| Specification | nc-GPT 1 | nc-GPT 2 |
| --- | ---: | ---: |
| Single-GPU configuration | [1.2B](configs/train_1p2b_4090.yaml) | [2.15B](configs/train_2p15b.yaml) |
| Parameters | 1,234,822,656 | 2,151,843,840 |
| Transformer layers | 40 | 40 |
| Hidden width / attention heads | 1,536 / 24 | 2,048 / 32 |
| Context length | 1,024 | 2,048 |
| Microbatch × accumulation steps | 1 × 64 | 4 × 8 |
| Tokens per update | 65,536 | 65,536 |
| Optimizer updates | 500,000 completed | 523,786 planned |
| Training tokens | 32,768,000,000 processed | 34,326,839,296 planned |

Both models use dense decoder-only Transformers with tied input embeddings and output weights. The trainer uses BF16, AdamW and a warmup followed by cosine learning rate decay. Gradient accumulation and activation recomputation keep memory use down.

## nc-GPT 1

I finished pretraining the first model on August 12, 2026. The RTX 4090 spent **41 days, 3 hours, 25 minutes and 41 seconds** training. Including pauses and interruptions, the run took about 42 days and 8 hours.

### Choosing the final checkpoint

During training, each validation pass sampled just 50 random batches. To compare the checkpoints fairly, I evaluated the training-time `best.pt` and the final `latest.pt` on the same 1,000 validation windows of 1,024 tokens each.

| Checkpoint | Step | Fixed-window validation loss | Validation perplexity |
| --- | ---: | ---: | ---: |
| `best.pt` | 439,000 | 3.038289 | 20.869 |
| `latest.pt` | 500,000 | **3.037422** | **20.851** |

I selected `latest.pt` on validation loss, then evaluated it once on 1,024,000 held-out test tokens. **Test loss was 3.044250 and perplexity was 20.994.** These numbers measure next-token prediction on this test set with this tokenizer, not conversational ability. [Full evaluation report](reports/pretrain_final_eval.json)

## nc-GPT 2

I reused the first model's tokenizer and data splits but initialized the second model from scratch. I kept the depth at 40 layers and the width of each attention head at 64, increasing the number of heads from 24 to 32.

Doubling the context length let me reduce the number of sequences per update from 64 to 32 while keeping the token budget per update unchanged. Dividing the 34,326,810,540 training tokens by 65,536 and rounding up gives a target of **523,786 updates**. The trainer samples random contiguous windows, so processing roughly one training set's worth of tokens does not guarantee seeing every document.

### Checking GPU memory and throughput

Pretraining is not yet complete. The table shows targets for the public configuration, not measured results for nc-GPT 2. To size a GPU for the larger model, build the standalone Colab benchmark:

```bash
python scripts/build_colab_probe.py
```

Upload the generated `build/nc-gpt2-gpu-probe.ipynb` to Colab and select a GPU with native BF16 support. The benchmark uses random weights and synthetic tokens, with no corpus download or Drive mount. After 3 warmup steps it times 12 updates and reports peak memory use and tokens per second. Enter the runtime's hourly compute unit (CU) rate to compare tokens per CU.

The benchmark excludes validation and checkpoint transfers. If memory is tight, try reducing the microbatch from 4 to 2. For local training, also increase gradient accumulation from 8 to 16 to keep tokens per update constant.

## Reproduce the training

### 1. Install and inspect

Run these commands from the repository root in a Python 3.10 virtual environment. This example uses the CUDA 12.8 build of PyTorch. Neither inspection command downloads a corpus or allocates the model weights.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python scripts/inspect_model.py --config configs/train_1p2b_4090.yaml
python scripts/inspect_model.py --config configs/train_2p15b.yaml
```

### 2. Prepare the bilingual corpus

Both models share the [corpus configuration](configs/base_corpus.yaml) and [tokenizer configuration](configs/tokenizer.yaml). The Chinese sources include OpenCSG Fineweb-Edu-Chinese V2.1 and Ultra-FineWeb. The English sources include FineWeb-Edu and FineWeb. Both languages also draw on Wikipedia. The configuration pins source revisions and extraction limits.

Read the [data license audit](DATA_LICENSE_AUDIT.md) and obtain access from the upstream providers. The commands below prepare the full corpus. To check source access first, run `python scripts/prepare_corpus.py --profile smoke` separately. Its small sample is not a substitute for the full corpus.

```bash
python scripts/prepare_corpus.py --profile full --output-dir data/corpus_full
python scripts/train_tokenizer.py --config configs/tokenizer.yaml
python scripts/pack_tokens.py --config configs/tokenizer.yaml --splits val test train
```

I trained a 65,536-entry SentencePiece BPE tokenizer on a sample of the training split. Each packed token occupies one `uint16`. The trainer reads windows on demand with `numpy.memmap`.

| Original split | Documents | Tokens |
| --- | ---: | ---: |
| Train | 33,657,468 | 34,326,810,540 |
| Validation | 135,280 | 139,033,818 |
| Test | 33,800 | 34,615,191 |
| Total | 33,826,548 | 34,500,459,549 |

Allow about 58 GB for the compressed corpus and 69 GB for the packed tokens, plus room for download caches, temporary files and checkpoints.

### 3. Choose a model and train

With the data ready, run three updates on a small model to check data loading, backpropagation and checkpointing:

```bash
python scripts/train.py --config configs/train_smoke.yaml
```

**nc-GPT 1:** The first command checks memory use with one real training batch, without writing a full-size checkpoint. Run the second command once the probe succeeds.

```bash
python scripts/train.py --config configs/train_1p2b_probe.yaml
python scripts/train.py --config configs/train_1p2b_4090.yaml
```

**nc-GPT 2:** This command starts single-GPU training. It runs independently of the Colab benchmark.

```bash
python scripts/train.py --config configs/train_2p15b.yaml
```

The configurations write to `checkpoints/ncgpt_1p2b_4090/` and `checkpoints/ncgpt_2p15b/` respectively. Rerunning the same training command resumes from that directory's `latest.pt`, restoring the model, optimizer, step and random number generator states. To start over, choose a new `train.out_dir`.

### 4. Evaluate, sample and export

This example uses nc-GPT 1. The evaluation script compares two checkpoints on fixed validation windows and tests only the winner. I used `latest.pt` for sampling and export below. Substitute the winner from your own run.

```bash
python scripts/evaluate_checkpoints.py --config configs/train_1p2b_4090.yaml --checkpoints checkpoints/ncgpt_1p2b_4090/best.pt checkpoints/ncgpt_1p2b_4090/latest.pt --output build/evaluation.json
python scripts/sample.py --checkpoint checkpoints/ncgpt_1p2b_4090/latest.pt --max-new-tokens 80
python scripts/export_release.py --checkpoint checkpoints/ncgpt_1p2b_4090/latest.pt --tokenizer data/tokenizer/nc_bpe_64k.model --tokenizer-vocab data/tokenizer/nc_bpe_64k.vocab --output-dir build/nc-gpt-1
python scripts/validate_release.py --release-dir build/nc-gpt-1 --device cuda
```

The exported `model.pt` omits AdamW state. Use it for inference or to initialize a new training run. Keep the full checkpoint to resume the original run.

For continued pretraining on your own domain text, see the [data preparation script](scripts/prepare_continued_data.py) and [nc-GPT 1 configuration](configs/train_1p2b_cpt.yaml). Point `train.init_from` at your exported weights. The [chat data audit tool](scripts/audit_chat_data.py) checks structure and potential privacy issues; it does not perform supervised fine-tuning.

## License and contributions

Code and documentation are licensed under [Apache-2.0](LICENSE). See the [data license audit](DATA_LICENSE_AUDIT.md) and the upstream providers for dataset terms.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
