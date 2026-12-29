# nc-GPT

[中文说明](README.CN.md) · [nc-GPT 1](#nc-gpt-1) · [nc-GPT 2](#nc-gpt-2) · [Reproduce the training](#reproduce-the-training)

**nc-GPT** is an open-source PyTorch project for training Chinese-English GPT models from scratch on a single GPU. It includes code and configurations for cleaning text, training a tokenizer, pretraining a model, evaluating checkpoints and exporting weights.

**nc-GPT 1** has 1.235 billion parameters and completed pretraining on a single RTX 4090 with 24 GB of VRAM. **nc-GPT 2** increases the parameter count to 2.152 billion and doubles the context length to handle longer passages. Pretraining is not yet complete for nc-GPT 2, so its update and token counts below are targets.

Both generations are base models for text completion. Given a passage, the model predicts the next unit of text, called a token. This repository does not distribute training data, trained tokenizers or model weights.

## Model comparison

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

Both models use dense decoder-only Transformers. The input embeddings and output layer share weights. Training uses BF16 precision and the AdamW optimizer, with a learning rate warmup followed by cosine decay.

GPU memory limits how many sequences a model can process at once. For example, nc-GPT 1 processes one sequence at a time and accumulates gradients across 64 sequences before updating its weights. This avoids storing intermediate results for all 64 sequences at once. The trainer can also recompute some of those results during backpropagation, trading extra computation for lower memory use.

## nc-GPT 1

Pretraining finished on August 12, 2026. The run processed **32.768 billion tokens** over **500,000 optimizer updates**. Active training took **41 days, 3 hours, 25 minutes and 41 seconds**. Including pauses and interruptions, the run lasted about 42 days and 8 hours.

### Why use the final checkpoint?

During training, each validation pass sampled 50 random batches. The trainer saved the checkpoint with the lowest observed loss as `best.pt`. Some batches are easier to predict than others, so the lowest loss recorded during training does not always identify the better model.

The final evaluation compared both checkpoints on the same 1,000 validation windows, each containing 1,024 tokens.

| Checkpoint | Step | Fixed-window validation loss | Validation perplexity |
| --- | ---: | ---: | ---: |
| `best.pt` | 439,000 | 3.038289 | 20.869 |
| `latest.pt` | 500,000 | **3.037422** | **20.851** |

`latest.pt` had slightly lower validation loss, so only that checkpoint was evaluated on the held-out test set. Across 1,024,000 test tokens, **loss was 3.044250 and perplexity was 20.994**. [Full evaluation report](reports/pretrain_final_eval.json)

Perplexity measures the model's uncertainty about the next token. With the same tokenizer and test data, lower perplexity means the model assigns higher probability to the text that actually appears. It does not directly measure conversational ability.

## nc-GPT 2

nc-GPT 2 reuses the tokenizer and data splits from nc-GPT 1 but starts with randomly initialized weights. Both models have 40 layers and 64 dimensions per attention head. Increasing the head count from 24 to 32 brings the hidden width from 1,536 to 2,048.

### Why 523,786 updates?

The second generation doubles the sequence length and halves the number of sequences per update. The two models therefore process the same number of tokens per update:

- **nc-GPT 1**: 64 sequences × 1,024 tokens = 65,536 tokens.
- **nc-GPT 2**: 32 sequences × 2,048 tokens = 65,536 tokens.

The target for nc-GPT 2 is to process about as many tokens as the training set contains. Dividing 34,326,810,540 tokens by 65,536 tokens per update and rounding up gives **523,786 updates**. The trainer samples contiguous passages at random, so some passages may appear more than once and others not at all.

### Checking GPU memory and throughput

The larger model and longer context make the first generation's training time a poor guide to the second. To estimate throughput on a particular GPU before downloading the corpus, build the standalone Colab benchmark:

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

A tokenizer turns text into a sequence of numeric IDs. The SentencePiece BPE tokenizer has a vocabulary of 65,536 entries and was trained on a sample of the training split. Each ID fits in a 16-bit unsigned integer (`uint16`). The trainer uses `numpy.memmap` to read passages from disk on demand without loading the entire dataset into memory.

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

This example uses nc-GPT 1. The evaluation script compares both checkpoints on identical validation windows and tests only the one with lower validation loss. The sampling and export commands use `latest.pt`. Substitute the checkpoint selected in your own evaluation.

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
