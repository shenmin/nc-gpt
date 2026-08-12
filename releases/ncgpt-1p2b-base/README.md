# ncgpt-1p2b-base

`ncgpt-1p2b-base` is the optimizer-free release package for the 1.235B
parameter bilingual base model trained by this project. It is a raw causal
language model, not an instruction-tuned chat model.

> **Not for publication:** this directory documents a locally validated release
> candidate. `model.pt`, `tokenizer.model`, and `tokenizer.vocab` are excluded
> from the public Git repository. Neither the trained tokenizer nor model
> weights are licensed or publicly distributed. The project owner chose a
> code-only release; publishing these artifacts is not planned. See
> `../../DATA_LICENSE_AUDIT.md` for the decision record.

## Release Status

- Exported from `latest.pt` at optimizer step 500000.
- Trained on 32,768,000,000 tokens.
- Selected over the training-time `best.pt` using 1000 identical fixed
  validation windows.
- Reloaded independently on an RTX 4090 and validated with Chinese and English
  continuation generation.
- AdamW optimizer state is not included.

## Files

| File | Purpose |
| --- | --- |
| `model.pt` | Local-only bf16 model state; intentionally absent from Git |
| `config.json` | Full resolved training and model configuration |
| `tokenizer.model` | Local-only SentencePiece tokenizer; intentionally absent from Git |
| `tokenizer.vocab` | Local-only tokenizer vocabulary; intentionally absent from Git |
| `manifest.json` | Sizes, SHA-256 hashes, architecture, and source provenance |
| `validation.json` | Reload and bilingual generation acceptance report |

`model.pt` is 2,469,746,770 bytes (2.300 GiB). Its SHA-256 is:

```text
4db617c359ad345634eb5e910b4cc58397d2e5a19741041471b54e76450bcfb0
```

The file uses the PyTorch checkpoint format. Only load trusted copies and
verify the hash in `manifest.json` before use.

## Architecture

| Field | Value |
| --- | ---: |
| Parameters | 1,234,822,656 |
| Layers | 40 |
| Hidden size | 1,536 |
| Attention heads | 24 |
| Context length | 1,024 tokens |
| Vocabulary | 65,536 |
| Parameter dtype | bf16 |
| Architecture | Dense decoder-only Transformer |

## Evaluation

| Metric | Result |
| --- | ---: |
| Fixed validation loss | 3.037422 |
| Fixed validation perplexity | 20.851 |
| Held-out test loss | 3.044250 |
| Held-out test perplexity | 20.994 |

The fixed validation comparison used 1,024,000 tokens per checkpoint. The
held-out test result used another 1,024,000 tokens after checkpoint selection.
See `../../reports/pretrain_final_eval.json` for positions and per-window
losses.

## Inference

From the project root:

```powershell
.\.venv\Scripts\python scripts\sample.py `
  --checkpoint releases\ncgpt-1p2b-base\model.pt `
  --prompt "在遥远的未来，人类第一次在月球背面发现了一座城市。" `
  --max-new-tokens 160 --temperature 0.8 --top-k 200 --seed 20260813
```

The sampler automatically uses the sibling `tokenizer.model`.

Re-run release acceptance:

```powershell
.\.venv\Scripts\python scripts\validate_release.py `
  --release-dir releases\ncgpt-1p2b-base `
  --device cuda --max-new-tokens 160 --temperature 0.8 --top-k 200
```

## Acceptance Notes

Artifact validation passed: hashes matched, no optimizer key was present, all
1,234,822,656 parameters loaded strictly, and both language prompts generated
the requested 160 tokens.

The English acceptance sample remained broadly coherent. The Chinese sample
started coherently but developed strong phrase repetition. This is a known
model-quality limitation, not a packaging failure.

## Limitations

- This is a base completion model without SFT, preference tuning, or RL.
- The 1024-token context is too short for self-contained long-form planning.
- Outputs can repeat, hallucinate facts, imitate web artifacts, or switch
  domains unexpectedly.
- The model has not received a dedicated safety evaluation.
- Memorization and data-contamination audits have not yet been completed.

## Data And License

Training data was assembled from FineWeb/FineWeb-Edu variants, Chinese web
corpora, and Chinese/English Wikipedia as documented in the project README.
No model-weight license has been assigned. The repository's Apache-2.0 code
license does not apply to this candidate weight. Public redistribution and
commercial use are not authorized by this project, and publication is not
planned. See `../../DATA_LICENSE_AUDIT.md`.
