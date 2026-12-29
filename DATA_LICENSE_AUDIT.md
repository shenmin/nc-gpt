# Training Data License Audit

Document updated: 2026-12-29

This document records the release policy for nc-GPT 1 and nc-GPT 2 and
summarizes the data license review. It is not legal advice.

## Release Policy

The code-only policy covers both base models and all post-training stages.

| Material | Policy |
| --- | --- |
| Source code, configurations, tests and documentation | Published under Apache-2.0 |
| Raw or processed corpora, token arrays and data packs | Not distributed. Obtain data directly from upstream sources under their terms. |
| Trained tokenizers, checkpoints, model weights, adapters and quantized exports | Not distributed. The repository license does not cover these artifacts. |
| Generated samples, evaluation reports and release manifests | Kept local. Documentation may include aggregate metrics. |

This policy defines what nc-GPT publishes. It does not imply that all upstream
sources prohibit redistribution.

## nc-GPT 2 Post-Training Candidates

The following are **SFT candidates**, not Base training sources or a record
of completed fine-tuning:

- [Infinity-Instruct Gen](https://huggingface.co/datasets/BAAI/Infinity-Instruct):
  the data card lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  Users must personally meet the access conditions. Review attribution and
  ShareAlike separately if distribution is reconsidered; their application
  to weights is not settled by the dataset label alone.
- [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk#license):
  the publisher lists Apache-2.0 for the four selected original subsets
  (constraints, rewrite, summarize and Magpie Ultra), not the entire mix.
  Smol-Magpie-Ultra used Llama 3.1 outputs. Review the applicability of
  [Meta's terms](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE)
  before considering public model distribution.

Review the upstream terms before training. Any change to the release scope
requires explicit project approval and a fresh review of all training sources,
including base pretraining.

## nc-GPT 1 Pretraining Sources

The table summarizes the training split by source and pinned dataset revision.

| Source | Pinned Hugging Face revision | Train tokens | Share | Review status |
| --- | --- | ---: | ---: | --- |
| `opencsg/Fineweb-Edu-Chinese-V2.1` | `a5b574efa48beb3a8f6887ef0b093becf004328b` | 13,151,745,977 | 38.31% | BLOCKED: custom-license scope needs written clarification |
| `openbmb/Ultra-FineWeb` (`zh`) | `7ddd4170ce03e0afbd7d9b80d4bc0b8eebf877e4` | 5,536,084,605 | 16.13% | BLOCKED: eight-source upstream license chain |
| `HuggingFaceFW/fineweb-edu` | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | 7,631,382,351 | 22.23% | Attribution and Common Crawl terms required |
| `HuggingFaceFW/fineweb` | `9bb295ddab0e05d785b879661af7260fed5140fc` | 4,358,755,669 | 12.70% | Attribution and Common Crawl terms required |
| `wikimedia/wikipedia` (`en`) | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | 2,990,151,833 | 8.71% | CC BY-SA/GFDL attribution and legal position required |
| `wikimedia/wikipedia` (`zh`) | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | 658,690,105 | 1.92% | CC BY-SA/GFDL attribution and legal position required |
| **Total** | | **34,326,810,540** | **100.00%** | |

OpenCSG and Ultra-FineWeb together account for 54.44% of the training tokens,
so their status cannot reasonably be treated as a minor exception.

## OpenCSG Issue

The pinned dataset card declares Apache-2.0 metadata but also says that use of
the dataset requires the OpenCSG Community License. It requests email
permission for commercial use. The linked agreement is written primarily in
terms of an "OpenCSG model" and derivatives of that model, leaving an
important ambiguity for weights independently trained from the dataset.

Before considering a weight release, the project would need written
clarification of the terms for independently trained weights, including
public distribution, commercial use, hosted inference, modification,
redistribution, attribution and approval requirements.

## Ultra-FineWeb Issue

The pinned Ultra-FineWeb card licenses the project under Apache-2.0 but
explicitly instructs users to inspect every upstream dataset license. Its
Chinese split is built from IndustryCorpus2, MiChao, WuDao, SkyPile, WanJuan,
ChineseWebText, TeleChat, and CCI3.

| Upstream source named by Ultra-FineWeb | Current concern |
| --- | --- |
| IndustryCorpus2 | Apache-2.0 metadata plus gated usage conditions; retain the accepted terms and attribution |
| MiChao | A definitive license grant was not captured; written clarification is needed |
| WuDao | Distributed under a separate BAAI data agreement |
| SkyPile | Requires the custom Skywork Community License |
| WanJuan | Subset-specific terms and attribution need confirmation |
| ChineseWebText | Apache-2.0 metadata; exact source/version and attribution need confirmation |
| TeleChat | Apache-2.0 metadata coexists with a TeleChat community agreement and commercial approval process |
| CCI3 | Requires a separate dataset user agreement |

A release review would need to establish the exact versions and terms of
all eight sources and clarify how each applies to distributing weights.

An Apache-2.0 label on the aggregate dataset does not by itself erase upstream
contractual or attribution requirements. A disclaimer in the model card also
does not create missing redistribution rights.

## Criteria For Any Future Reconsideration

The current decision must remain DO NOT DISTRIBUTE unless all of the following
are completed:

1. Every direct source and every Ultra-FineWeb upstream source has an immutable
   source/version record and archived license or terms.
2. Written answers cover public weight distribution, commercial use, hosted
   inference, modification, downstream redistribution, and attribution.
3. The combined obligations are compatible with the selected model license.
4. Required notices are added to the model repository and model card.
5. A release decision is recorded and, for commercial deployment, reviewed by
   qualified counsel.

If permission is denied, contradictory, or unavailable, the conservative path
is to train a new base model from scratch using only cleared sources.
Continued pretraining on cleaner data does not remove the original training
history or resolve its license terms.

## Primary References

- [OpenCSG Fineweb-Edu-Chinese-V2.1](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1)
- [Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)
- [Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use/en)
