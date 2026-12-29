# Training Data License Audit

Last updated: 2026-12-22

This document covers the `ncgpt-1p2b-base` data review and the nc-GPT 2
release policy. It is an engineering compliance record, not legal advice.

## Current Release Decision

| Artifact | Decision | Reason |
| --- | --- | --- |
| Source code and documentation | GO | Released separately under Apache-2.0 |
| Raw or processed training corpus | DO NOT DISTRIBUTE | Upstream data rights are not transferred by this repository |
| Trained tokenizer artifacts | DO NOT DISTRIBUTE | The tokenizer was fitted on the reviewed corpus |
| Token arrays and training checkpoints | DO NOT DISTRIBUTE | They are generated from the reviewed corpus |
| Base-model weights | DO NOT DISTRIBUTE | The project owner chose a code-only release |

No tokenizer or model-weight license has been assigned. The source-code
license in `LICENSE` does not apply to either artifact.

On 2026-08-12, the project owner decided not to pursue upstream permissions
and not to distribute the tokenizer, checkpoints, or weights. The contact
templates below are retained only as an audit trail in case that decision is
revisited. No outreach is required for the current code-only release.

## nc-GPT 2 Release Policy

On 2026-12-22 the owner extended the code-only policy to nc-GPT 2 Base and
all post-training branches. Only reviewed project code, configuration and
reproduction documentation are candidates for publication. Link to upstream
datasets; each reproducer obtains access independently. Do not mirror data,
redistribute processed packs or release trained tokenizers, checkpoints,
weights, adapters or quantized files. This is a project decision, not a
blanket restriction imposed by the dataset authors.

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

Review upstream conditions before training. Any change to the release scope
requires explicit owner approval and a fresh review of the complete training
history, including Base. The source inventory below covers the first generation.

## Direct Training Sources

The counts below come from `data/tokens_full/manifest.json`. Generated data is
excluded from Git, but the figures are retained here for review.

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

Written confirmation from `lorraineg@opencsg.com` would be required before any
future reconsideration. It would need to answer all of the following:

1. Does the OpenCSG Community License apply to independently trained model
   weights that used this dataset but did not initialize from an OpenCSG model?
2. May those weights be distributed publicly on Hugging Face and similar
   services for non-commercial use?
3. May the project and downstream recipients use the weights commercially,
   including local products, hosted inference, and APIs?
4. May downstream users redistribute modified weights, and under which model
   license?
5. Which attribution, license copy, usage restrictions, registration, or
   approval steps are mandatory?

### OpenCSG Email Template

```text
Subject: Written permission clarification for publishing weights trained on Fineweb-Edu-Chinese-V2.1

Hello OpenCSG team,

I maintain nc_gpt, a personal open research project. I trained a dense 1.235B
parameter base language model from scratch. Its corpus included
opencsg/Fineweb-Edu-Chinese-V2.1 at revision
a5b574efa48beb3a8f6887ef0b093becf004328b. This source contributed
13,151,745,977 training tokens (38.31%). No OpenCSG model weights were used for
initialization or distillation.

I would like to publish the trained weights on Hugging Face, with source code
published separately under Apache-2.0. Please confirm in writing:

1. whether public redistribution of these independently trained weights is
   permitted;
2. whether non-commercial and commercial use, hosted inference, and APIs are
   permitted for me and downstream recipients;
3. whether modified-weight redistribution is permitted;
4. the required model license, notices, attribution, registration, and any
   approval process.

The weights will not be published until this is clarified. Thank you.
```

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

Any future reconsideration would also require an issue in the
[Ultra-FineWeb Hugging Face community](https://huggingface.co/datasets/openbmb/Ultra-FineWeb/discussions)
and request a source-by-source license matrix plus a release interpretation.

```text
Subject: License-chain clarification for publicly releasing weights trained on Ultra-FineWeb-zh

We trained an independent 1.235B base model from scratch using
Ultra-FineWeb-zh revision 7ddd4170ce03e0afbd7d9b80d4bc0b8eebf877e4.
It contributed 5,536,084,605 training tokens (16.13%).

The dataset card asks users to check the licenses of IndustryCorpus2, MiChao,
WuDao, SkyPile, WanJuan, ChineseWebText, TeleChat, and CCI3 individually.
Could OpenBMB provide the exact upstream versions, a license/terms matrix, and
written clarification on whether independently trained weights may be:

- publicly redistributed;
- used commercially and served through an API;
- modified and redistributed by downstream users;
- licensed under a standard model license, and if so, which one?

Please also identify all required notices, attribution, and use restrictions.
```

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
