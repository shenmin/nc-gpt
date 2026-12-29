# 训练数据许可审计

最后更新：2026-12-22

本文记录 `ncgpt-1p2b-base` 训练数据的发布审计和 nc-GPT 2 的发布策略。它是工程合规记录，不是法律意见。

## 当前发布决定

| 产物 | 决定 | 原因 |
| --- | --- | --- |
| 源代码和文档 | 可以发布 | 与模型权重分离，使用 Apache-2.0 |
| 原始或处理后的训练语料 | 不得分发 | 本项目没有取得上游数据的再分发权 |
| 训练得到的 tokenizer 文件 | 不分发 | tokenizer 使用待审计语料训练 |
| token 数组和训练 checkpoint | 不分发 | 它们由待审计语料直接生成 |
| 基础模型权重 | 不分发 | 项目所有者决定仅开源代码 |

当前没有为 tokenizer 或模型权重指定许可证。根目录 `LICENSE` 仅适用于本项目
源代码和文档，不适用于这些产物。

2026-08-12，项目所有者决定不申请上游授权，也不分发 tokenizer、checkpoint 或
模型权重。下方联系模板仅作为审计记录保留，只有未来重新考虑该决定时才会使用；
当前仅代码开源不需要联系这些机构。

## nc-GPT 2 发布策略

2026-12-22，项目所有者决定将仅代码开源策略延续到 nc-GPT 2 Base 和所有后训练分支。
仅经审查的项目代码、配置和复现文档可作为公开候选。数据集只提供上游链接，复现者自行
取得访问权限。项目不提供语料镜像，不分发处理后的数据包、训练所得分词器、检查点、
权重、适配器或量化文件。这是项目的发布选择，并不表示上游一律禁止再分发。

以下是 **SFT 候选语料**，不是 Base 预训练来源，也不表示已用于微调：

- [Infinity-Instruct Gen](https://huggingface.co/datasets/BAAI/Infinity-Instruct)：
  数据卡标注 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.zh-hans)，
  访问条件由使用者本人确认。若重新考虑分发，需单独审查署名和相同方式共享义务，
  不能仅凭数据集的许可标签认定权重适用何种许可。
- [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk#license)：
  发布方为所选四个自建子集（约束遵循、改写、摘要和 Magpie Ultra）标注 Apache-2.0，
  不代表整套混合数据均采用该许可。Smol-Magpie-Ultra 使用了 Llama 3.1 的输出；
  若考虑发布模型，还需核对 [Meta 条款](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE)
  是否适用。

训练前仍需审核上游使用条件。若要改变发布范围，须由项目所有者明确批准，并重新审查
包含 Base 在内的完整训练来源。下文的直接训练来源清单仅涉及第一代。

## 直接训练来源

下列统计来自 `data/tokens_full/manifest.json`。生成数据不会进入 Git，但审计数据保留
在本文中。

| 来源 | 固定的 Hugging Face revision | 训练 tokens | 占比 | 审计状态 |
| --- | --- | ---: | ---: | --- |
| `opencsg/Fineweb-Edu-Chinese-V2.1` | `a5b574efa48beb3a8f6887ef0b093becf004328b` | 13,151,745,977 | 38.31% | 阻塞：需要书面澄清自定义许可范围 |
| `openbmb/Ultra-FineWeb` (`zh`) | `7ddd4170ce03e0afbd7d9b80d4bc0b8eebf877e4` | 5,536,084,605 | 16.13% | 阻塞：需要核对八个上游来源 |
| `HuggingFaceFW/fineweb-edu` | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | 7,631,382,351 | 22.23% | 需要归属说明并遵循 Common Crawl 条款 |
| `HuggingFaceFW/fineweb` | `9bb295ddab0e05d785b879661af7260fed5140fc` | 4,358,755,669 | 12.70% | 需要归属说明并遵循 Common Crawl 条款 |
| `wikimedia/wikipedia` (`en`) | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | 2,990,151,833 | 8.71% | 需要 CC BY-SA/GFDL 归属和法律判断 |
| `wikimedia/wikipedia` (`zh`) | `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` | 658,690,105 | 1.92% | 需要 CC BY-SA/GFDL 归属和法律判断 |
| **合计** | | **34,326,810,540** | **100.00%** | |

OpenCSG 与 Ultra-FineWeb 合计占训练 tokens 的 54.44%，不能按次要例外处理。

## OpenCSG 问题

固定版本的数据集卡 metadata 标注 Apache-2.0，但正文又要求使用者遵循 OpenCSG
社区许可证，并要求商业使用发送邮件获得许可。它链接的协议主要围绕“OpenCSG 模型”
及其衍生品编写，没有清楚说明从该数据集独立训练、且没有使用 OpenCSG 模型权重的模型
应如何处理。

未来如重新考虑发布，则需要向 `lorraineg@opencsg.com` 取得书面答复，明确以下问题：

1. OpenCSG 社区许可证是否适用于使用该数据集、但完全从零训练的模型权重？
2. 是否允许在 Hugging Face 等平台公开分发这些权重供非商业使用？
3. 项目维护者和下游用户是否可以进行商业使用、本地部署、托管推理和 API 服务？
4. 下游用户是否可以修改并再次分发权重，应采用什么模型许可证？
5. 必须提供哪些归属、协议副本、用途限制、登记或审批？

### OpenCSG 邮件模板

```text
主题：关于 Fineweb-Edu-Chinese-V2.1 训练权重公开发布许可的书面确认

OpenCSG 团队您好：

我是个人开放研究项目 nc_gpt 的维护者。我从零训练了一个 dense 1.235B 参数的基础
语言模型，训练语料包含 opencsg/Fineweb-Edu-Chinese-V2.1，使用的 revision 为
a5b574efa48beb3a8f6887ef0b093becf004328b。该来源贡献 13,151,745,977 个训练
tokens，占 38.31%。训练没有使用 OpenCSG 模型权重进行初始化或蒸馏。

我计划在 Hugging Face 公开模型权重，源代码则单独使用 Apache-2.0 发布。请书面确认：

1. 是否允许公开分发这一独立训练的模型权重；
2. 我与下游用户是否可以进行非商业和商业使用、托管推理及 API 服务；
3. 是否允许下游修改并再次分发权重；
4. 必须采用的模型许可证、归属文字、协议副本、登记和审批流程。

在上述问题明确前，我不会公开模型权重。谢谢。
```

## Ultra-FineWeb 问题

固定版本的 Ultra-FineWeb 数据集卡以 Apache-2.0 发布项目，但明确要求使用者逐一核对
上游数据集许可。其中文部分来自 IndustryCorpus2、MiChao、WuDao、SkyPile、WanJuan、
ChineseWebText、TeleChat 和 CCI3。

| Ultra-FineWeb 列出的上游来源 | 当前问题 |
| --- | --- |
| IndustryCorpus2 | Apache-2.0 metadata 之外还有 gated 使用条件，需要留存所接受条款和归属 |
| MiChao | 尚未取得明确、可留档的许可授权，需要书面确认 |
| WuDao | 受单独的 BAAI 数据使用协议约束 |
| SkyPile | 要求遵循自定义 Skywork Community License |
| WanJuan | 需要确认具体子集、归属和子集条款 |
| ChineseWebText | metadata 为 Apache-2.0，仍需确认确切版本与归属 |
| TeleChat | Apache-2.0 metadata 与 TeleChat 社区协议、商业审批流程并存 |
| CCI3 | 要求遵循单独的数据集用户协议 |

未来如重新考虑发布，还应在
[Ultra-FineWeb Hugging Face Community](https://huggingface.co/datasets/openbmb/Ultra-FineWeb/discussions)
发起公开问题，要求 OpenBMB 提供逐来源许可矩阵和权重发布解释。

```text
主题：关于使用 Ultra-FineWeb-zh 训练的模型权重公开发布之许可链确认

我们使用 Ultra-FineWeb-zh revision
7ddd4170ce03e0afbd7d9b80d4bc0b8eebf877e4，从零训练了一个独立的 1.235B
基础模型。该数据贡献 5,536,084,605 个训练 tokens，占 16.13%。

数据集卡要求逐一核对 IndustryCorpus2、MiChao、WuDao、SkyPile、WanJuan、
ChineseWebText、TeleChat 和 CCI3 的许可。请问 OpenBMB 能否提供这些上游来源的确切
版本、逐来源许可/条款矩阵，并书面确认独立训练的权重是否可以：

- 公开分发；
- 商业使用及通过 API 提供服务；
- 由下游用户修改并再次分发；
- 使用标准模型许可证发布，如可以，应使用哪一种。

也请列出所有必须附带的归属、协议和用途限制。
```

聚合数据集的 Apache-2.0 标签不会自动消除上游合同或归属义务；在模型卡里加入免责
声明也不能补足原本不存在的分发权利。

## 未来重新考虑的前提

除非全部满足以下条件，否则当前“不分发”决定不应改变：

1. 每个直接来源及 Ultra-FineWeb 的每个上游来源都有不可变的版本记录，并归档许可或条款。
2. 书面答复覆盖公开分发、商业使用、托管推理、修改、下游再分发和归属。
3. 所有义务与最终选择的模型许可证兼容。
4. 模型仓库和模型卡包含全部必要协议、归属及限制。
5. 形成书面发布决定；涉及商业部署时，由合格律师复核。

如果许可被拒绝、互相冲突或始终无法确认，保守方案是排除这些来源并从零训练新的基础
模型。继续用干净数据做预训练不能抹除原模型的训练历史，也不能解决原许可问题。

## 主要来源

- [OpenCSG Fineweb-Edu-Chinese-V2.1](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V2.1)
- [Ultra-FineWeb](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)
- [Wikimedia 使用条款](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use/zh)
