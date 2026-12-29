# 训练数据许可审计

文档更新：2026-12-29

本文记录 nc-GPT 1 和 nc-GPT 2 的发布策略与数据许可审查结果，不构成法律意见。

## 发布策略

两代基础模型及所有后训练阶段均采用仅代码开源策略。

| 内容 | 发布范围 |
| --- | --- |
| 源代码、配置、测试与文档 | 采用 Apache-2.0 协议公开 |
| 原始或处理后的语料、token 数组与数据包 | 不分发。复现者须遵守上游条款，自行获取数据。 |
| 训练得到的分词器、检查点、模型权重、适配器与量化文件 | 不分发。仓库许可证不适用于这些产物。 |
| 生成样本、评估报告与发布清单 | 仅在本地保存。文档可列出汇总指标。 |

上述策略界定了 nc-GPT 的公开范围，并不表示所有上游数据源都禁止再分发。

## nc-GPT 2 后训练候选语料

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

训练前须核对上游使用条款。若要改变发布范围，须经项目明确批准，并重新审查包括基础预训练在内的所有训练来源。

## nc-GPT 1 预训练来源

下表按来源和固定的数据集版本统计训练集中的 token 数量及占比。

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

若考虑发布权重，须书面确认独立训练所得权重适用的条款，包括公开分发、商业使用、
托管推理、修改与再分发的条件，以及署名和审批要求。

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

若考虑发布权重，须逐一确认这八个来源的具体版本、许可条款及其对权重分发的要求。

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
