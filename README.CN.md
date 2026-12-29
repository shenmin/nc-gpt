# nc-GPT

[English](README.md) · [nc-GPT 1](#nc-gpt-1) · [nc-GPT 2](#nc-gpt-2) · [复现训练](#复现训练)

**nc-GPT** 是一个基于 PyTorch 的开源项目，用于在单张显卡上从零训练中英双语 GPT 模型。仓库提供从语料清洗、分词器训练到模型预训练、评估和导出的完整代码与配置。

**nc-GPT 1** 拥有 12.35 亿个参数，已在单张显存为 24 GB 的 RTX 4090 上完成预训练。**nc-GPT 2** 将参数量增加到 21.52 亿，上下文长度翻倍，一次可以处理更长的文本。第二代尚未完成预训练，下表中的步数和训练量为目标值。

两代都是以文本续写为目标的基础模型。给定一段文字，模型根据上文预测下一个文本单元（token）。仓库不提供训练语料、训练好的分词器或模型权重。

## 两代模型对比

| 对比项 | nc-GPT 1 | nc-GPT 2 |
| --- | ---: | ---: |
| 单卡训练配置 | [1.2B](configs/train_1p2b_4090.yaml) | [2.15B](configs/train_2p15b.yaml) |
| 参数量 | 1,234,822,656 | 2,151,843,840 |
| Transformer 层数 | 40 | 40 |
| 隐藏维度 / 注意力头数 | 1,536 / 24 | 2,048 / 32 |
| 上下文长度 | 1,024 | 2,048 |
| 微批量 × 梯度累积次数 | 1 × 64 | 4 × 8 |
| 每步处理的 token 数 | 65,536 | 65,536 |
| 优化器更新步数 | 500,000（已完成） | 523,786（目标） |
| 累计训练 token 数 | 32,768,000,000（实测） | 34,326,839,296（目标） |

两代模型都采用稠密的 Transformer 解码器，输入词嵌入与输出层共享权重。训练使用 BF16 精度和 AdamW 优化器，学习率先预热，再按余弦曲线下降。

单卡训练的主要限制是显存。以第一代为例，模型每次只处理 1 条序列，累积 64 次梯度后才更新一次参数。这样，显卡无需同时容纳 64 条序列的中间计算结果。训练器还可以在反向传播时重新计算部分中间结果，用额外的计算换取更低的显存占用。

## nc-GPT 1

第一代于 2026 年 8 月 12 日完成预训练。**50 万次参数更新**共处理了 **327.68 亿个 token**，累计训练时间为 **41 天 3 小时 25 分 41 秒**。计入暂停和中断后，整个过程历时约 42 天 8 小时。

### 为什么选用最后一步的检查点？

训练期间，每次验证随机抽取 50 个批次，验证损失最低的检查点保存为 `best.pt`。由于每次抽到的文本难度不同，单次最低损失未必代表模型在相同条件下表现最好。

训练结束后，两个检查点在同一组 1,000 个验证窗口上重新评估，每个窗口包含 1,024 个 token。

| 检查点 | 步数 | 固定窗口验证损失 | 验证困惑度（PPL） |
| --- | ---: | ---: | ---: |
| `best.pt` | 439,000 | 3.038289 | 20.869 |
| `latest.pt` | 500,000 | **3.037422** | **20.851** |

`latest.pt` 的验证损失略低，因此只有它进入独立测试。测试集共评估 1,024,000 个 token，**测试损失为 3.044250，困惑度为 20.994**。[完整评估报告](reports/pretrain_final_eval.json)

困惑度反映模型预测下一个 token 时的不确定性。在分词器和测试数据相同的前提下，困惑度越低，说明模型对实际出现的文本预测得越准。它不能直接衡量模型的对话能力。

## nc-GPT 2

第二代沿用第一代的分词器和数据划分，但不继承第一代的模型权重。新模型从头训练，保持 40 层网络和每个注意力头 64 维的设计。注意力头数从 24 增至 32，隐藏维度随之从 1,536 增至 2,048。

### 为什么计划训练 523,786 步？

第二代把每条序列的长度从 1,024 扩展到 2,048 个 token，同时把每步处理的序列数从 64 条减到 32 条。两代每次更新处理的文本总量相同：

- **nc-GPT 1**：64 条序列 × 1,024 个 token = 65,536 个 token。
- **nc-GPT 2**：32 条序列 × 2,048 个 token = 65,536 个 token。

第二代的目标是处理约等于整个训练集的数据量。用训练集的 34,326,810,540 个 token 除以每步的 65,536 个 token，向上取整即为 **523,786 步**。由于训练器随机抽取连续文本片段，部分片段可能重复出现，也可能有片段未被抽到。

### 先测显存和吞吐量

第二代的参数量和上下文长度都有所增加，不能直接用第一代的训练耗时估算。无需下载语料，即可用以下命令生成独立的 Colab 测速笔记本：

```bash
python scripts/build_colab_probe.py
```

将生成的 `build/nc-gpt2-gpu-probe.ipynb` 上传到 Colab，选择支持 BF16 的 GPU。测速使用随机初始化的权重和合成数据，无需挂载 Drive。预热 3 步后，程序对接下来的 12 步计时，报告峰值显存和每秒处理的 token 数。填入当前实例的每小时费率，还可以比较不同 GPU 每消耗一个计算单元（CU）能处理多少个 token。

测速不含验证和检查点传输时间。显存不足时可先把微批量从 4 降到 2；本地训练时还需将梯度累积次数从 8 增到 16，保持每步的 token 数不变。

## 复现训练

### 1. 安装与检查

在仓库根目录使用 Python 3.10 虚拟环境。下面以 CUDA 12.8 版 PyTorch 为例。检查模型规格不需要下载语料，也不会分配完整的模型权重。

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python scripts/inspect_model.py --config configs/train_1p2b_4090.yaml
python scripts/inspect_model.py --config configs/train_2p15b.yaml
```

### 2. 准备中英文语料

两代模型共用[基础语料配置](configs/base_corpus.yaml)和[分词器配置](configs/tokenizer.yaml)。中文语料主要来自 OpenCSG Fineweb-Edu-Chinese V2.1 和 Ultra-FineWeb，英文语料主要来自 FineWeb-Edu 和 FineWeb，另有中英文维基百科。配置中固定了各来源的版本和抽取上限。

请先阅读[数据来源与许可说明](DATA_LICENSE_AUDIT.CN.md)，自行从上游获取数据。以下命令会准备完整语料。要先检查数据源是否可用，可单独运行 `python scripts/prepare_corpus.py --profile smoke`，该小样本不能替代完整语料。

```bash
python scripts/prepare_corpus.py --profile full --output-dir data/corpus_full
python scripts/train_tokenizer.py --config configs/tokenizer.yaml
python scripts/pack_tokens.py --config configs/tokenizer.yaml --splits val test train
```

分词器将文本转换成模型可以读取的数字编号。项目使用 SentencePiece BPE，从训练集抽样训练分词器，词表包含 65,536 个条目。每个编号用一个 16 位无符号整数（`uint16`）存储。训练时，`numpy.memmap` 直接从磁盘按需读取文本片段，无需把整个数据集装入内存。

| 原始数据划分 | 文档数 | token 数 |
| --- | ---: | ---: |
| 训练集 | 33,657,468 | 34,326,810,540 |
| 验证集 | 135,280 | 139,033,818 |
| 测试集 | 33,800 | 34,615,191 |
| 合计 | 33,826,548 | 34,500,459,549 |

压缩语料约 58 GB，打包后的 token 文件约 69 GB。还需为下载缓存、临时文件和检查点预留空间。

### 3. 选择模型并开始训练

数据准备完成后，先用小模型跑 3 步，检查数据读取、反向传播和保存流程：

```bash
python scripts/train.py --config configs/train_smoke.yaml
```

**nc-GPT 1**：第一条命令用真实数据做单步显存测试，不保存大模型检查点。确认显存足够后，再运行第二条命令。

```bash
python scripts/train.py --config configs/train_1p2b_probe.yaml
python scripts/train.py --config configs/train_1p2b_4090.yaml
```

**nc-GPT 2**：用以下命令启动单卡训练。它与上面的 Colab 测速是两个独立的流程。

```bash
python scripts/train.py --config configs/train_2p15b.yaml
```

两个配置分别写入 `checkpoints/ncgpt_1p2b_4090/` 和 `checkpoints/ncgpt_2p15b/`。重新运行同一条训练命令会从对应目录下的 `latest.pt` 续训，恢复模型、优化器、步数和随机数状态。要从头训练，请指定新的 `train.out_dir`。

### 4. 评估、采样与导出

以下命令以 nc-GPT 1 为例。评估脚本先在相同的验证窗口上比较两个检查点，再对验证损失较低的检查点执行测试。采样和导出示例使用 `latest.pt`，复现时请根据实际评估结果选择。

```bash
python scripts/evaluate_checkpoints.py --config configs/train_1p2b_4090.yaml --checkpoints checkpoints/ncgpt_1p2b_4090/best.pt checkpoints/ncgpt_1p2b_4090/latest.pt --output build/evaluation.json
python scripts/sample.py --checkpoint checkpoints/ncgpt_1p2b_4090/latest.pt --max-new-tokens 80
python scripts/export_release.py --checkpoint checkpoints/ncgpt_1p2b_4090/latest.pt --tokenizer data/tokenizer/nc_bpe_64k.model --tokenizer-vocab data/tokenizer/nc_bpe_64k.vocab --output-dir build/nc-gpt-1
python scripts/validate_release.py --release-dir build/nc-gpt-1 --device cuda
```

导出的 `model.pt` 不含 AdamW 状态，适合推理或初始化新一轮训练。要从中断处继续原来的训练，请保留完整检查点。

若要在自己的领域文本上继续预训练，可参考[数据准备脚本](scripts/prepare_continued_data.py)和[一代继续预训练配置](configs/train_1p2b_cpt.yaml)，把 `train.init_from` 指向自己导出的权重。[聊天记录审计工具](scripts/audit_chat_data.py)只检查数据结构和潜在隐私信息，不执行监督微调。

## 许可与贡献

代码和文档采用 [Apache-2.0](LICENSE) 许可。数据集的使用条件请参阅[数据许可审计](DATA_LICENSE_AUDIT.CN.md)和各上游来源。

[贡献指南](CONTRIBUTING.md) · [安全问题报告](SECURITY.md) · [第三方声明](THIRD_PARTY_NOTICES.md)
