# nc-GPT

[English](README.md) · [nc-GPT 1](#nc-gpt-1) · [nc-GPT 2](#nc-gpt-2) · [复现训练](#复现训练)

nc-GPT 是我用单张显卡从零训练中英双语 GPT 的项目。我在一张 24 GB 的 RTX 4090 上完成了 **nc-GPT 1** 的预训练。到了 **nc-GPT 2**，我把参数量从 12.35 亿增加到 21.52 亿，上下文长度从 1,024 扩展到 2,048 个 token。

我在这里公开训练代码、配置和复现方法。两代都是用于文本续写的基础模型。仓库不提供训练语料、训练好的分词器或模型权重。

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

两代都采用稠密的解码器架构，输入词嵌入与输出层共享权重。训练器使用 BF16、AdamW 和预热后的余弦学习率衰减，通过梯度累积和激活重计算控制显存占用。

## nc-GPT 1

第一代于 2026 年 8 月 12 日完成预训练。单张 RTX 4090 累计训练 **41 天 3 小时 25 分 41 秒**。算上暂停和中断，从首次启动到完成共用了约 42 天 8 小时。

### 如何选择最终检查点

训练时每轮验证只随机抽取 50 个批次。为了公平比较，我把训练时保存的 `best.pt` 和最后一步的 `latest.pt` 放在相同的 1,000 个验证窗口上重新评估。每个窗口长 1,024 个 token。

| 检查点 | 步数 | 固定验证 loss | 验证困惑度（PPL） |
| --- | ---: | ---: | ---: |
| `best.pt` | 439,000 | 3.038289 | 20.869 |
| `latest.pt` | 500,000 | **3.037422** | **20.851** |

我根据验证结果选择了 `latest.pt`，再用独立测试集的 1,024,000 个 token 评估一次。**测试 loss 为 3.044250，PPL 为 20.994。** 这是模型在这套分词器和测试语料上预测下一个 token 的表现，不能用来衡量对话能力。[查看完整评估报告](reports/pretrain_final_eval.json)

## nc-GPT 2

我沿用第一代的分词器和数据划分，从随机初始化的权重开始训练第二代。我保留了 40 层网络和每个注意力头 64 维的设计，把注意力头数从 24 增加到 32。

上下文长度翻倍后，每步使用的序列数从 64 条减到 32 条，因此两代每步处理的 token 数相同。二代的目标步数按训练集规模计算：`34,326,810,540 ÷ 65,536` 向上取整为 **523,786 步**。训练时随机抽取连续窗口，读入的 token 总数接近一遍训练集，并不保证每篇文档都读过一次。

### 先测显存和吞吐量

二代尚未完成预训练。上表列的是公开训练配置的目标，第一代的显存占用、耗时和评估结果不能直接套用。要判断一张 GPU 是否合适，可以先生成独立的 Colab 测速笔记本：

```bash
python scripts/build_colab_probe.py
```

将生成的 `build/nc-gpt2-gpu-probe.ipynb` 上传到 Colab，选择支持 BF16 的 GPU。测速使用随机权重和合成数据，无需下载语料或挂载 Drive。预热 3 步后计时 12 步，报告峰值显存和每秒处理的 token 数。填写当前实例的每小时计算单元（CU）消耗后，还可以比较每个 CU 处理的 token 数。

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

两代共用 [基础语料配置](configs/base_corpus.yaml) 和 [分词器配置](configs/tokenizer.yaml)。中文来源包括 OpenCSG Fineweb-Edu-Chinese V2.1 和 Ultra-FineWeb，英文来源包括 FineWeb-Edu 和 FineWeb，另有中英文维基百科。配置中固定了各来源的版本和抽取上限。

请先阅读[数据来源与许可说明](DATA_LICENSE_AUDIT.CN.md)，自行从上游获取数据。以下命令会准备完整语料。要先检查数据源是否可用，可单独运行 `python scripts/prepare_corpus.py --profile smoke`，该小样本不能替代完整语料。

```bash
python scripts/prepare_corpus.py --profile full --output-dir data/corpus_full
python scripts/train_tokenizer.py --config configs/tokenizer.yaml
python scripts/pack_tokens.py --config configs/tokenizer.yaml --splits val test train
```

我从训练集抽样训练了词表大小为 65,536 的 SentencePiece BPE 分词器。打包后，每个 token 用一个 `uint16` 存储，训练时通过 `numpy.memmap` 按需读取。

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

以 nc-GPT 1 为例。评估脚本先比较两个检查点的固定验证 loss，再对选中的检查点做测试。以下采样和导出命令沿用我这次选出的 `latest.pt`；复现时请按自己的评估结果选择。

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
