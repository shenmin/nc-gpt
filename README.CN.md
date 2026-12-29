<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
    <img alt="nc-GPT" src="assets/logo-light.svg" width="360" />
  </picture>

  <p><strong>基于 PyTorch 的单卡中英双语 GPT 从零预训练项目</strong><br />
  <sub>清晰、透明、端到端的预训练工程 —— 从公开网络语料到十亿级参数基础模型</sub></p>

  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0%20(Code%20Only)-2563EB?style=flat" alt="License: Apache-2.0 (Code Only)" /></a>
    <a href="https://github.com/shenmin/nc-gpt/actions/workflows/ci.yml"><img src="https://github.com/shenmin/nc-gpt/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/PyTorch-2.11%2B%20BF16-EE4C2C?style=flat&logo=pytorch&logoColor=white" alt="PyTorch 2.11+ BF16" />
    <a href="DATA_LICENSE_AUDIT.CN.md"><img src="https://img.shields.io/badge/Release-Code--Only%20Policy-0EA5E9?style=flat" alt="仅代码开源策略" /></a>
  </p>

  <p>
    <a href="README.md"><strong>English</strong></a> ·
    <a href="#项目亮点">项目亮点</a> ·
    <a href="#两代模型对比">两代模型</a> ·
    <a href="#nc-gpt-1rtx-4090">nc-GPT 1</a> ·
    <a href="#nc-gpt-2colab-g4">nc-GPT 2</a> ·
    <a href="#双语语料与分词器">语料与分词</a> ·
    <a href="#快速复现">快速复现</a> ·
    <a href="#许可证与数据合规">许可证</a>
  </p>
</div>

---

**nc-GPT** 是一个基于 PyTorch 的开源项目，专注于在**单张显卡**上从零训练中英双语 GPT 基础语言模型。项目不依赖多机集群或厚重的第三方训练框架，保持每一环节的代码清晰可读：从流式语料清洗去重、64K SentencePiece BPE 分词器训练、`uint16` 内存映射打包，到 BF16 混合精度预训练、固定窗口统计评估、文本采样和去优化器权重导出。

- **nc-GPT 1（12.35 亿参数）** 已在本地单张 **NVIDIA GeForce RTX 4090（24 GB 显存）** 上完成基础预训练，累计完成 **500,000 步**参数更新，处理 **327.68 亿个 token**。
- **nc-GPT 2（21.52 亿参数）** 拓宽隐藏维度并将上下文长度翻倍至 **2,048 tokens**，正在单张 **Google Colab G4（NVIDIA RTX PRO 6000 Blackwell Server Edition，96 GB 显存）** 上从零预训练，目标 **523,786 步**（约 343.27 亿个 token）。

> [!IMPORTANT]
> **仅代码开源策略**
> 两代模型都是以“预测下一个 token”为目标的基础续写模型，而非经过指令微调的对话助手。本仓库仅依据 Apache-2.0 协议开源**源代码、配置文件、测试与文档**，**不分发**原始或处理后的语料、训练好的分词器、检查点或模型权重。复现者需直接从上游数据源按各自条款获取语料，完整合规记录请参阅[数据许可审计](DATA_LICENSE_AUDIT.CN.md)。

---

## 项目亮点

- **精简可读的模型实现：** 受 [nanoGPT](https://github.com/karpathy/nanoGPT) 启发的稠密 decoder-only Transformer，采用 Pre-LN 结构、无偏置线性与归一化层、输入词嵌入与输出层权重共享，以及 PyTorch 原生 `F.scaled_dot_product_attention` 因果注意力内核。
- **面向单卡的显存控制：** 原生 BF16 参数与混合精度、Fused AdamW、梯度累积与可选激活重算，使 12.35 亿参数模型能够稳定运行于 24 GB 显存，并平滑扩展至高显存单卡上的 21.52 亿参数。
- **内存映射流式数据管线：** 从公开 Hugging Face 数据集流式拉取、清洗、去重并记录来源元数据，使用 65,536 词表的双语 SentencePiece BPE 编码为紧凑的 `uint16` 数组，训练时通过 `numpy.memmap` 按需切片读取，无需全量载入内存。
- **可校验续训与严谨评估：** 检查点完整记录 Python、NumPy、PyTorch 与 CUDA 随机数状态；训练后在完全相同的固定验证窗口上公平比对候选检查点，再对胜出者执行一次独立测试。

```mermaid
flowchart LR
    A["公开 HF 数据集<br/>6 个中英文来源"] --> B["prepare_corpus.py<br/>清洗 · 去重 · 切分"]
    B --> C["train_tokenizer.py<br/>64K SentencePiece BPE"]
    C --> D["pack_tokens.py<br/>uint16 内存映射 (.bin)"]
    D --> E["train.py<br/>单卡 BF16 预训练"]
    E --> F["evaluate_checkpoints.py<br/>固定窗口验证与测试"]
    F --> G["export_release.py<br/>去优化器权重导出"]
```

---

## 两代模型对比

两代模型共享相同的中英文数据切分、64K 分词器设计与每步训练量（`65,536` tokens/步），随着显存规格提升而扩展模型容量与上下文长度。

| 规格对比 | nc-GPT 1 | nc-GPT 2 |
| --- | ---: | ---: |
| **当前状态** | 已完成（2026 年 8 月） | 预训练进行中 |
| **训练硬件** | 本地单张 **NVIDIA RTX 4090**（24 GB） | **Colab G4 · RTX PRO 6000 Blackwell**（96 GB） |
| **参数量** | `1,234,822,656`（12.35 亿） | `2,151,843,840`（21.52 亿） |
| **Transformer 层数** | `40` | `40` |
| **隐藏维度 / 注意力头数** | `1,536` / `24`（单头 64 维） | `2,048` / `32`（单头 64 维） |
| **上下文长度** | `1,024` tokens | `2,048` tokens（2×） |
| **词表大小** | `65,536`（`uint16`） | `65,536`（`uint16`） |
| **微批量 × 梯度累积** | `1 × 64`（每步 64 条序列） | `4 × 8`（每步 32 条序列） |
| **每步处理 token 数** | `65,536` | `65,536` |
| **激活重算** | 开启 | 公开配置默认开启；96 GB G4 实训关闭 |
| **精度与优化器** | BF16 · Fused AdamW | BF16 · Fused AdamW |
| **余弦学习率日程** | `1.5e-4 → 1.5e-5`（预热 `2,000` 步） | `1.5e-4 → 1.5e-5`（预热 `100` 步） |
| **优化器更新步数** | `500,000`（已完成） | `523,786`（目标） |
| **累计训练 token 数** | `32,768,000,000`（实测） | `34,326,839,296`（目标） |
| **单卡配置文件** | [`train_1p2b_4090.yaml`](configs/train_1p2b_4090.yaml) | [`train_2p15b.yaml`](configs/train_2p15b.yaml) |

> [!TIP]
> **十亿级参数模型为什么能在单张显卡上训练？**
> 显存消耗主要来自模型权重、梯度、优化器状态和前向激活值。**梯度累积（Gradient Accumulation）** 将一次 65,536 tokens 的更新拆成多次小批量前向/反向传播（如 24 GB RTX 4090 上用 `1 × 64`，96 GB Colab G4 上用 `4 × 8`），让显卡无需同时容纳全部序列。显存紧张时再配合**激活重算（Activation Checkpointing）**，前向时不保留中间层激活，反向传播时按需重新计算，以少量计算时间换取显著的显存空间。

---

## nc-GPT 1（RTX 4090）

第一代于 **2026 年 8 月 12 日**在本地单张 **24 GB NVIDIA GeForce RTX 4090** 上完成基础预训练，**500,000 步**共处理 **327.68 亿个 token**。累计有效训练时长为 **41 天 3 小时 25 分 41 秒**（计入暂停与重启的日历跨度约 42 天 8 小时）。

### 固定窗口评估：为什么最终选用 `latest.pt`？

训练期间，定期验证每次随机抽取 50 个批次，并将最低损失点保存为 `best.pt`。由于不同文本片段的预测难度各异，单次在线抽样测出的最低值未必意味着整体表现最好。

训练结束后，`best.pt`（第 439,000 步）与 `latest.pt`（第 500,000 步）在**完全相同的 1,000 个固定验证窗口**（每窗 `1,024` tokens，合计 `1,024,000` tokens）上重新比对，仅由验证胜出者进入独立的 1,000 窗口测试集（`1,024,000` tokens）：

| 检查点 | 步数 | 固定验证 loss | 验证困惑度（PPL） | 独立测试 loss / PPL |
| --- | ---: | ---: | ---: | --- |
| `best.pt` | 439,000 | 3.038289 | 20.869 | — |
| **`latest.pt`（选用）** | **500,000** | **3.037422** | **20.851** | **`3.044250` / `20.994`** |

- **什么是困惑度（PPL）？** 可以把困惑度理解为模型预测下一个词时的平均“犹豫程度”。在同一分词器和测试文本下，困惑度越低，说明模型给真实出现的文本分配了更高的概率；但它不直接等同于对话或指令遵循能力。
- **完整报告与本地导出说明：** 详见 [`reports/pretrain_final_eval.json`](reports/pretrain_final_eval.json) 与 [`releases/ncgpt-1p2b-base/README.md`](releases/ncgpt-1p2b-base/README.md)。

---

## nc-GPT 2（Colab G4）

第二代沿用一代的 64K 双语分词器与数据切分，但从随机初始化权重重新预训练。在保持 40 层网络与每头 64 维设计的前提下，将注意力头数从 24 增至 **32**（隐藏维度 `1,536 → 2,048`），并将上下文窗口从 `1,024` 翻倍至 **`2,048` tokens**，让模型一次能够感知更长的上下文。

第二代在单张 **Google Colab G4**（**NVIDIA RTX PRO 6000 Blackwell Server Edition**，96 GB 显存，原生 BF16）上进行预训练。更充裕的显存支持在 2,048 上下文下使用 `4 × 8` 微批量配置，同时保持与一代完全一致的每步 `65,536` tokens（`32 条序列 × 2,048 tokens`）。需要说明的是，独立的公开配置 [`configs/train_2p15b.yaml`](configs/train_2p15b.yaml) 默认保持 `gradient_checkpointing: true` 以兼顾较小显存显卡，而实际 Colab G4 长训在 96 GB 显存上关闭了激活重算以换取更高吞吐。

### 为什么目标是 523,786 步？

第二代的计划总训练量约为整个训练集（`34,326,810,540` tokens）的一倍规模：

$$\lceil 34{,}326{,}810{,}540 \div 65{,}536 \rceil = 523{,}786 \text{ 步} \quad (\approx 343.27\text{ 亿 tokens})$$

由于 `memmap` 加载器随机抽取连续片段，部分语段会被多次抽到，也可能有语段未被抽到，因此该数字表示等价总 token 预算，而非严格去重的一轮遍历。

### 独立 Colab GPU 吞吐测速工具

在下载大规模语料或租用云端算力之前，你可以用合成数据直接测试任意支持 BF16 的显卡运行 2.152B 模型的显存与速度（无需下载语料、挂载 Drive 或配置凭据）：

```bash
python scripts/build_colab_probe.py
```

将生成的 `build/nc-gpt2-gpu-probe.ipynb` 上传到 Google Colab，选择支持原生 BF16 的 GPU 运行全部单元格。预热 3 步后，笔记本对 12 次完整优化器更新计时并输出峰值显存与 `tokens_per_second`；填入当前实例的小时费率（`CU_PER_HOUR`），还可直接换算 `tokens_per_cu` 以便跨卡型比较性价比。

> 若在显存较小的显卡上运行，可将 `MICRO_BATCH` 从 `4` 降至 `2` 或 `1`；在本地使用 `configs/train_2p15b.yaml` 时，请同步按比例增大 `gradient_accumulation_steps`（`8 → 16 → 32`），保持每步 `65,536` tokens 不变。

---

## 双语语料与分词器

两代模型共用 [`configs/base_corpus.yaml`](configs/base_corpus.yaml) 与 [`configs/tokenizer.yaml`](configs/tokenizer.yaml)，配置文件中固定了每个 Hugging Face 数据集的不可变 revision，并为每条文档写入来源元数据。

| 来源名称 | Hugging Face 数据集 | 语言 | 训练集 token 占比 |
| --- | --- | :---: | ---: |
| `fineweb_edu_chinese_v21` | `opencsg/Fineweb-Edu-Chinese-V2.1` | 中文 | 38.31% |
| `ultra_fineweb_zh` | `openbmb/Ultra-FineWeb`（`zh`） | 中文 | 16.13% |
| `fineweb_edu_en` | `HuggingFaceFW/fineweb-edu`（`int_score >= 3`） | 英文 | 22.23% |
| `fineweb_en` | `HuggingFaceFW/fineweb`（`sample-10BT`） | 英文 | 12.70% |
| `wikipedia_en` | `wikimedia/wikipedia`（`20231101.en`） | 英文 | 8.71% |
| `wikipedia_zh` | `wikimedia/wikipedia`（`20231101.zh`） | 中文 | 1.92% |

项目使用 **SentencePiece BPE** 训练 **65,536 词表**（`<|endoftext|>` 作为文档分隔符，开启 byte fallback），将语料编码为连续的 16 位无符号整数（`uint16`）。训练时通过 `numpy.memmap` 按需从磁盘切片读取，不必将 69 GB 文件整体读入内存。

| 原始切分 | 文档数 | Token 数 | 打包体积（`uint16`） |
| --- | ---: | ---: | ---: |
| `train` | 33,657,468 | 34,326,810,540 | 68.65 GB |
| `val` | 135,280 | 139,033,818 | 278 MB |
| `test` | 33,800 | 34,615,191 | 69 MB |
| **合计** | **33,826,548** | **34,500,459,549** | **69.00 GB** |

---

## 快速复现

### 1. 安装依赖与检查模型规格

在仓库根目录使用 Python `3.10+` 虚拟环境（以下以 CUDA 12.8 版 PyTorch 为例）。模型检查命令不下载语料，也不会分配完整权重：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

python scripts/inspect_model.py --config configs/train_1p2b_4090.yaml
python scripts/inspect_model.py --config configs/train_2p15b.yaml
```

### 2. 准备语料、训练分词器与打包 Token

请先阅读[数据许可审计](DATA_LICENSE_AUDIT.CN.md)并自行满足上游访问条件。若想先验证数据源连通性，可单独执行 `python scripts/prepare_corpus.py --profile smoke`。

```bash
python scripts/prepare_corpus.py --profile full --output-dir data/corpus_full
python scripts/train_tokenizer.py --config configs/tokenizer.yaml
python scripts/pack_tokens.py --config configs/tokenizer.yaml --splits val test train
```

> 建议为压缩语料（`.jsonl.zst`）预留约 58 GB、为 `uint16` token 文件预留约 69 GB，并额外保留 Hugging Face 缓存（`.hf_cache/`）与检查点所需磁盘空间。

### 3. 单卡启动训练

先运行 3 步极小模型冒烟测试，验证数据读取、反向传播与检查点写入：

```bash
python scripts/train.py --config configs/train_smoke.yaml
```

**nc-GPT 1（1.235B，RTX 4090 24 GB）：** 先跑单步显存探针（不写大检查点），确认无误后启动正式训练：

```bash
python scripts/train.py --config configs/train_1p2b_probe.yaml
python scripts/train.py --config configs/train_1p2b_4090.yaml
```

**nc-GPT 2（2.152B，高显存单卡）：**

```bash
python scripts/train.py --config configs/train_2p15b.yaml
```

两个配置分别写入 `checkpoints/ncgpt_1p2b_4090/` 与 `checkpoints/ncgpt_2p15b/`。重新运行同一命令会自动从对应目录的 `latest.pt` 断点续训，恢复模型、AdamW、步数与随机数状态；如需从头开始，请修改 `train.out_dir`。

### 4. 固定窗口评估、文本采样与权重导出

以下以 nc-GPT 1 为例（复现时请替换为评估胜出的检查点）：

```bash
# 在完全相同的固定验证窗口上对比 best.pt 与 latest.pt，并对胜出者执行独立测试
python scripts/evaluate_checkpoints.py \
  --config configs/train_1p2b_4090.yaml \
  --checkpoints checkpoints/ncgpt_1p2b_4090/best.pt checkpoints/ncgpt_1p2b_4090/latest.pt \
  --output build/evaluation.json

# 使用检查点续写文本
python scripts/sample.py --checkpoint checkpoints/ncgpt_1p2b_4090/latest.pt --max-new-tokens 80

# 导出不含优化器状态的推理权重（体积缩减约 67%），并执行重载与生成验收
python scripts/export_release.py \
  --checkpoint checkpoints/ncgpt_1p2b_4090/latest.pt \
  --tokenizer data/tokenizer/nc_bpe_64k.model \
  --tokenizer-vocab data/tokenizer/nc_bpe_64k.vocab \
  --output-dir build/nc-gpt-1

python scripts/validate_release.py --release-dir build/nc-gpt-1 --device cuda
```

### 5. 领域继续预训练与聊天审计工具

- **领域继续预训练（CPT）：** 可使用 [`scripts/prepare_continued_data.py`](scripts/prepare_continued_data.py) 处理自有领域文本，并参考 [`configs/train_1p2b_cpt.yaml`](configs/train_1p2b_cpt.yaml) 将 `train.init_from` 指向自己导出的去优化器 `model.pt`（脚本会严格校验模型结构并重置 AdamW）。
- **聊天结构与隐私审计：** [`scripts/audit_chat_data.py`](scripts/audit_chat_data.py) 用于检查 JSONL 聊天数据结构及潜在隐私字段，输出报告不包含任何消息正文（仅作审计用途，不包含 SFT 训练脚本）。

---

## 目录结构

```text
assets/                  # 自适应深浅色 SVG 项目 Logo
configs/                 # 语料、分词器、1.2B（4090）、2.15B、CPT、探针与冒烟配置
ncgpt/                   # 核心 PyTorch 代码（model、memmap data、tokenizer、utils、private_data、chat_audit）
notebooks/               # 独立 Colab GPU 吞吐测速笔记本模板
releases/                # 本地发布元数据与校验说明（大型权重不进入 Git）
reports/                 # nc-GPT 1 固定窗口评估报告
scripts/                 # 语料准备、分词、训练、评估、采样与导出命令行工具
tests/                   # 覆盖模型、数据加载、训练日程与 GPU 测速的单元测试
```

### 运行测试

```bash
python -m compileall -q ncgpt scripts tests
python -m unittest discover -s tests -v
```

---

## 许可证与数据合规

- **代码与文档许可：** 本仓库源代码与文档遵循 **[Apache License 2.0](LICENSE)** 协议。归属与致谢见 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)（模型结构与训练约定受 Andrej Karpathy 的 [nanoGPT](https://github.com/karpathy/nanoGPT)（MIT 协议）启发）。
- **数据与权重声明：** Apache-2.0 许可**仅适用于**仓库内的源代码与文档，不授予任何上游数据集、生成语料、分词器、检查点或模型权重的权利。在训练或分发衍生制品前，请务必查阅[数据许可审计](DATA_LICENSE_AUDIT.CN.md)。

<div align="center">
  <a href="CONTRIBUTING.md">贡献指南</a> ·
  <a href="CODE_OF_CONDUCT.md">行为准则</a> ·
  <a href="SECURITY.md">安全政策</a> ·
  <a href="DATA_LICENSE_AUDIT.CN.md">数据许可审计</a> ·
  <a href="THIRD_PARTY_NOTICES.md">第三方声明</a>
</div>
