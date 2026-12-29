# nc-GPT

[English README](README.md)

nc-GPT 是一个用单张显卡从零训练中英双语 GPT 的开源项目。第一代 **1.2B** 配置面向 24 GB 显存的 RTX 4090。**nc-GPT 2** 新增 [2.15B 训练示例](configs/train_2p15b.yaml)和合成数据测速工具。两代模型使用相同的分词器和数据打包接口。

## nc-GPT 2

二代采用稠密解码器，40 层、32 个注意力头，隐藏维度 2,048，词表大小 65,536，上下文长度 2,048。输入和输出共享权重，参数量为 **2,151,843,840**。每次更新处理 4 条序列 × 8 次梯度累积 × 2,048 个 token，即 **65,536 个 token**。示例目标为 523,786 步，约 343.27 亿个采样 token。随机采样不保证读遍每篇文档。

按下文安装依赖后，可以先检查模型规格，无需分配模型权重；也可以生成独立的 Colab 测速笔记本：

```bash
python scripts/inspect_model.py --config configs/train_2p15b.yaml
python scripts/build_colab_probe.py
```

上传生成的 `build/nc-gpt2-gpu-probe.ipynb`，不要上传源码模板。测速使用随机初始化的权重和合成数据，需要支持 BF16 的 CUDA 显卡，无需语料、Drive 授权或账号凭据。测速不包含验证及检查点传输时间。显存不足时，可以减小微批量并相应增加梯度累积次数，让每步仍处理 32 条序列。

按下文准备好自己的分词器和打包数据后，运行 `python scripts/train.py --config configs/train_2p15b.yaml` 即可在本地预训练。示例默认开启激活重计算以节省显存，启动时会尝试从自己的 `latest.pt` 续训。新检查点会保存 Python、NumPy、PyTorch 和当前 CUDA 设备的随机数状态。旧检查点仍能加载，但不能保证复现下一批随机样本。

这里提供独立训练示例，不提供托管训练服务或模型权重。下文的训练结果均来自第一代 **1.2B** 模型。

## 发布边界

这个 Git 仓库是**仅代码的开源发布**。源代码和文档使用 Apache-2.0；训练语料、打包 token、训练得到的 tokenizer 文件、checkpoint、运行日志和模型权重均不进入 Git。

`ncgpt-1p2b-base` 权重不计划公开。由于 OpenCSG 与 Ultra-FineWeb 许可链仍未解决，项目所有者决定长期采用仅代码开源。具体决策记录和数据版本见 [DATA_LICENSE_AUDIT.CN.md](DATA_LICENSE_AUDIT.CN.md)。代码许可证不授予任何数据集、训练所得 tokenizer 或模型权重权利。

## 当前状态

| 阶段 | 状态 | 产物 |
| --- | --- | --- |
| 基础语料收集 | 已完成 | `data/corpus_full/*.jsonl.zst` |
| 64K 中英双语 tokenizer | 已完成 | `data/tokenizer/nc_bpe_64k.model` |
| token 打包 | 已完成 | `data/tokens_full/{train,val,test}.bin` |
| GPT 训练代码 | 已完成 | `ncgpt/`, `scripts/train.py`, `scripts/sample.py` |
| 1.2B CUDA 探针 | 已完成 | `configs/train_1p2b_probe.yaml` |
| 基础模型预训练 | 已完成 | `checkpoints/ncgpt_1p2b_4090/latest.pt` |
| 最终 checkpoint 固定评估 | 已完成 | `reports/pretrain_final_eval.json` |
| optimizer-free 发布包与生成验收 | 已完成 | `releases/ncgpt-1p2b-base/` |
| 仅代码开源准备 | 已完成 | `LICENSE`、`NOTICE`、数据许可审计 |
| 模型权重公开发布 | 不计划 | 仅代码开源决定 |
| 私有 CPT 数据准备与聊天审计工具 | 已完成 | `scripts/prepare_continued_data.py`、`scripts/audit_chat_data.py` |
| 仅权重 CPT 初始化与 1.2B CUDA 探针 | 已完成 | `configs/train_1p2b_cpt_probe.yaml` |
| 私人小说 continued pretraining | 等待数据 | 工作区尚未发现私有语料 |
| 聊天记录 SFT | 未开始 | 先审计，再实现 SFT 规范化 |

## 项目目标

- 在 RTX 4090 级别的本地消费级显卡上训练 GPT-2 风格的 decoder-only 模型。
- 以现代中文和英文为主要基础预训练语言。
- 保留数据来源、切分、清洗、去重和 token 统计信息，方便后续审计。
- 区分基础预训练数据和后续领域/风格数据，避免过早污染基础模型。
- 按阶段推进，每个阶段完成后都留下可复现的脚本、配置和 manifest。

## 目录结构

```text
configs/
  base_corpus.yaml          # Hugging Face 数据源和抽取上限
  tokenizer.yaml            # tokenizer 抽样和 token 打包配置
  private_cpt_tokens.yaml   # 私有 continued-pretraining token 打包配置
  train_1p2b_4090.yaml      # RTX 4090 上的 1.235B 长训配置
  train_1p2b_cpt.yaml       # 私人小说 continued-pretraining 配置
  train_1p2b_cpt_probe.yaml # 仅权重初始化的单步探针
  train_1p2b_probe.yaml     # 1.235B 单步显存探针，不保存大 checkpoint
  train_smoke.yaml          # 极小模型端到端训练测试
ncgpt/
  chat_audit.py             # 不输出正文的聊天结构与疑似 PII 审计
  data.py                   # numpy.memmap token dataloader
  model.py                  # GPT decoder-only 模型
  private_data.py           # 私有文本规范化、切块和切分
  tokenizer.py              # SentencePiece 封装
  utils.py                  # 配置、优化器、checkpoint 工具
scripts/
  audit_chat_data.py        # 审计私有聊天 JSONL，不复制消息正文
  prepare_corpus.py         # 流式读取、清洗、去重、切分、压缩文本
  prepare_continued_data.py # 为 CPT 准备私人小说和领域文本
  inspect_dataset.py        # 检查 Hugging Face 数据集字段/config
  train_tokenizer.py        # 抽样并训练 SentencePiece BPE tokenizer
  pack_tokens.py            # 将 JSONL.zst 语料编码为 uint16 token 数组
  inspect_model.py          # 检查模型参数量和显存估算
  evaluate_checkpoints.py   # 用相同固定窗口比较 checkpoint 并测试胜者
  export_release.py         # 导出不含 optimizer 的发布 checkpoint 和 manifest
  validate_release.py       # 重载发布包并执行中英文生成验收
  train.py                  # mmap 训练循环，含验证/checkpoint/resume
  sample.py                 # 从 checkpoint 采样生成文本
data/
  corpus_full/              # 生成的压缩 JSONL 语料
  private/                  # 生成的私有语料、报告与 token 文件
  tokenizer/                # 生成的 tokenizer 和 tokenizer 训练样本
  tokens_full/              # 生成的 mmap-ready token 文件
checkpoints/                # 生成的训练 checkpoint，默认忽略
logs/                       # 长任务日志
reports/                    # 可复现的模型评估报告
releases/                   # 本地发布包；大型 .pt 权重默认不进入 git
```

生成的数据、checkpoint 和缓存默认不进入 git。

## 数据来源

当前基础语料使用以下 Hugging Face 公开数据集：

- `opencsg/Fineweb-Edu-Chinese-V2.1`
- `openbmb/Ultra-FineWeb`
- `HuggingFaceFW/fineweb-edu`
- `HuggingFaceFW/fineweb`
- `wikimedia/wikipedia` 中文和英文 dump

管线会在每条 JSONL 记录中保留 provenance 字段，包括 source、dataset、固定的 dataset revision、config、lang、license note、doc_hash 和 text。

重要说明：本仓库只保存脚本和本地生成的 metadata，不授予上游数据集的再分发权利。发布数据、模型权重或商业使用前，需要逐一确认上游数据集许可和条款。

已完成语料实际使用的 Hugging Face revision 现已固定在 `configs/base_corpus.yaml`。逐来源发布审计见 [DATA_LICENSE_AUDIT.CN.md](DATA_LICENSE_AUDIT.CN.md)。

## 已完成的基础语料规模

完整语料 manifest：`data/corpus_full/manifest.full.json`

| 来源 | 文档数 | 未压缩 JSONL 字节数 |
| --- | ---: | ---: |
| `fineweb_edu_chinese_v21` | 12,264,676 | 65.00 GB |
| `ultra_fineweb_zh` | 5,206,069 | 25.00 GB |
| `fineweb_edu_en` | 6,863,907 | 35.00 GB |
| `fineweb_en` | 5,733,380 | 20.00 GB |
| `wikipedia_zh` | 496,051 | 2.37 GB |
| `wikipedia_en` | 3,262,465 | 12.00 GB |
| **合计** | **33,826,548** | **159.37 GB** |

压缩后的 `.jsonl.zst` 语料约 57.97 GB。

## Tokenizer

Tokenizer manifest：`data/tokenizer/nc_bpe_64k.meta.json`

| 字段 | 值 |
| --- | --- |
| 类型 | SentencePiece BPE |
| 词表大小 | 65,536 |
| 文档分隔符 | `<\|endoftext\|>` |
| `eot_id` | 1 |
| byte fallback | 已启用 |
| token dtype | `uint16` |

tokenizer 使用从完整语料中平衡抽取的 1.80 GB 样本训练。已用真实中文语料做 encode/decode round-trip 检查，结果正常。

## 打包后的 token 规模

Token manifest：`data/tokens_full/manifest.json`

从训练规模上说，当前基础预训练数据是 340 亿 token 级别：训练集约 343 亿 tokens，包含验证集和测试集后合计约 345 亿 tokens。

| Split | 文档数 | Token 数 | 文件大小 |
| --- | ---: | ---: | ---: |
| `train` | 33,657,468 | 34,326,810,540 | 68.65 GB |
| `val` | 135,280 | 139,033,818 | 278 MB |
| `test` | 33,800 | 34,615,191 | 69 MB |
| **合计** | **33,826,548** | **34,500,459,549** | **69.00 GB** |

打包文件是连续的 `uint16` 数组，训练时直接用 `numpy.memmap` 读取。

## 环境安装

```powershell
cd path\to\nc_gpt
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
```

当前本地环境已经验证：PyTorch `2.11.0+cu128`，CUDA 可用，并能识别 `NVIDIA GeForce RTX 4090`。

脚本会将 Hugging Face 缓存固定到当前工作区的 `.hf_cache/`，避免大规模下载占用系统盘。

## 复现数据准备

Smoke test：

```powershell
.\.venv\Scripts\python scripts\prepare_corpus.py --profile smoke --keep-going
```

完整基础语料：

```powershell
.\.venv\Scripts\python scripts\prepare_corpus.py --profile full --keep-going --output-dir data\corpus_full
```

训练 tokenizer：

```powershell
.\.venv\Scripts\python scripts\train_tokenizer.py --config configs\tokenizer.yaml
```

打包 token：

```powershell
.\.venv\Scripts\python scripts\pack_tokens.py --config configs\tokenizer.yaml --splits val test train
```

## 训练工程

当前训练工程已经包含：

- 从 `data/tokens_full/*.bin` 直接 mmap batching
- GPT decoder-only 模型，token embedding 和 LM head 权重绑定
- scaled dot-product causal attention
- CUDA bf16 mixed precision
- 可选 bf16 模型参数，以适配 24GB 显存
- gradient accumulation
- gradient clipping
- warmup + cosine learning-rate schedule
- validation loss 评估
- `best.pt` 和 `latest.pt` checkpoint 保存
- checkpoint resume
- 带模型结构校验的仅权重初始化
- 按私有训练集 token 数和目标 epoch 自动换算训练步数
- 使用当前 tokenizer 做采样生成

1.2B 目标配置：

| 字段 | 值 |
| --- | ---: |
| 参数量 | 1,234,822,656 |
| 层数 | 40 |
| hidden size | 1,536 |
| attention heads | 24 |
| context length | 1,024 |
| 词表 | 65,536 |
| micro batch | 1 |
| gradient accumulation | 64 |
| 每次 optimizer step 的 tokens | 65,536 |
| 参数 dtype | bf16 |
| activation checkpointing | 已启用 |

检查 1.2B 配置：

```powershell
.\.venv\Scripts\python scripts\inspect_model.py --config configs\train_1p2b_4090.yaml
```

当前估算中，1.2B 配置的参数、梯度和 AdamW 状态常驻显存约 9.2 GiB；这不包含激活、CUDA workspace 和显存碎片。

运行极小模型端到端 smoke test：

```powershell
.\.venv\Scripts\python scripts\train.py --config configs\train_smoke.yaml
.\.venv\Scripts\python scripts\sample.py --checkpoint checkpoints\smoke\latest.pt --prompt "Hello" --max-new-tokens 20
```

运行 1.2B 单步显存探针：

```powershell
.\.venv\Scripts\python scripts\train.py --config configs\train_1p2b_probe.yaml
```

该探针已经在本机 RTX 4090 上成功跑过一个真实的 1024-token microbatch，包括 forward、backward 和 AdamW step，并且不保存大 checkpoint。

启动 1.2B 长训：

```powershell
.\.venv\Scripts\python scripts\train.py --config configs\train_1p2b_4090.yaml
```

显式恢复：

```powershell
.\.venv\Scripts\python scripts\train.py --config configs\train_1p2b_4090.yaml --resume checkpoints\ncgpt_1p2b_4090\latest.pt
```

checkpoint 提醒：1.2B 模型带 optimizer state 的 `latest.pt` 或 `best.pt` 会有数 GB，启动长训前需要预留足够磁盘空间。

## 私有语料继续预训练

个人小说和其他长篇领域文本进入 continued pretraining（CPT）；聊天记录单独保留，后续进入 SFT 管线。实现本阶段时，工作区中没有发现任何私有源文件，因此真实的私有数据训练尚未开始。`data/` 和 `checkpoints/` 下的内容仍全部被 Git 忽略。

小说准备命令接受 UTF-8 编码的 `.txt`、`.md` 和 `.jsonl`。JSONL 默认依次查找 `text`、`content`、`body`、`document`、`article` 字段，也可通过 `--text-fields` 指定支持点号路径的自定义字段。管线会规范化文本、切块、执行 SHA-256 精确去重、确定性划分 train/validation/test、写入压缩 JSONL，并生成私有 manifest。

将源文件放入 `data\private\raw\fiction`，然后执行：

```powershell
.\.venv\Scripts\python scripts\prepare_continued_data.py --input data\private\raw\fiction
.\.venv\Scripts\python scripts\pack_tokens.py --config configs\private_cpt_tokens.yaml --tokenizer data\tokenizer\nc_bpe_64k.model
.\.venv\Scripts\python scripts\train.py --config configs\train_1p2b_cpt.yaml
```

`configs/train_1p2b_cpt.yaml` 从本地不含 optimizer 的基础发布版权重开始，重新初始化 AdamW，采用较保守的 `1e-5` 峰值学习率，并默认请求相当于私有训练集 2 倍 token 数的训练预算。batch 来自随机 mmap 窗口，因此这不是每篇文档恰好遍历两次的保证。token 打包完成后，训练器会将 `max_epochs` 自动换算为准确的 `max_iters`，并保存解析后的 schedule。CPT 输出目录中如果已有 `latest.pt`，自动恢复优先于重新加载基础版权重。

仅权重初始化已于 2026-08-12 在本机 RTX 4090 上验收通过：从基础模型 iter 500000 严格加载全部 1,234,822,656 个参数，然后完成一个 1024-token 的 forward、backward 和 AdamW step，loss 为 `3.0132`。训练循环计时为 `0.525 秒`；包含进程启动和权重加载的 wall time 为 `14.5 秒`。以下探针不会保存大 checkpoint：

```powershell
.\.venv\Scripts\python scripts\train.py --config configs\train_1p2b_cpt_probe.yaml
```

使用私有聊天记录前，先执行不输出正文的审计：

```powershell
.\.venv\Scripts\python scripts\audit_chat_data.py --input path\to\chat.jsonl
```

报告只包含 schema 计数、role 计数、哈希和启发式疑似 PII 数量，不包含消息正文或原始 conversation ID。这一步只是审计，不是 SFT 转换；聊天微调前仍需确认授权和所有权、检查第三方隐私、规范化对话、划分 train/validation，并实现只对 assistant 回复计算 loss 的 masking。

## 基础预训练结果

第一次 1.2B 基础预训练已于 `2026-08-12T18:59:47+0800` 正常完成，共运行 500000 个 optimizer steps，处理 32,768,000,000 个训练 tokens。

| 字段 | 值 |
| --- | --- |
| 配置 | `configs/train_1p2b_4090.yaml` |
| 当前 PID | 无（训练已完成；最后 PID 为 `2444`） |
| 最初启动时间 | `2026-07-01T11:25:34+0800` |
| 完成时间 | `2026-08-12T18:59:47+0800` |
| 最终 checkpoint | `checkpoints/ncgpt_1p2b_4090/latest.pt`，iter `500000` |
| 最后一段 stdout 日志 | `logs/train_1p2b_20260811_200300.out.log` |
| 最后一段 stderr 日志 | `logs/train_1p2b_20260811_200300.err.log`（空） |
| 累计有效训练时间 | `3,554,741.483 秒`（`41 天 03:25:41.483`） |
| 日历跨度 | `42 天 07:34:13` |
| 最终验证 loss | `3.0839298`（50 个随机验证 batch） |
| 训练期间记录的最佳验证 loss | `2.7991593`（iter `439000`，50 个随机 batch） |
| 固定评估选出的基础 checkpoint | `latest.pt`（iter `500000`） |
| 运行状态 | `checkpoints/ncgpt_1p2b_4090/training_state.json` |

### 固定 checkpoint 评估

训练完成后，`best.pt` 和 `latest.pt` 使用相同的 1000 个固定验证窗口重新评估。每个窗口为 1024 tokens，因此每个 checkpoint 的验证量为 1,024,000 tokens。checkpoint 只根据验证集选择，随后仅对胜者执行一次独立的 1,024,000-token 测试集评估。固定窗口位置、逐窗口 loss 和完整统计保存在 `reports/pretrain_final_eval.json`。

| checkpoint | iter | 固定验证 loss | perplexity | 95% CI |
| --- | ---: | ---: | ---: | --- |
| `best.pt` | 439000 | 3.038289 | 20.869 | `[2.997992, 3.078585]` |
| `latest.pt` | 500000 | **3.037422** | **20.851** | `[2.997117, 3.077728]` |

在逐窗口成对比较中，`best - latest` 的平均 loss 差为 `+0.000866`，95% CI 为 `[+0.000518, +0.001215]`。因此差异虽小，但 `latest.pt` 在这组固定验证窗口上具有一致优势，项目后续应使用 `latest.pt` 作为基础模型。`latest.pt` 的独立测试集 loss 为 `3.044250`，perplexity 为 `20.994`，95% CI 为 `[3.002792, 3.085708]`。

复现评估：

```powershell
.\.venv\Scripts\python scripts\evaluate_checkpoints.py `
  --config configs\train_1p2b_4090.yaml `
  --checkpoints checkpoints\ncgpt_1p2b_4090\best.pt checkpoints\ncgpt_1p2b_4090\latest.pt `
  --validation-windows 1000 --test-windows 1000 --batch-size 1 `
  --seed 20260812 --output reports\pretrain_final_eval.json
```

训练期间记录的 `2.7991593` 是在反复执行的 50-window 随机验证中观察到的最小值，不适合直接与其他随机窗口上的单次结果比较。固定评估消除了 checkpoint 之间的窗口差异，并以验证集选择、测试集确认的方式给出最终 checkpoint 结论。

### 发布版权重与生成验收

最终 `latest.pt` 已导出为 `releases/ncgpt-1p2b-base/model.pt`。发布文件只包含模型 state dict、配置和训练元数据，不包含 AdamW optimizer state；文件从 7,409,258,467 字节缩小到 2,469,746,770 字节（2.300 GiB），减少 `66.67%`。

| 项目 | 结果 |
| --- | --- |
| 发布权重 SHA-256 | `4db617c359ad345634eb5e910b4cc58397d2e5a19741041471b54e76450bcfb0` |
| optimizer | 不包含 |
| 严格参数加载 | 通过，1,234,822,656 参数 |
| tokenizer/hash 校验 | 通过 |
| 中文生成 | 通过工程验收；后半段出现明显短语重复 |
| 英文生成 | 通过工程验收；样例基本连贯 |
| 完整报告 | `releases/ncgpt-1p2b-base/validation.json` |

导出与重新验收：

```powershell
.\.venv\Scripts\python scripts\export_release.py `
  --checkpoint checkpoints\ncgpt_1p2b_4090\latest.pt `
  --tokenizer data\tokenizer\nc_bpe_64k.model `
  --tokenizer-vocab data\tokenizer\nc_bpe_64k.vocab `
  --output-dir releases\ncgpt-1p2b-base

.\.venv\Scripts\python scripts\validate_release.py `
  --release-dir releases\ncgpt-1p2b-base --device cuda `
  --max-new-tokens 160 --temperature 0.8 --top-k 200
```

发布包的文件说明、推理命令、评估结果和已知限制见 `releases/ncgpt-1p2b-base/README.md`。当前验收证明发布文件完整且可独立加载，不代表模型已经完成 SFT 或达到成品写作质量。

| 分段 | PID | 启动时间 | 最后状态更新时间 | 最后 iter | 有效运行时间 | stdout 日志 |
| --- | ---: | --- | --- | ---: | ---: | --- |
| 1 | `43004` | `2026-07-01T11:25:34+0800` | `2026-07-17T13:16:15+0800` | 203850 | `1,389,040.491 秒` | `logs/train_1p2b_20260701_112522.out.log` |
| 2 | `8704` | `2026-07-17T16:57:45+0800` | `2026-07-23T20:28:37+0800` | 275550 | `531,052.365 秒` | `logs/train_1p2b_20260717_165730.out.log` |
| 3 | `6260` | `2026-07-23T21:22:28+0800` | `2026-07-24T12:42:42+0800` | 283420 | `55,213.853 秒` | `logs/train_1p2b_20260723_212215.out.log` |
| 4 | `43768` | `2026-07-24T14:40:03+0800` | `2026-08-02T13:42:10+0800` | 390970 | `774,127.557 秒` | `logs/train_1p2b_20260724_143950.out.log` |
| 5 | `21296` | `2026-08-02T18:09:29+0800` | `2026-08-04T03:00:26+0800` | 406290 | `118,256.100 秒` | `logs/train_1p2b_20260802_180917.out.log` |
| 6 | `34328` | `2026-08-04T12:07:23+0800` | `2026-08-11T12:01:52+0800` | 488000 | `604,458.520 秒` | `logs/train_1p2b_20260804_120708.out.log` |
| 7 | `2444` | `2026-08-11T20:03:15+0800` | `2026-08-12T18:59:47+0800` | 500000 | `82,592.597 秒` | `logs/train_1p2b_20260811_200300.out.log` |

分段 1 在 iter `203850` 后被打断，随后从 iter `203000` 的断点恢复。分段 2 在 iter `275550` 后发生 CUDA illegal-memory-access 错误；当时另一个 GPU 训练任务启动，并伴随 NVIDIA 驱动错误。分段 3 已从完整的 iter `275000` 断点恢复，因此最多会重新计算分段 2 的 550 个 optimizer steps。

分段 3 为释放 GPU 而按用户要求主动暂停。最近完整 checkpoint 是 iter `283000`，下次恢复时最多会重新计算 420 个 optimizer steps。其他 GPU 任务完成后，分段 4 已经从该断点恢复。

分段 4 因计划断电而按用户要求主动暂停。下一个 iter `391000` 自动保存点未能在指定的半小时窗口内完成，因此下次将从完整的 iter `390000` checkpoint 恢复，最多重新计算 970 个 optimizer steps。

电力恢复后，分段 5 从该 checkpoint 继续训练，随后在 iter `406290` 附近的 backward 阶段因 CUDA 显存不足退出。最近完整 checkpoint 是 iter `406000`；未发现同时发生的 NVIDIA 驱动重置事件。GPU 再次可用后，分段 6 已从该 checkpoint 恢复，最多重新计算分段 5 的 290 个 optimizer steps。分段 6 已按用户要求在 iter `488000` 的自动 checkpoint 完整写入后主动暂停；下次可从该断点直接恢复，无需重新计算已完成的 optimizer steps。当前完成度为 `97.6%`，剩余 12000 步，即 786,432,000 个训练 tokens。GPU 再次可用后，分段 7 从该断点继续训练，并在 iter `500000` 正常完成。最终 `latest.pt` 已完整保存，stderr 为空。

`training_state.json` 记录最终 iter、已训练 tokens、完成时间和最后一个进程分段的耗时。累计有效训练时间是上表全部七个分段之和；日历跨度包含暂停和中断时间。

## 贡献与安全

贡献流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。安全问题请按 [SECURITY.md](SECURITY.md) 私下报告，不要创建公开 issue。

## 许可证

仓库源代码和文档使用 [Apache License 2.0](LICENSE)。归属信息见 [NOTICE](NOTICE) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。该许可证不适用于训练数据、生成语料、token 数组、checkpoint 或模型权重。

## 维护约定

本项目处于本地持续开发状态。每完成一个阶段，都应同步更新 `README.md` 和 `README.CN.md`，让仓库始终准确反映当前项目状态。
