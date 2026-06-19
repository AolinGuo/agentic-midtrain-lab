# Agentic Mid-training Simulation Lab 中文说明

这是一个面向 **Agentic Foundation Model / Mid-training / 数据与评测基础设施** 的研究工程项目。它不是普通的 Agent 应用 demo，而是尝试用一个可运行的小型实验平台，复刻大模型 Agent 能力建设中常见的闭环：

```text
种子任务 / 长文档
  -> 合成规划与工具调用轨迹
  -> 质量过滤、去重、多样性检查
  -> 课程学习采样
  -> 远程服务器 LoRA / QLoRA 微调配置
  -> 工具调用、长上下文、规划能力评测
  -> 实验报告与简历素材
```

项目默认不需要本地部署模型，也不需要本地 GPU。默认流程使用 deterministic mock teacher 跑通完整链路；如果需要真实合成数据，可以接入 OpenAI-compatible API teacher model；如果需要轻量微调，可以把生成好的训练数据上传到远程 GPU 服务器运行 LoRA/QLoRA。

## 项目背景

随着大语言模型从通用问答走向复杂任务执行，模型能力建设不再只是“给模型接几个工具”。真正影响 Agent 能力的环节包括：

- 能否构建高质量 agentic synthetic data。
- 能否让数据覆盖 planning、tool-use、reflection、long-context reasoning。
- 能否过滤低质量、重复、不可执行或工具调用错误的数据。
- 能否设计课程学习和数据配比实验。
- 能否建立可复现的自动评测体系。
- 能否把数据、训练、评测、报告串成闭环。

本项目就是围绕这些能力设计的一个缩小版 mid-training simulation lab。它适合用在简历、作品集或面试展示中，说明自己理解 Agentic Foundation Model 背后的数据工程、训练策略和评测方法。

## 对标岗位能力

| JD 方向 | 本项目对应能力 |
| --- | --- |
| 大规模高质量数据体系 | JSONL 数据管线、质量打分、去重、多样性检查、数据分层 |
| Synthetic Data / Self-distillation | API teacher / mock teacher 生成 planning、tool-use、reflection 轨迹 |
| Curriculum Learning | 按任务难度、上下文长度、工具数量分阶段采样 |
| Data Scaling / Model Collapse Awareness | 支持 real/synthetic 混合比例、重复过滤、数据多样性分析扩展 |
| Long Context | 长文档 probe、上下文预算、memory strategy 对比 |
| Context Management | full、sliding、summary、retrieval、hybrid memory 策略 |
| Agent 赋能 | 多工具调用轨迹、tool replay、工具调用成功率评测 |
| Test-time Scaling | 为 verifier rerank、self-consistency、best-of-N 留出扩展接口 |
| 远程微调 | 提供 LoRA/QLoRA SFT 配置，适配远程 GPU 服务器 |

## 核心功能

### 1. 合成 Agentic Trajectory

输入少量 seed tasks，自动生成结构化 Agent 训练样本。每条样本包含：

- `instruction`：用户任务。
- `context`：任务背景或长上下文。
- `tools`：任务需要使用的工具列表。
- `trajectory.plan`：模型应该如何规划任务。
- `trajectory.tool_calls`：工具调用步骤、参数和理由。
- `trajectory.reflection`：自检、反思和修正标准。
- `trajectory.final_answer`：最终回答。
- `metadata`：teacher、variant、synthetic type 等信息。

默认 mock teacher 可以离线运行，用于验证工程链路；真实项目中可以替换成 API teacher model，生成更高质量的合成数据。

相关代码：

```text
src/agentic_midtrain_lab/synthetic.py
src/agentic_midtrain_lab/llm.py
data/raw/tasks_seed.jsonl
```

### 2. 数据质量过滤

合成数据不能直接进入训练，需要先过滤。项目实现了 rule-based quality filter，并保留 LLM-as-Judge 扩展空间。

当前评分维度包括：

| 维度 | 说明 |
| --- | --- |
| structural | 是否包含 instruction、context、plan、tool calls、final answer |
| tool_alignment | 使用的工具是否都在声明工具列表中 |
| tool_coverage | 是否覆盖任务声明需要的工具 |
| answer_grounding | final answer 是否有足够内容承载答案 |
| difficulty_balance | 是否保留一定高难度样本 |
| near-duplicate filtering | 通过 Jaccard 相似度过滤近重复样本 |

过滤后的数据会输出到：

```text
outputs/filtered/trajectories.filtered.jsonl
```

相关代码：

```text
src/agentic_midtrain_lab/quality.py
```

### 3. Curriculum Sampler

项目支持课程学习式数据调度，把样本按照任务难度、上下文长度和工具复杂度分阶段组织。

默认配置中包含三个阶段：

| 阶段 | 目标 |
| --- | --- |
| warmup_tool_format | 先学习基础工具调用格式和简单任务 |
| multi_tool_planning | 再进入多工具、多步骤规划任务 |
| long_context_agent | 最后进入长上下文、多信息综合任务 |

配置文件：

```text
configs/pipeline.json
```

输出训练数据：

```text
outputs/train/curriculum_train.jsonl
```

相关代码：

```text
src/agentic_midtrain_lab/curriculum.py
```

### 4. Tool-use Replay 与自动评测

为了避免只生成“看起来像工具调用”的文本，项目实现了一个小型 tool executor，对轨迹进行 replay。

当前支持的工具：

| 工具 | 用途 |
| --- | --- |
| `sql` | 在内存 SQLite 示例表上执行查询 |
| `python` | 执行安全的数值表达式计算 |
| `file_search` | 在文档片段中做轻量检索 |

评测指标包括：

- tool-call success rate
- average tool calls
- failure count
- 每条工具调用的执行输出

相关代码：

```text
src/agentic_midtrain_lab/tools.py
src/agentic_midtrain_lab/agent_runtime.py
src/agentic_midtrain_lab/evaluation.py
```

### 5. 长上下文 Memory Benchmark

项目提供了一个轻量长上下文评测框架，用来比较不同上下文管理策略在 token budget 下的表现。

当前实现的 memory strategy：

| 策略 | 说明 |
| --- | --- |
| full | 按顺序尽可能保留全部上下文 |
| sliding | 保留最近的上下文片段 |
| summary | 压缩成摘要后保留 |
| retrieval | 根据 query 进行相关片段检索 |
| hybrid | 摘要 + 重要性排序 + 检索混合 |

评测指标：

- recall：是否保留了回答问题所需的关键证据。
- avg selected tokens：平均选入上下文 token 数。

相关代码：

```text
src/agentic_midtrain_lab/memory.py
src/agentic_midtrain_lab/evaluation.py
data/raw/long_context_docs.jsonl
```

### 6. 实验报告生成

项目会自动生成 Markdown 实验报告，方便放进简历、作品集或项目文档。

报告包含：

- 数据集规模。
- domain 分布。
- curriculum stage 分布。
- tool-use 成功率。
- long-context memory 策略对比。
- 简历描述建议。
- 后续实验计划。

样例报告：

```text
reports/experiment_report.sample.md
```

本地运行后会生成：

```text
outputs/reports/experiment_report.md
```

相关代码：

```text
src/agentic_midtrain_lab/reporting.py
```

## 项目结构

```text
agentic-midtrain-lab/
  configs/
    pipeline.json
  data/
    raw/
      tasks_seed.jsonl
      long_context_docs.jsonl
  docs/
    jd_alignment.md
  reports/
    experiment_report.sample.md
  src/
    agentic_midtrain_lab/
      cli.py
      llm.py
      synthetic.py
      quality.py
      curriculum.py
      tools.py
      agent_runtime.py
      memory.py
      evaluation.py
      reporting.py
      io_utils.py
  training/
    README.md
    configs/
      agentic_sft_lora.yaml
      curriculum_sft_lora.yaml
      long_context_sft_lora.yaml
  tests/
    test_pipeline.py
  README.md
  README.zh-CN.md
  Makefile
  pyproject.toml
```

## 快速开始

### 方式一：直接运行完整 demo

```bash
cd agentic-midtrain-lab
make demo
```

等价于：

```bash
PYTHONPATH=src python -m agentic_midtrain_lab run-all --config configs/pipeline.json
```

### 方式二：分步骤运行

```bash
cd agentic-midtrain-lab
python -m venv .venv
source .venv/bin/activate
pip install -e .

agentic-lab generate --config configs/pipeline.json
agentic-lab filter --config configs/pipeline.json
agentic-lab sample --config configs/pipeline.json
agentic-lab eval --config configs/pipeline.json
agentic-lab report --config configs/pipeline.json
```

### 运行测试

```bash
make test
```

当前测试使用 Python 标准库 `unittest`，不强制依赖 pytest。

## 运行产物

运行完整 demo 后会生成：

```text
outputs/synthetic/trajectories.jsonl
outputs/filtered/trajectories.filtered.jsonl
outputs/train/curriculum_train.jsonl
outputs/eval/eval_summary.json
outputs/reports/experiment_report.md
```

这些 `outputs/` 文件默认被 `.gitignore` 忽略，避免把临时实验产物提交进仓库。仓库中保留了一份样例报告：

```text
reports/experiment_report.sample.md
```

## 使用真实 API Teacher

默认 `teacher_provider` 是 `mock`。如果希望生成更真实的 agentic synthetic data，可以设置 OpenAI-compatible API：

```bash
export AGENTIC_LAB_PROVIDER=openai_compatible
export AGENTIC_LAB_API_KEY=...
export AGENTIC_LAB_BASE_URL=https://api.openai.com/v1
export AGENTIC_LAB_MODEL=gpt-4.1-mini

agentic-lab generate --config configs/pipeline.json
```

只要服务兼容 `/chat/completions` 格式，也可以替换成其他模型服务。

## 远程服务器微调方案

本项目不要求本地训练模型。推荐把生成的数据上传到 GPU 服务器，再用 LoRA/QLoRA 做轻量 SFT。

示例：

```bash
rsync -av outputs/train/curriculum_train.jsonl user@gpu-box:/workspace/agentic-midtrain-lab/data/
rsync -av training/ user@gpu-box:/workspace/agentic-midtrain-lab/training/
```

训练配置位于：

```text
training/configs/agentic_sft_lora.yaml
training/configs/curriculum_sft_lora.yaml
training/configs/long_context_sft_lora.yaml
```

三组建议实验：

| 实验 | 目标 |
| --- | --- |
| agentic_sft_lora | 学习规划、工具调用格式、反思与最终回答 |
| curriculum_sft_lora | 验证课程学习是否提升工具调用稳定性 |
| long_context_sft_lora | 强化长上下文问答和上下文压缩能力 |

建议优先使用 0.5B-3B instruct 模型完成第一版闭环；如果服务器有 48GB 以上显存，再考虑 7B QLoRA。

## 推荐评测指标

微调前后建议保留如下指标，方便写实验报告：

| 指标 | 含义 |
| --- | --- |
| tool_call_success_rate | 工具调用格式和参数是否可执行 |
| task_success_rate | 多步骤任务最终是否完成 |
| avg_tool_steps | 平均工具调用步数，越低通常代表规划更有效 |
| context_recall | 长上下文中是否保留关键证据 |
| avg_selected_tokens | memory 策略消耗的上下文 token |
| token_cost | 完成同一批任务的 token 成本 |
| failure_type | 规划错、工具错、检索错、格式错、幻觉错等错误类型 |

## 可以继续扩展的方向

1. 接入真实 teacher model，生成更高质量 synthetic trajectories。
2. 加入 LLM-as-Judge，对正确性、完整性、可执行性进行二次评分。
3. 加入 real/synthetic mixture ablation，分析合成数据比例对效果的影响。
4. 加入 recursive synthetic data 实验，观察 model collapse 和多样性下降。
5. 加入 verifier rerank、best-of-N、self-consistency 等 test-time scaling 实验。
6. 接入 LongBench、RULER 或自定义长上下文 benchmark。
7. 在远程服务器完成 QLoRA SFT，并把训练曲线和评测结果写入报告。

## 简历写法

项目名称可以写：

> Agentic Mid-training Simulation Lab：面向 Agentic Foundation Model 的合成数据、课程学习与长上下文评测平台

简历 bullet 示例：

- 构建 Agentic Mid-training Simulation Lab，覆盖 seed task 生成、synthetic trajectory、质量过滤、课程学习采样、LoRA/QLoRA 训练配置与自动化评测报告。
- 设计 planning、tool-use、reflection、long-context QA 等 agentic synthetic data 格式，并实现结构完整性、工具对齐、工具覆盖率和近重复过滤机制。
- 实现 curriculum sampler，按照任务难度、上下文长度和工具复杂度分阶段组织训练数据，用于对比 baseline SFT、curriculum SFT 和 long-context SFT。
- 搭建长上下文 memory benchmark，对比 full、sliding、summary、retrieval、hybrid 策略在 recall 和 token budget 上的差异。
- 构建 tool-use replay 评测框架，支持 SQL、file search、Python arithmetic 等工具调用验证，统计 tool-call success rate、平均工具步数和失败类型。

## 当前状态

当前仓库已经具备：

- 可运行 CLI。
- 可离线生成的 mock synthetic data。
- 数据质量过滤。
- curriculum sampler。
- tool-use replay。
- long-context memory evaluation。
- Markdown 实验报告生成。
- GitHub Actions 自动测试。
- 远程 LoRA/QLoRA 配置模板。

它的定位是一个可以继续扩展的研究工程底座，而不是一次性的展示页面。后续只要接入真实 teacher model 和远程 GPU 训练结果，就可以逐步升级成更完整的 Agentic Foundation Model mid-training mini-lab。

