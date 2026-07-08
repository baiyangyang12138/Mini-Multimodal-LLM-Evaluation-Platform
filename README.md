# Mini Multimodal LLM Evaluation Platform

这是一个轻量版“多模态大模型评测平台”。你可以把它理解成一个自动化评测小系统：

1. 读取评测数据。
2. 调用模型回答问题。
3. 自动算分。
4. 找出失败样例。
5. 生成评测报告。

项目参考了 `lmms-eval`、`VLMEvalKit`、`OpenCompass` 的思想，但没有直接复制它们，而是做成适合个人项目展示和实习简历讲解的 Mini 版本。

## 你需要先知道的概念

- 模型：被评测的大模型，比如 OpenAI、Qwen、本地 HuggingFace 模型。
- 数据集：一批题目和标准答案，本项目用 JSONL 文件保存。
- 指标：判断模型答得好不好的规则，比如 accuracy、ROUGE、WER。
- 失败案例：模型答错的样本，本项目会自动给它们分错误类型。
- 报告：评测结束后生成的 CSV、JSONL、Markdown、HTML 文件。

## 项目如何运行

最简单的运行方式：

```bash
python run_eval.py --models demo_rule_model
```

这条命令会使用离线 demo 模型跑完整流程，不需要 API key，也不需要下载大模型。

如果你想打开网页界面：

```bash
streamlit run app.py
```

如果提示没有 `streamlit`，先安装依赖：

```bash
pip install -r requirements.txt
```

## 运行后会发生什么

运行 `python run_eval.py --models demo_rule_model` 后，程序会做这些事：

1. 读取 `configs/models.yaml`，找到 `demo_rule_model`。
2. 读取 `configs/datasets.yaml`，找到文本、图片、音频三个示例数据集。
3. 读取 `data/*.jsonl` 里的每条样本。
4. 调用 `DemoRuleModel.generate()` 生成回答。
5. 根据 `task_type` 选择对应指标。
6. 把每条样本结果写入 `results/predictions.csv`。
7. 把聚合分数写入 `results/model_score.csv`。
8. 把失败样例写入 `results/error_cases.jsonl`。
9. 生成 `results/report.md` 和 `results/dashboard.html`。

## 文件作用总览

```text
.
├── configs/                 配置文件目录
│   ├── models.yaml          配置要评测哪些模型
│   ├── datasets.yaml        配置要评测哪些数据集
│   └── metrics.yaml         说明每类任务使用哪些指标
├── data/                    示例评测数据目录
│   ├── text_eval.jsonl      文本评测样本
│   ├── image_eval.jsonl     图片问答评测样本
│   ├── audio_eval.jsonl     音频 ASR 评测样本
│   └── assets/              图片、音频等多媒体资源目录
├── src/                     核心代码目录
│   ├── models/              模型接入层
│   ├── datasets/            数据集读取层
│   ├── metrics/             指标计算层
│   ├── evaluator.py         评测主流程
│   ├── error_analysis.py    失败案例分类
│   ├── model_factory.py     根据配置创建模型
│   └── report.py            生成报告
├── app.py                   Streamlit 网页入口
├── run_eval.py              命令行入口
├── requirements.txt         Python 依赖
├── .gitignore               Git 忽略规则
└── README.md                项目说明文档
```

## 每个核心文件具体做什么

`run_eval.py`

命令行入口。你运行 `python run_eval.py --models demo_rule_model` 时，程序就是从这里开始的。它负责读取命令行参数，然后调用 `src/evaluator.py` 里的 `run_evaluation()`。

`app.py`

网页入口。用 Streamlit 做了一个简单页面，可以点击按钮运行评测，也可以查看模型分数、预测结果和失败案例。

`src/evaluator.py`

项目最核心的文件。它负责完整评测流程：读配置、加载模型、读取数据、调用模型、计算指标、收集失败案例、生成输出文件。

`src/model_factory.py`

模型工厂。它根据 `configs/models.yaml` 中的 `type` 字段创建对应模型。例如 `type: demo` 会创建 `DemoRuleModel`，`type: openai` 会创建 `OpenAIModel`。

`src/error_analysis.py`

失败案例分析。模型答错后，这里会根据规则把错误分为：答非所问、格式错误、拒答、幻觉、计算错误、识别错误。

`src/report.py`

报告生成。负责生成 `report.md` 和 `dashboard.html`。

`src/models/base.py`

模型统一接口。定义了 `BaseModel` 和 `ModelResponse`。所有模型都必须实现同一个 `generate()` 方法，这样评测器不用关心具体模型来自哪里。

`src/models/demo.py`

离线演示模型。它不调用真实大模型，而是用简单规则生成答案，方便第一次跑通项目。

`src/models/openai_model.py`

OpenAI-compatible API 模型。它可以调用兼容 OpenAI 接口格式的模型服务。

`src/models/qwen_model.py`

Qwen 模型。由于 Qwen 的 compatible-mode 接口和 OpenAI 风格很像，所以它继承 `OpenAIModel`。

`src/models/hf_model.py`

本地 HuggingFace 模型。用于演示如何接入本地模型，但真实运行可能需要下载模型权重和更多硬件资源。

`src/datasets/jsonl_dataset.py`

数据读取。把 JSONL 文件中的每一行样本读成 `EvalSample` 对象。

`src/metrics/classification.py`

选择题和简单问答指标。主要包括 `accuracy` 和 `answer_extraction`。

`src/metrics/generation.py`

文本生成指标。包括 `exact_match`、`rouge_l`、简化版 `llm_as_judge`。

`src/metrics/speech.py`

音频识别指标。包括 `CER` 和 `WER`。

`configs/models.yaml`

模型配置文件。你想加新模型，通常先改这里。

`configs/datasets.yaml`

数据集配置文件。你想加新评测集，通常先改这里。

`configs/metrics.yaml`

指标说明文件。当前主要用于说明不同任务推荐使用哪些指标。

`data/text_eval.jsonl`

文本评测样本，一行一个 JSON。包含选择题和生成题。

`data/image_eval.jsonl`

图片问答样本。当前 demo 模型为了离线可跑，只读取图片文件名，不真正看图片。

`data/audio_eval.jsonl`

音频识别样本。当前 demo 模型为了离线可跑，只读取音频文件名，不真正听音频。

`data/assets/README.md`

说明图片、音频文件应该放在哪里。

`requirements.txt`

项目依赖列表。用 `pip install -r requirements.txt` 安装。

`.gitignore`

告诉 Git 哪些文件不需要提交，比如缓存、虚拟环境、评测输出。

## 数据格式说明

每条样本是一行 JSON，例如：

```json
{
  "id": "sample_001",
  "modality": "text",
  "question": "Which option is correct?",
  "image_path": null,
  "audio_path": null,
  "answer": "A",
  "task_type": "multi_choice"
}
```

字段含义：

- `id`：样本编号。
- `modality`：模态，可选 `text`、`image`、`audio`。
- `question`：题目。
- `image_path`：图片路径，没有图片时为 `null`。
- `audio_path`：音频路径，没有音频时为 `null`。
- `answer`：标准答案。
- `task_type`：任务类型，比如 `multi_choice`、`generation`、`image_qa`、`asr`。

## 当前支持的指标

- 文本选择题：accuracy
- 文本生成题：exact match、ROUGE-L、简化版 LLM-as-Judge
- 图片问答：accuracy、answer extraction
- 音频 ASR：CER、WER
- 工程指标：latency、token cost、failure rate

## 输出文件怎么看

`results/model_score.csv`

模型总分表。适合看模型在每个数据集、每种任务上的整体表现。

`results/predictions.csv`

逐样本预测表。适合排查某个样本为什么对或错。

`results/error_cases.jsonl`

失败案例列表。每一行是一条失败样本，并带有错误类型。

`results/report.md`

Markdown 报告，可以直接放到 GitHub 页面中展示。

`results/dashboard.html`

静态网页报告，双击或用浏览器打开即可查看。

## demo_rule_model 在哪里

`demo_rule_model` 不是一个需要下载的本地模型文件，也不是一个模型权重目录。

它只是配置文件里的一个模型名字：

```yaml
- name: demo_rule_model
  type: demo
```

真实代码在：

```text
src/models/demo.py
```

也就是说，`demo_rule_model` 对应的是 `DemoRuleModel` 这个 Python 类。它用简单规则模拟模型回答，目的是让你不用 API key、不用显卡，也能先跑通整个评测流程。

## 如何接入真实 OpenAI-compatible 模型

1. 设置环境变量，例如 `OPENAI_API_KEY`。
2. 检查 `configs/models.yaml` 中的 `openai_gpt_4o_mini` 配置。
3. 运行：

```bash
python run_eval.py --models openai_gpt_4o_mini
```

## 如何接入 Qwen

1. 设置环境变量 `DASHSCOPE_API_KEY`。
2. 检查 `configs/models.yaml` 中的 `qwen_vl` 配置。
3. 运行：

```bash
python run_eval.py --models qwen_vl
```

## 如何新增一个模型

1. 在 `src/models/` 下新增一个模型文件。
2. 继承 `BaseModel`。
3. 实现 `generate()` 方法。
4. 在 `src/model_factory.py` 中注册这个模型类型。
5. 在 `configs/models.yaml` 中添加模型配置。

## 如何新增一个数据集

1. 新建一个 JSONL 文件，格式参考 `data/text_eval.jsonl`。
2. 在 `configs/datasets.yaml` 中添加数据集路径。
3. 确保每条样本都有 `id`、`modality`、`question`、`answer`、`task_type`。
4. 运行评测命令。

## 新手常见问题

### 为什么默认模型不是 OpenAI 或 Qwen？

因为真实 API 需要 key，也可能产生费用。默认的 `demo_rule_model` 可以离线跑通项目，适合第一次验证环境。

### 为什么图片和音频没有真实文件也能跑？

当前 demo 模型只读取文件名，不真正读取二进制图片和音频。接入真实多模态模型时，需要把真实文件放到 `data/assets/`。

### 为什么有些 demo 样本会失败？

这是故意保留的。项目需要展示错误案例分析，所以 demo 数据里有一些样本会进入 `error_cases.jsonl`。

### 为什么 JSONL 文件里没有注释？

JSON 标准不支持注释。如果在 JSONL 文件里加注释，程序读取时会报错。所以数据文件的解释写在 README 里。
