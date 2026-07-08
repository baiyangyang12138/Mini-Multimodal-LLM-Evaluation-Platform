"""评测主流程。

这个文件是项目最核心的部分，可以把它理解为“评测流水线调度器”：

1. 读取 configs/models.yaml，知道要评测哪些模型。
2. 读取 configs/datasets.yaml，知道要评测哪些数据集。
3. 逐条样本调用模型生成答案。
4. 根据 task_type 选择合适指标打分。
5. 汇总成绩，并把失败案例交给 error_analysis.py 分类。
6. 写出 CSV、JSONL、Markdown、HTML 等报告文件。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.datasets import EvalSample, load_jsonl_dataset
from src.error_analysis import classify_error
from src.metrics import accuracy, answer_extraction, cer, exact_match, llm_as_judge, rouge_l, wer
from src.model_factory import build_model
from src.report import write_dashboard, write_report


def run_evaluation(
    model_config_path: str = "configs/models.yaml",
    dataset_config_path: str = "configs/datasets.yaml",
    output_dir: str = "results",
    model_names: list[str] | None = None,
) -> dict[str, Path]:
    """运行一次完整评测，并返回所有输出文件路径。

    参数说明：
    - model_config_path：模型配置文件路径。
    - dataset_config_path：数据集配置文件路径。
    - output_dir：评测结果输出目录。
    - model_names：只评测指定模型；如果是 None，则评测配置里的全部模型。
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # YAML 是一种适合写配置的文本格式。
    # 这里读出来后，models 和 datasets 都是普通 Python 列表/字典。
    models = _load_yaml(model_config_path)["models"]
    datasets = _load_yaml(dataset_config_path)["datasets"]

    # 如果用户指定了模型名，只保留这些模型。
    # 例如命令行 --models demo_rule_model 就只跑 demo_rule_model。
    if model_names:
        selected = set(model_names)
        models = [model for model in models if model["name"] in selected]

    # rows 保存每条样本的详细评测结果。
    # errors 只保存评测失败的样本，用来做错误分析。
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for model_cfg in models:
        # build_model() 会根据配置里的 type 创建对应模型对象。
        # 例如 type: demo -> DemoRuleModel。
        model = build_model(model_cfg)
        for dataset_cfg in datasets:
            for sample in load_jsonl_dataset(dataset_cfg["path"]):
                # 所有模型都统一调用 generate()。
                # 这就是 BaseModel 抽象接口带来的好处：评测器不用关心具体模型怎么实现。
                response = model.generate(
                    question=sample.question,
                    image_path=sample.image_path,
                    audio_path=sample.audio_path,
                    task_type=sample.task_type,
                )
                row = _score_sample(model.name, dataset_cfg["name"], sample, response)
                rows.append(row)
                if row["is_correct"] == 0:
                    errors.append(_build_error_case(row, sample))

    # detail 是逐样本结果；summary 是按模型/数据集/任务聚合后的结果。
    detail = pd.DataFrame(rows)
    summary = _summarize(detail)

    # 下面这些就是项目要求里的输出文件。
    detail_path = output / "predictions.csv"
    score_path = output / "model_score.csv"
    error_path = output / "error_cases.jsonl"
    report_path = output / "report.md"
    dashboard_path = output / "dashboard.html"

    detail.to_csv(detail_path, index=False, encoding="utf-8")
    summary.to_csv(score_path, index=False, encoding="utf-8")
    _write_jsonl(error_path, errors)
    write_report(report_path, summary, errors)
    write_dashboard(dashboard_path, summary, errors)
    return {
        "predictions": detail_path,
        "model_score": score_path,
        "error_cases": error_path,
        "report": report_path,
        "dashboard": dashboard_path,
    }


def _score_sample(model_name: str, dataset_name: str, sample: EvalSample, response) -> dict[str, Any]:
    """给单条样本打分。

    输入是一条数据样本和模型回答，输出是一行结构化结果。
    这行结果之后会进入 predictions.csv。
    """
    scores = _task_scores(sample.task_type, response.text, sample.answer)
    is_correct = _is_correct(sample.task_type, scores)
    return {
        "model": model_name,
        "dataset": dataset_name,
        "sample_id": sample.id,
        "modality": sample.modality,
        "task_type": sample.task_type,
        "question": sample.question,
        "answer": sample.answer,
        "prediction": response.text,
        "is_correct": is_correct,
        "latency": response.latency,
        "prompt_tokens": response.prompt_tokens,
        "completion_tokens": response.completion_tokens,
        "token_cost": response.cost,
        "failure": int(response.error is not None),
        "error_message": response.error or "",
        **scores,
    }


def _task_scores(task_type: str, prediction: str, answer: str) -> dict[str, float]:
    """根据任务类型选择指标。

    不同任务不能用同一个指标：
    - 选择题/图片问答通常看 accuracy。
    - 生成题看 exact match、ROUGE-L、简化版 LLM-as-Judge。
    - 语音识别看 CER/WER，越低越好。
    """
    if task_type == "multi_choice":
        return {"accuracy": accuracy(prediction, answer)}
    if task_type == "image_qa":
        return {"accuracy": accuracy(prediction, answer), "answer_extraction": answer_extraction(prediction, answer)}
    if task_type == "generation":
        return {
            "exact_match": exact_match(prediction, answer),
            "rouge_l": rouge_l(prediction, answer),
            "llm_as_judge": llm_as_judge(prediction, answer),
        }
    if task_type == "asr":
        return {"cer": cer(prediction, answer), "wer": wer(prediction, answer)}
    return {}


def _is_correct(task_type: str, scores: dict[str, float]) -> int:
    """把不同指标转换成统一的“是否正确”。

    这样 summary 里可以统一计算 score。
    注意：ASR 的 WER 是错误率，0 表示完全正确。
    """
    if task_type in {"multi_choice", "image_qa"}:
        return int(scores.get("accuracy", 0.0) >= 1.0)
    if task_type == "generation":
        return int(scores.get("exact_match", 0.0) >= 1.0 or scores.get("llm_as_judge", 0.0) >= 0.8)
    if task_type == "asr":
        return int(scores.get("wer", 1.0) == 0.0)
    return 0


def _summarize(detail: pd.DataFrame) -> pd.DataFrame:
    """把逐样本结果聚合成模型分数表。

    聚合维度是 model + dataset + modality + task_type。
    举例：demo_rule_model 在 text_eval 的 multi_choice 任务上有多少样本、平均分多少。
    """
    if detail.empty:
        return pd.DataFrame()
    metric_columns = ["accuracy", "answer_extraction", "exact_match", "rouge_l", "llm_as_judge", "cer", "wer"]
    available_metrics = [column for column in metric_columns if column in detail.columns]
    grouped = detail.groupby(["model", "dataset", "modality", "task_type"], dropna=False)
    summary = grouped.agg(
        samples=("sample_id", "count"),
        score=("is_correct", "mean"),
        avg_latency=("latency", "mean"),
        token_cost=("token_cost", "sum"),
        failure_rate=("failure", "mean"),
    ).reset_index()
    for metric in available_metrics:
        metric_frame = grouped[metric].mean().reset_index(name=metric)
        summary = summary.merge(metric_frame, on=["model", "dataset", "modality", "task_type"], how="left")
    return summary


def _build_error_case(row: dict[str, Any], sample: EvalSample) -> dict[str, Any]:
    """把失败样本整理成 error_cases.jsonl 里的一行。"""
    error_type = classify_error(sample.question, row["prediction"], sample.answer, sample.task_type, sample.modality)
    return {
        "model": row["model"],
        "dataset": row["dataset"],
        "sample_id": sample.id,
        "modality": sample.modality,
        "task_type": sample.task_type,
        "error_type": error_type,
        "question": sample.question,
        "answer": sample.answer,
        "prediction": row["prediction"],
    }


def _load_yaml(path: str | Path) -> dict[str, Any]:
    """读取 YAML 配置文件。"""
    with Path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """写 JSONL 文件：一行一个 JSON 对象，适合保存大量样本结果。"""
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
