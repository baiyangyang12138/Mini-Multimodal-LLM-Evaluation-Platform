"""Streamlit 可视化页面入口。

这个文件负责提供一个简单网页，让你不用敲命令也能触发评测、
查看模型分数、逐样本预测结果和失败案例。

运行方式：

    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.evaluator import run_evaluation


# 设置网页标题和宽屏布局。
st.set_page_config(page_title="Mini Multimodal Eval", layout="wide")
st.title("Mini Multimodal LLM Evaluation Platform")

# 侧边栏放“运行评测”的参数。
# 目前只暴露最常用的两个：输出目录、模型名。
with st.sidebar:
    st.header("Evaluation")
    output_dir = st.text_input("Output directory", "results")
    selected_models = st.text_input("Model names", "demo_rule_model")
    run_clicked = st.button("Run evaluation", type="primary")

if run_clicked:
    # 用户可以输入多个模型名，用英文逗号分隔。
    # 例如：demo_rule_model,openai_gpt_4o_mini
    names = [name.strip() for name in selected_models.split(",") if name.strip()]
    with st.spinner("Running evaluation..."):
        paths = run_evaluation(output_dir=output_dir, model_names=names or None)
    st.success("Evaluation finished.")
    st.json({key: str(value) for key, value in paths.items()})

# 页面下半部分读取输出目录里的结果文件。
# 如果还没运行过评测，就显示提示信息。
score_path = Path(output_dir) / "model_score.csv"
prediction_path = Path(output_dir) / "predictions.csv"
error_path = Path(output_dir) / "error_cases.jsonl"

if score_path.exists():
    st.subheader("Model Scores")
    scores = pd.read_csv(score_path)
    st.dataframe(scores, use_container_width=True)

    # score 是每个任务的最终正确率/通过率，这里画成柱状图，便于快速比较。
    if "score" in scores:
        st.bar_chart(scores.set_index("dataset")["score"])
else:
    st.info("Run an evaluation to generate model scores.")

if prediction_path.exists():
    st.subheader("Predictions")
    st.dataframe(pd.read_csv(prediction_path), use_container_width=True)

if error_path.exists():
    st.subheader("Error Cases")
    # error_cases.jsonl 是一行一个 JSON；这里先直接显示前 20 条，后面可以再做成表格。
    errors = [line for line in error_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    st.code("\n".join(errors[:20]) or "No failed samples.")
