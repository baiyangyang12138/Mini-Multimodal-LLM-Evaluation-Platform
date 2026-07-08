"""失败案例自动归因。

评测不仅要知道“错了多少”，还要知道“为什么错”。
这个文件用一些简单规则，把失败样例分成：
答非所问、格式错误、拒答、幻觉、计算错误、识别错误。

真实项目里可以把这里升级成更强的规则系统，甚至调用 LLM 做自动归因。
"""

from __future__ import annotations

import re

from src.metrics.classification import extract_choice
from src.metrics.generation import normalize_text


ERROR_TYPES = [
    "答非所问",
    "格式错误",
    "拒答",
    "幻觉",
    "计算错误",
    "识别错误",
]


def classify_error(question: str, prediction: str, answer: str, task_type: str, modality: str) -> str:
    """根据问题、预测、答案、任务类型判断错误类别。"""
    pred = prediction.strip()
    normalized = normalize_text(pred)

    # 空回答通常算拒答。
    if not pred:
        return "拒答"
    if _is_refusal(normalized):
        return "拒答"

    # 选择题要求输出 A/B/C/D。如果模型说一大段但没给选项，就是格式错误。
    if task_type == "multi_choice" and extract_choice(pred) not in {"A", "B", "C", "D"}:
        return "格式错误"

    # 如果题目看起来是数学题，并且答案数字不对，归为计算错误。
    if _looks_like_math(question) and _contains_number(answer) and normalize_text(answer) != normalized:
        return "计算错误"

    # 图片和音频任务失败时，通常先粗略归为识别错误。
    if modality in {"image", "audio"}:
        return "识别错误"

    # 如果回答里出现很多标准答案没有的信息，粗略认为可能是幻觉。
    if _has_unsupported_specific_claim(pred, answer):
        return "幻觉"
    return "答非所问"


def _is_refusal(text: str) -> bool:
    """判断模型是否在拒答或表示不知道。"""
    markers = ["cannot", "cant", "unable", "not sure", "i do not know", "无法", "不能", "不知道"]
    return any(marker in text for marker in markers)


def _looks_like_math(question: str) -> bool:
    """粗略判断题目里是否包含四则运算。"""
    return bool(re.search(r"\d+\s*[\+\-\*/]\s*\d+", question))


def _contains_number(text: str) -> bool:
    """判断文本里是否包含数字。"""
    return bool(re.search(r"\d+", text))


def _has_unsupported_specific_claim(prediction: str, answer: str) -> bool:
    """粗略判断模型回答是否包含过多额外信息。"""
    pred_tokens = set(normalize_text(prediction).split())
    answer_tokens = set(normalize_text(answer).split())
    return len(pred_tokens - answer_tokens) >= 5
