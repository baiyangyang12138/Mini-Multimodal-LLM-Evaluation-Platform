"""选择题和简单问答指标。

这里主要处理 accuracy：
- 如果标准答案是 A/B/C/D，就先从模型回答中提取选项。
- 如果不是选择题，就做文本标准化后完全匹配。
"""

from __future__ import annotations

import re


def normalize_answer(text: str) -> str:
    """统一大小写和空格，减少格式差异带来的误判。"""
    return re.sub(r"\s+", " ", text.strip().lower())


def extract_choice(text: str) -> str:
    """从模型回答里提取 A/B/C/D。

    模型可能回答 "The answer is B."，这个函数会提取出 B。
    如果提取不到，就退而求其次取第一个字符。
    """
    match = re.search(r"\b([A-D])\b", text.strip(), flags=re.IGNORECASE)
    return match.group(1).upper() if match else text.strip().upper()[:1]


def accuracy(prediction: str, answer: str) -> float:
    """计算准确率，单条样本正确返回 1.0，错误返回 0.0。"""
    pred = normalize_answer(prediction)
    gold = normalize_answer(answer)
    if len(gold) == 1 and gold.upper() in {"A", "B", "C", "D"}:
        return float(extract_choice(prediction) == gold.upper())
    return float(pred == gold)


def answer_extraction(prediction: str, answer: str) -> float:
    """答案抽取指标：标准答案是否出现在模型回答中。

    图片问答中，模型可能回答 "It is a red object."，
    标准答案是 "red"，这种情况也应视为能抽取到正确答案。
    """
    pred = normalize_answer(prediction)
    gold = normalize_answer(answer)
    return float(bool(gold) and gold in pred)
