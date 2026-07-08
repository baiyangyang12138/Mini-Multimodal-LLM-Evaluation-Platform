"""文本生成任务指标。

生成题不像选择题那样只有一个选项，所以需要更宽松的指标：
- exact_match：标准化后完全一致。
- rouge_l：看最长公共子序列，衡量回答和答案的重合程度。
- llm_as_judge：这里是一个简化版，不真正调用 LLM，只做规则判断。
"""

from __future__ import annotations

import re


def normalize_text(text: str) -> str:
    """统一文本格式：小写、去标点、合并空格。"""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff\s]+", "", text)
    return re.sub(r"\s+", " ", text)


def exact_match(prediction: str, answer: str) -> float:
    """完全匹配。最严格，但也最容易因为格式差一点而判错。"""
    return float(normalize_text(prediction) == normalize_text(answer))


def rouge_l(prediction: str, answer: str) -> float:
    """计算 ROUGE-L 的简化版 F1 分数。

    ROUGE-L 关注预测答案和标准答案之间的最长公共子序列。
    分数越接近 1，说明重合越高。
    """
    pred_tokens = normalize_text(prediction).split()
    ans_tokens = normalize_text(answer).split()
    if not pred_tokens or not ans_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ans_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ans_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def llm_as_judge(prediction: str, answer: str) -> float:
    """LLM-as-Judge 的简化占位实现。

    真正的 LLM-as-Judge 会再调用一个强模型来判断回答是否正确。
    为了让项目离线可跑，这里先用规则模拟：
    - 完全一致：1.0
    - 标准答案包含在回答里：0.8
    - 有少量词重合：0.5
    - 基本无关：0.0
    """
    pred = normalize_text(prediction)
    gold = normalize_text(answer)
    if pred == gold:
        return 1.0
    if gold and gold in pred:
        return 0.8
    overlap = set(pred.split()) & set(gold.split())
    return 0.5 if overlap else 0.0


def _lcs_length(a: list[str], b: list[str]) -> int:
    """动态规划计算最长公共子序列长度。

    这是 ROUGE-L 的核心。你可以先把它当成一个工具函数：
    输入两个词列表，输出它们按顺序能对上的最长长度。
    """
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, token_a in enumerate(a, start=1):
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                table[i][j] = table[i - 1][j - 1] + 1
            else:
                table[i][j] = max(table[i - 1][j], table[i][j - 1])
    return table[-1][-1]
