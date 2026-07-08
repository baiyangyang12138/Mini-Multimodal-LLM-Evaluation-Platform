"""语音识别指标。

ASR 任务的模型输出是一段转写文本，常用指标：
- CER：Character Error Rate，字错误率。
- WER：Word Error Rate，词错误率。

这两个指标都是“越低越好”，0 表示完全正确。
"""

from __future__ import annotations

from src.metrics.generation import normalize_text


def cer(prediction: str, answer: str) -> float:
    """计算字错误率。英文里会去掉空格后按字符比较。"""
    pred = normalize_text(prediction).replace(" ", "")
    gold = normalize_text(answer).replace(" ", "")
    if not gold:
        return 0.0 if not pred else 1.0
    return _edit_distance(pred, gold) / len(gold)


def wer(prediction: str, answer: str) -> float:
    """计算词错误率，按空格切词后比较。"""
    pred = normalize_text(prediction).split()
    gold = normalize_text(answer).split()
    if not gold:
        return 0.0 if not pred else 1.0
    return _edit_distance(pred, gold) / len(gold)


def _edit_distance(a, b) -> int:
    """编辑距离：把 a 变成 b 至少需要几次插入、删除、替换。

    CER/WER 的本质都是 edit_distance / 标准答案长度。
    """
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            cost = 0 if item_a == item_b else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]
