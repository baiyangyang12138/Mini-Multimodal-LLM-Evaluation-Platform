"""指标模块导出文件。

把不同指标文件里的函数集中到这里，评测器只需要从 src.metrics 导入即可。
"""

from src.metrics.classification import accuracy, answer_extraction, extract_choice
from src.metrics.generation import exact_match, llm_as_judge, rouge_l
from src.metrics.speech import cer, wer

__all__ = [
    "accuracy",
    "answer_extraction",
    "extract_choice",
    "exact_match",
    "llm_as_judge",
    "rouge_l",
    "cer",
    "wer",
]
