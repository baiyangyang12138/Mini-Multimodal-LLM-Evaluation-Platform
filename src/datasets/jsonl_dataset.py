"""JSONL 数据集读取。

JSONL 的意思是 JSON Lines：一行就是一个 JSON 样本。
评测集常用这种格式，因为它简单、可追加、适合大规模数据。

本项目约定每条样本至少包含：
id、modality、question、image_path、audio_path、answer、task_type。
其他额外字段会放进 metadata，比如 choices。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class EvalSample:
    """评测样本的数据结构。

    dataclass 可以理解为“自动生成初始化方法的类”，适合保存结构化数据。
    """

    id: str
    modality: str
    question: str
    image_path: str | None
    audio_path: str | None
    answer: str
    task_type: str
    metadata: dict[str, Any]


def load_jsonl_dataset(path: str | Path) -> list[EvalSample]:
    """从 JSONL 文件读取所有样本。"""
    samples: list[EvalSample] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            # 跳过空行，避免数据文件末尾空行导致解析错误。
            if not line.strip():
                continue
            item = json.loads(line)

            # known 是平台标准字段；除此之外的字段都算 metadata。
            # 例如 text_eval.jsonl 里的 choices 会进入 metadata。
            known = {"id", "modality", "question", "image_path", "audio_path", "answer", "task_type"}
            samples.append(
                EvalSample(
                    id=item["id"],
                    modality=item["modality"],
                    question=item["question"],
                    image_path=item.get("image_path"),
                    audio_path=item.get("audio_path"),
                    answer=str(item["answer"]),
                    task_type=item["task_type"],
                    metadata={key: value for key, value in item.items() if key not in known},
                )
            )
    return samples
