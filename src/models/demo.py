"""离线演示模型。

DemoRuleModel 不调用任何真实大模型，而是用简单规则“假装回答”。
它的作用是让你在没有 API key、没有显卡、没有下载模型的情况下，也能跑通完整评测流程。

注意：它不是为了追求高分，而是为了验证工程链路是否正常。
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from src.models.base import BaseModel, ModelResponse


class DemoRuleModel(BaseModel):
    """用规则回答问题的离线基线模型。"""

    def generate(
        self,
        question: str,
        image_path: str | None = None,
        audio_path: str | None = None,
        task_type: str | None = None,
    ) -> ModelResponse:
        # time.perf_counter() 用来精确统计耗时。
        start = time.perf_counter()
        text = self._answer(question, image_path, audio_path, task_type)
        latency = time.perf_counter() - start

        # Demo 模型没有真实 token 价格，这里只做一个粗略 token 数统计。
        return ModelResponse(
            text=text,
            latency=latency,
            prompt_tokens=len(question.split()),
            completion_tokens=len(text.split()),
            cost=0.0,
        )

    def _answer(
        self,
        question: str,
        image_path: str | None,
        audio_path: str | None,
        task_type: str | None,
    ) -> str:
        """根据任务类型返回一个简单答案。

        真实模型会把问题发给 API 或本地模型推理；
        Demo 模型只是根据题目文字、文件名做规则判断。
        """
        normalized = question.lower()

        # 文本选择题：返回 A/B/C/D。
        if task_type == "multi_choice":
            if "capital of france" in normalized:
                return "B"
            if "largest number" in normalized:
                return "B"
            return "A"

        # 文本生成题：这里演示一个简单加法题。
        if task_type == "generation":
            numbers = [int(x) for x in re.findall(r"\d+", question)]
            if "12 + 8" in normalized and len(numbers) >= 2:
                return str(sum(numbers[:2]))
            return "I cannot determine the answer."

        # 图片问答：为了离线可跑，Demo 模型不真正读图片，只读文件名。
        # 例如 data/assets/red_square.png 的文件名里有 red 和 square。
        if task_type == "image_qa" and image_path:
            stem = Path(image_path).stem.lower()
            for token in ("red", "blue", "green", "circle", "square", "triangle"):
                if token in stem:
                    return token

        # 音频 ASR：同样不真正读音频，只把文件名转成文本。
        # hello_world.wav -> hello world
        if task_type == "asr" and audio_path:
            stem = Path(audio_path).stem.replace("_", " ")
            return stem
        return "I do not know."
