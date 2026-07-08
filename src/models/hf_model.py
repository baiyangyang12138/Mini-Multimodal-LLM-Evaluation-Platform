"""本地 HuggingFace 模型接入。

这个类演示如何把本地模型也接入统一评测流程。
它使用 transformers.pipeline 做文本生成。

注意：本地模型通常需要下载权重，可能需要较大磁盘空间和显存。
所以默认评测不跑它，只在你明确指定 local_hf_demo 时才会加载。
"""

from __future__ import annotations

import time

from src.models.base import BaseModel, ModelResponse


class LocalHFModel(BaseModel):
    """Local HuggingFace text-generation model, loaded lazily."""

    def __init__(self, name: str, **config):
        super().__init__(name, **config)
        # 延迟加载：程序启动时不立刻加载大模型，第一次 generate() 时才加载。
        self._pipeline = None

    def generate(
        self,
        question: str,
        image_path: str | None = None,
        audio_path: str | None = None,
        task_type: str | None = None,
    ) -> ModelResponse:
        start = time.perf_counter()
        try:
            pipe = self._load_pipeline()
            prompt = self._format_prompt(question, image_path, audio_path)
            outputs = pipe(prompt, max_new_tokens=int(self.config.get("max_new_tokens", 128)))
            text = outputs[0]["generated_text"].replace(prompt, "").strip()
            return ModelResponse(text=text, latency=time.perf_counter() - start)
        except Exception as exc:
            # 本地模型可能因为没装 torch、没下载权重、显存不够而失败。
            # 这里捕获错误，保证评测流程能继续输出失败信息。
            return ModelResponse(text="", latency=time.perf_counter() - start, error=str(exc))

    def _load_pipeline(self):
        """第一次使用时加载 HuggingFace pipeline。"""
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline("text-generation", model=self.config["model_path"])
        return self._pipeline

    def _format_prompt(self, question: str, image_path: str | None, audio_path: str | None) -> str:
        """把多模态路径信息拼到 prompt 里。

        当前 LocalHFModel 是文本生成模型，不能真正看图/听音频。
        这里保留路径信息，方便未来替换成真正的多模态 HF 模型。
        """
        parts = [question]
        if image_path:
            parts.append(f"Image path: {image_path}")
        if audio_path:
            parts.append(f"Audio path: {audio_path}")
        return "\n".join(parts)
