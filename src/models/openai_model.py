"""OpenAI-compatible API 模型接入。

很多大模型服务都兼容 OpenAI 的 /chat/completions 接口格式。
这个类负责：

1. 从环境变量读取 API key。
2. 把文字、图片路径打包成请求 payload。
3. 发送 HTTP 请求。
4. 把 API 返回转成统一的 ModelResponse。

QwenModel 也复用这个类，因为通义千问兼容 OpenAI 风格接口。
"""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from typing import Any

import requests

from src.models.base import BaseModel, ModelResponse


class OpenAIModel(BaseModel):
    """OpenAI-compatible chat completion model."""

    def generate(
        self,
        question: str,
        image_path: str | None = None,
        audio_path: str | None = None,
        task_type: str | None = None,
    ) -> ModelResponse:
        # start 用于统计 API 请求总耗时。
        start = time.perf_counter()
        try:
            payload = self._build_payload(question, image_path, audio_path)
            headers = self._headers()
            base_url = self.config.get("base_url", "https://api.openai.com/v1").rstrip("/")

            # 这里直接调用 OpenAI-compatible 的 chat completions 接口。
            # requests.post 可能因为网络、key、额度等原因失败，所以外层用 try/except 包住。
            response = requests.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=float(self.config.get("timeout", 60)),
            )
            response.raise_for_status()
            raw = response.json()
            usage = raw.get("usage", {})
            text = raw["choices"][0]["message"]["content"]
            latency = time.perf_counter() - start
            return ModelResponse(
                text=text,
                latency=latency,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                cost=self._estimate_cost(usage),
                raw=raw,
            )
        except Exception as exc:
            # 不让一次模型失败拖垮整个评测；错误会进入 predictions.csv 的 error_message。
            return ModelResponse(text="", latency=time.perf_counter() - start, error=str(exc))

    def _headers(self) -> dict[str, str]:
        # api_key_env 来自 configs/models.yaml，例如 OPENAI_API_KEY。
        # 你需要在系统环境变量里配置真实 key。
        key = os.getenv(self.config.get("api_key_env", "OPENAI_API_KEY"), "")
        return {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def _build_payload(
        self,
        question: str,
        image_path: str | None,
        audio_path: str | None,
    ) -> dict[str, Any]:
        """构造 API 请求体。

        content 里先放文本问题；如果有图片，再追加 image_url。
        音频这里先简化为文件路径文本，后续可以扩展为真正的音频上传/转写。
        """
        content: list[dict[str, Any]] = [{"type": "text", "text": question}]
        if image_path:
            content.append({"type": "image_url", "image_url": {"url": self._image_data_url(image_path)}})
        if audio_path:
            content.append({"type": "text", "text": f"Audio file path: {audio_path}"})
        return {
            "model": self.config["model"],
            "messages": [{"role": "user", "content": content}],
            "temperature": float(self.config.get("temperature", 0.0)),
        }

    def _image_data_url(self, image_path: str) -> str:
        """把本地图片编码成 data URL，便于直接传给视觉模型。"""
        path = Path(image_path)
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        data = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:{mime};base64,{data}"

    def _estimate_cost(self, usage: dict[str, Any]) -> float:
        """按 token 数估算费用。

        价格可以在 configs/models.yaml 里配置：
        input_price_per_1m / output_price_per_1m。
        不配置时默认 0，避免新手一运行就被费用逻辑卡住。
        """
        input_price = float(self.config.get("input_price_per_1m", 0.0))
        output_price = float(self.config.get("output_price_per_1m", 0.0))
        return (
            usage.get("prompt_tokens", 0) * input_price
            + usage.get("completion_tokens", 0) * output_price
        ) / 1_000_000
