"""Qwen 模型接入。

通义千问的 compatible-mode 接口和 OpenAI chat completions 很像，
所以这里直接继承 OpenAIModel，不重复写 HTTP 调用逻辑。
真正的差异通过 configs/models.yaml 里的 base_url、model、api_key_env 控制。
"""

from __future__ import annotations

from src.models.openai_model import OpenAIModel


class QwenModel(OpenAIModel):
    """Qwen models exposed through an OpenAI-compatible endpoint."""
