"""模型统一接口。

评测平台会接入很多模型：OpenAI API、Qwen API、本地 HuggingFace 模型等。
如果每个模型的调用方式都直接写进 evaluator.py，代码会很乱。

所以这里定义一个 BaseModel 抽象类，规定所有模型都必须实现 generate() 方法。
评测器只调用 generate()，不用关心模型背后是 API 还是本地推理。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ModelResponse:
    """模型返回结果的统一格式。

    text：模型最终回答。
    latency：本次调用耗时，单位秒。
    prompt_tokens / completion_tokens：API 模型常用的 token 统计。
    cost：估算费用，默认 0。
    raw：保留原始返回，方便调试。
    error：如果调用失败，把错误信息放这里，而不是让程序直接崩掉。
    """

    text: str
    latency: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    raw: Any | None = None
    error: str | None = None


class BaseModel(ABC):
    """所有模型类的父类。"""

    def __init__(self, name: str, **config: Any) -> None:
        # name 是模型在配置文件里的名字，例如 demo_rule_model。
        self.name = name
        # config 保存模型的其他配置，例如 model、base_url、temperature。
        self.config = config

    @abstractmethod
    def generate(
        self,
        question: str,
        image_path: str | None = None,
        audio_path: str | None = None,
        task_type: str | None = None,
    ) -> ModelResponse:
        """生成模型回答。

        子类必须实现这个方法。评测器会把 question、image_path、audio_path、
        task_type 传进来，然后等待一个 ModelResponse。
        """
        raise NotImplementedError
