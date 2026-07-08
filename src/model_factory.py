"""模型工厂。

配置文件里只写 type: demo / openai / qwen / local_hf。
评测器不应该自己写一堆 if 来创建模型，所以统一交给 build_model()。

这种写法叫“工厂函数”：输入配置，输出一个已经创建好的模型对象。
"""

from __future__ import annotations

from typing import Any

from src.models import DemoRuleModel, LocalHFModel, OpenAIModel, QwenModel, BaseModel


def build_model(config: dict[str, Any]) -> BaseModel:
    """根据配置创建模型实例。"""
    model_type = config.get("type")
    name = config.get("name", model_type)

    # name 和 type 是工厂自己用的字段，剩余字段传给具体模型。
    # 例如 OpenAIModel 会收到 model、base_url、api_key_env 等参数。
    kwargs = {key: value for key, value in config.items() if key not in {"name", "type"}}

    if model_type == "demo":
        return DemoRuleModel(name=name, **kwargs)
    if model_type == "openai":
        return OpenAIModel(name=name, **kwargs)
    if model_type == "qwen":
        return QwenModel(name=name, **kwargs)
    if model_type == "local_hf":
        return LocalHFModel(name=name, **kwargs)

    # 配置里写了未知 type 时，主动报错，方便定位问题。
    raise ValueError(f"Unsupported model type: {model_type}")
