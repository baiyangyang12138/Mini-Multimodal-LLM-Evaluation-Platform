"""命令行入口文件。

你在终端里运行：

    python run_eval.py --models demo_rule_model

程序就会从这里开始执行，然后调用 src/evaluator.py 里的 run_evaluation()
完成“读配置 -> 加载数据 -> 调模型 -> 算指标 -> 生成报告”的完整流程。
"""

from __future__ import annotations

import argparse

from src.evaluator import run_evaluation


def main() -> None:
    # argparse 用来读取命令行参数。
    # 例如 --models demo_rule_model 会被解析到 args.models 里。
    parser = argparse.ArgumentParser(description="Run multimodal model evaluation.")
    parser.add_argument("--models", nargs="*", help="Optional model names from configs/models.yaml.")
    parser.add_argument("--model-config", default="configs/models.yaml")
    parser.add_argument("--dataset-config", default="configs/datasets.yaml")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    # 真正的评测逻辑不写在入口文件里，而是交给 run_evaluation()。
    # 这样命令行、网页 app.py、未来的接口服务都可以复用同一套评测核心。
    paths = run_evaluation(
        model_config_path=args.model_config,
        dataset_config_path=args.dataset_config,
        output_dir=args.output_dir,
        model_names=args.models,
    )
    # 打印输出文件位置，方便你评测后直接找到结果。
    print("Evaluation complete.")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    # Python 文件被直接运行时会进入这里。
    # 如果它被别的文件 import，则不会自动执行 main()。
    main()
