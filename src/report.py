"""报告生成。

评测结束后，本项目会生成两种方便查看的报告：
- report.md：Markdown 文本报告，适合放进 GitHub 或简历项目说明。
- dashboard.html：静态 HTML 页面，双击就能打开看结果。
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd


def write_report(path: str | Path, summary: pd.DataFrame, errors: list[dict[str, Any]]) -> None:
    """写 Markdown 报告。"""
    lines = [
        "# Mini Multimodal LLM Evaluation Report",
        "",
        "## Overall Scores",
        "",
    ]
    if summary.empty:
        lines.append("No evaluation results.")
    else:
        # 不依赖 pandas.to_markdown，避免新手环境里缺少 tabulate 依赖。
        lines.append(_dataframe_to_markdown(summary))
    lines.extend(["", "## Error Analysis", ""])
    if errors:
        # Counter 用来统计每种错误类型出现了几次。
        counts = Counter(item["error_type"] for item in errors)
        for error_type, count in counts.most_common():
            lines.append(f"- {error_type}: {count}")
    else:
        lines.append("No failed samples in this run.")
    lines.extend(["", "## Key Outputs", "", "- `model_score.csv`: aggregated scores", "- `error_cases.jsonl`: failed samples with error categories", "- `predictions.csv`: sample-level model outputs"])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def write_dashboard(path: str | Path, summary: pd.DataFrame, errors: list[dict[str, Any]]) -> None:
    """写一个简单 HTML 仪表盘。"""
    score_table = summary.to_html(index=False, classes="table") if not summary.empty else "<p>No data.</p>"

    # 只展示前 20 条失败案例，避免页面过长。
    error_rows = "\n".join(
        f"<li><strong>{item['error_type']}</strong>: {item['sample_id']} - {item['prediction']}</li>"
        for item in errors[:20]
    ) or "<li>No failed samples.</li>"
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Mini Multimodal Eval Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; color: #1f2933; }}
    h1, h2 {{ margin-bottom: 12px; }}
    .table {{ border-collapse: collapse; width: 100%; margin-bottom: 28px; }}
    .table th, .table td {{ border: 1px solid #d7dde5; padding: 8px 10px; text-align: left; }}
    .table th {{ background: #f3f6f9; }}
    .panel {{ border: 1px solid #d7dde5; border-radius: 8px; padding: 16px; margin-bottom: 20px; }}
  </style>
</head>
<body>
  <h1>Mini Multimodal Eval Dashboard</h1>
  <div class="panel">
    <h2>Model Scores</h2>
    {score_table}
  </div>
  <div class="panel">
    <h2>Error Cases</h2>
    <ul>{error_rows}</ul>
  </div>
</body>
</html>
"""
    Path(path).write_text(html, encoding="utf-8")


def _dataframe_to_markdown(frame: pd.DataFrame) -> str:
    """把 DataFrame 转成 Markdown 表格。"""
    columns = [str(column) for column in frame.columns]
    rows = []
    rows.append("| " + " | ".join(columns) + " |")
    rows.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in frame.iterrows():
        values = [str(row[column]) for column in frame.columns]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)
