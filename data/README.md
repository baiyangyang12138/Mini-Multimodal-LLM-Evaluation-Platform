# Data Directory

这个目录保存评测数据。

- `text_eval.jsonl`：文本任务样本。
- `image_eval.jsonl`：图片问答样本。
- `audio_eval.jsonl`：音频识别样本。
- `assets/`：图片、音频等资源目录。

JSONL 文件不能写注释，因为 JSON 语法不支持注释。每一行都必须是一个合法 JSON 对象。

新增数据时，可以复制下面的格式：

```json
{"id":"sample_001","modality":"text","question":"问题","image_path":null,"audio_path":null,"answer":"答案","task_type":"multi_choice"}
```
