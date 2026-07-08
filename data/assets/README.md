# Demo Assets

这个目录用来存放图片和音频文件。

当前默认的 `DemoRuleModel` 为了离线可跑，并不会真的读取图片或音频内容，而是读取文件名：

- `red_square.png` 可以让 demo 模型识别到 `red` 或 `square`
- `hello_world.wav` 可以让 demo 模型输出 `hello world`

如果后续接入真实多模态模型，请把真实图片、音频放到这个目录，并在 JSONL 数据文件中填写正确路径。
