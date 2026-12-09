# 太鼓谱面生成器

在 AstrBot 管理面板中用本地 Transformer 生成太鼓谱面，预览并下载 UTF-8 TJA。插件内置首轮模型，用 CPU 推理。

## 在管理面板测试

1. 在 AstrBot 4.29.4 及以上的 4.x 版本中，通过插件管理上传 0.2.2 ZIP。源码安装可将 `astrbot_plugin_tja_generator` 目录放到 `data/plugins/`，在 AstrBot 环境安装 `requirements.txt` 中的依赖后加载。
2. 打开「太鼓谱面生成器 → 配置」，选择鬼（Oni）或里（Edit）、120～240 BPM 和 8 小节。旧版配置保存过其他小节数时，将它改为 8。曲名、难度、星级和偏移会写入谱头。
3. 在「模型参数」中选择局部压力、配色倾向和每小节细分。来源谱定数填 0 时使用未知定数，或填写 2.0～11.1 引导采样。种子默认每次随机，也可填写固定值复现。
4. 保存配置，从 WebUI 侧栏打开「TJA生成器」，点击「生成谱面」再「下载生成的 TJA」。修改配置后可点「重新检查」。页面也可单独下载空白模板。

可用 **180 BPM、鬼、8 小节、中压、偏复合、每小节 16 等分**开始测试。星级是手填的 TJA 标签，片段密度由局部压力引导。

带音频测试时，切换到「音频文件 + 参数和要求」，上传并选中一个 OGG、WAV、MP3、FLAC 或 M4A 文件。生成谱面使用手填的 BPM 和偏移，所选文件名写入 `WAVE`。试打时将原音频与 TJA 放在同一目录。

补充制谱要求用于核对备注。音频节拍分析、自然语言制谱和视频渲染待接入。视频播放效果参考 [OurTaikoView_Web](https://github.com/OurTaiko/OurTaikoView_Web)。

## 模型来源

`models/first8.onnx` 来自训练批次 `20261209-111400-first8`。`models/first8.json` 记录原权重和导出产物的 SHA-256。重新导出时，在训练环境装好 ONNX 和 ONNX Runtime，再执行以下命令。脚本使用该批次的训练源码快照，并对照原模型核验下一步音符的得分。

```powershell
python -B tools/export_model.py <模型项目路径> 20261209-111400-first8
```
