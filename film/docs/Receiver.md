# 查尔斯的声音

埃里克在开阔的桥面上，查尔斯靠近听者右耳。保持第一句的亲切感，才能让笑声中断后的静默有分量。最终混音采用 **wide**。单听剪辑工程里的 `Sound/Charles.wav` 能听到接收端的全部处理。它与埃里克的近场人声共用时间原点。

## 表演剪辑

[dialogue.py](../src/dialogue.py) 用两种独立设计的英文声线处理台词。第 13 秒附近保留 `alts/4d` 中放慢的一声 “Erik…”，转到同一声线另一条录音 `fright/p17` 中一口气说完的 “Please tell me that's you.”。发音起点相隔约 0.73 秒。保留原话里的呼吸与重音，具体裁剪、播放速度和推子留在脚本里。查尔斯说 “Look up.” 时短暂收低听筒，让最后两步鞋声接过节奏。

## 接收端

[receiver.py](../src/receiver.py) 从七个片段重建近讲声，用带通、动态和齿音控制模拟话筒。随后通过 FFmpeg 做一次 AMR 编解码，补偿固定延迟，再处理扬声器、短反射和双耳方位。声音中的起伏来自台词本身。无需联网。

| 模式 | 编码 | 编解码补偿，48 kHz 采样点 | 默认声像 |
| --- | --- | ---: | ---: |
| wide | AMR-WB，16 kHz，19.85 kb/s | 285 | +0.143 |
| line | AMR-NB，8 kHz，12.2 kb/s | 240 | +0.184 |
| room | 保留空间声 | 0 | 按原声像 |

宽带使用 `libvo_amrwbenc`，窄带使用 `libopencore_amrnb`。在完成一次声音重建后，可另存试混。下面的命令从仓库根目录执行。

```powershell
.venv/Scripts/python.exe film/src/mix.py --out work/OtherLink --link line
```

在 [mix.py](../src/mix.py) 的 `get()` 中，传入 `receiver.charles` 的 `pan` 可设为零或负值。设为负值时听筒移到左边。`body_db` 调节 362 Hz，`presence_db` 调节 2.48 kHz，`trim_db` 调整整条轨。保留故事里的沉默时，可先单听第 12–17 秒和 42–46 秒，再用双声道总混音确认距离和衔接。

## 同步复核

逐段核对了两版听筒与干声在 1.5–3.1 kHz 的互相关峰。两种模式七段对白的峰偏移均为 0。完整交付文件的 PCM、AAC 和 Blender 混音另由 [conform.py](../src/conform.py) 回读。
