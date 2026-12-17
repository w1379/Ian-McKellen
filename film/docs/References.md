# 素材与表演参考

本片在同一套头雕上制作表演，两个说话者使用独立设计的合成声线。演员本人没有参与录音。采访影像与模型权重不随仓库分发。

## 人物与场景

| 材料 | 片中用途 |
| --- | --- |
| [人物](../../docs/portrait.md) | `build.py` 写出的头雕、头盔及表情控制。影片另外构建长颈、上身、披风、风与雨后细节 |
| [爱丁堡老城](../../docs/sets.md) | `inputs/Waverley.blend` 提供桥面、石墙、车辆、建筑与天际线 |
| [《吞食者》](../../docs/sets.md) | `inputs/Devourer.blend` 提供地球、云壳、受损地表、钢环、索系与工业照明。没有沿用原片音乐 |

两座布景按固定版本在本机构建。[来源与许可](../../THIRD_PARTY.md)列出署名与改动。[服装资料](Wardrobe.md)另列裁缝、材质和造型参考。

## 表演研究

- [CBS 的双人采访](https://www.cbsnews.com/video/from-the-archives-sir-patrick-stewart-and-sir-ian-mckellen/) 用于观察说话、倾听、换气、说笑和收住笑意。主要观察约 2 分 43 秒、3 分 36 秒、4 分 54 秒、6 分 05 秒及 7 分 35 秒前后的片段。比较时尽量扣除镜头和整个头部的运动。
- 使用 [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python) 取得面部区域的位置，配合双向图像跟踪测量局部速度。用 [wav2vec2 TIMIT phoneme](https://huggingface.co/vitouphy/wav2vec2-xls-r-300m-timit-phoneme) 协助检查部分辅音和元音的落点。表演曲线由本片代码生成。
- [VoxCPM](https://github.com/OpenBMB/VoxCPM) 用于台词试录和选角，采用 VoxCPM2 设计的两种英国英语声线。角色的年龄、音色、停顿与情绪按剧情设定。没有把采访录音拼入对白，也没有使用演员声音克隆。实际剪辑从 `film/source_audio` 中选定的 17 个 WAV 文件开始。

## 光照与声音

天空环境使用 Poly Haven 的 [Citrus Orchard Road](https://polyhaven.com/a/citrus_orchard_road) 和 [Industrial Sunset](https://polyhaven.com/a/industrial_sunset) 两份 8K 纯天空环境图，来自其 [CC0 素材库](https://polyhaven.com/license)。天空的局部形状和光照经过本片的云层、雾和投影程序调整。

声音素材包括 BigSoundBank 的 23 份 CC0 录音，剪为 25 个片段。逐条作者、链接、选择区间、采样率与校验值见 [Sources.json](../assets/foley/Sources.json)。剪辑位置、处理方式与示例见 [Sound.md](Sound.md)。片头的日常交通、停步、金属受力与黑场余响均按本片时间线重组。

图像、声音和观测量的文件清单见[输入摘要](../../docs/inputs.json)。
