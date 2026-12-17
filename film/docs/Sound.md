# The Iron Ring · 桥头与钢环

开场能听到路面薄水、桥下车辆与鞋底滚动。查尔斯停下来时，一点金属松动的声音已经出现在近旁。片中没有配乐。地球进入画面后，声场由远处的大面积钢材承压接管，最后的余音留在黑场里。

## 交付混音

`Project/Sound` 下是 48 kHz、24 位立体声 WAV。每轨长 50 秒，起点是第 1 帧的第 0 个采样点，共 2,400,000 个采样帧。剪辑工程 `Cut.blend` 以单位增益并排播放十条分轨。另有 `Master.wav` 供单独播放或替换整个混音。将总轨和分轨同时播放会提高约 6 dB，容易削波。

- `Erik.wav` 和 `Charles.wav` 是各自的英文表演，查尔斯使用[宽带听筒](Receiver.md)。
- `Breath.wav` 是额外的呼吸与换气。台词本身的笑声、气息与嘴部噪声保留在对白中。
- 其余七轨见下表。交付的十条分轨已经带有推子和总增益，`Session.json` 记录取值。整体约 −19 LUFS，真峰值约 −1.63 dBTP。不同表计的响度读数约有 0.1 LU 的差异。

## 环境与音效

重建过程中，`film/work/sound` 保留推子之前的七条 32 位浮点 WAV。按表中内容混合会得到 `Effects.wav`。各轨带有空间反射与对白让位。单独归一化会改变远近关系。

| 文件 | 内容 |
| --- | --- |
| Street.wav | 湿路车流、桥下列车、远处鸥叫和桥面气流 |
| Runoff.wav | 路缘积水、下水口和零散的雨后滴水 |
| Boots.wav | 35 次鞋跟落地，另有鞋底滚动、蹭地与水膜声 |
| Cloak.wav | 肩头折痕、滞后于步伐的布面、风中翻卷的衣摆 |
| Pressure.wav | 地面振动、低频气压和两侧的空气扰动 |
| Steel.wav | 从身边栏杆的第一次异响，到远方钢结构大面积受力 |
| Tail.wav | 切黑前的断裂声、余振及黑场尾音 |

可选的 `--pcm24` 额外写出 `Effects24.wav`，这是加入三角分布抖动的 24 位 PCM 试听副本。独立音效的综合响度为 −27.3 LUFS，响度范围 17.5 LU，真峰值 −8.3 dBTP。混入对白后请按整片重新读表。

## 声音节奏

| 影片时间（秒） | 听感与剪辑落点 |
| --- | --- |
| 0.234 | 左脚先落地，两脚交替，轻重和鞋底滚动时差随步伐改变 |
| 12.870 | 一次近处金属松动与脚步重合，对街稍迟传回另一声 |
| 20.96–22.66 | 减速，最后两次着地在 21.629851 和 22.660，衣料随后落定 |
| 24.4 | 留出眼神变化所需的静区，保留微弱气压和一声远处松脱 |
| 28–36.3 | 仰视时展开声场。三组相互交叠、方向不同的传播路径，把钢材脉冲摊开到大范围受力的弧面上 |
| 36.3–46.69 | 返回近景，压低能量和明亮的金属细节，给最后几句对白留空间 |
| 47.7–50 | 断裂起音略早于切黑。第 2,289,600 个采样点起仅保留 Tail，尾音在片尾收净 |

桥沿、车站、天空与远方各有独立的早期回声和随频率衰减的晚期反射。近处和远处的金属共用一组受力时分裂、松弛时衰减的非谐振动模式。低频信号在约 107 Hz 以下逐渐收回中央，便于单声道回放。

## 离线复建

完整声音链使用 `film/src/rebuild.py sound`。单独复核音效时，在仓库根目录执行以下命令。只使用 CPU 和本地素材。

```powershell
.venv/Scripts/python.exe -B film/src/foley.py --cue film/source_audio/Cue.json --out film/work/sound --pcm24
.venv/Scripts/python.exe -B film/src/foley_verify.py film/work/sound --pcm24
```

第一条命令覆盖指定目录中的同名音效。试剪时建议另选输出目录。第二条复核原素材哈希、声道、采样率、帧数、峰值、分轨相加、落脚标记、切黑与抖动误差。省略 `--pcm24` 可只处理浮点 WAV。

[主时间表](../source_audio/Cue.json) 控制时间落点。重建生成的 `Cues.json` 已展开所有落脚点，可以复制、修改后交给 `--cue`。`Mix.json` 记录定稿的 193 个声音事件、分轨表计和总线安全增益。事件起点单位为采样帧或秒，个别预卷从负值开始，超出影片的部分自动裁切。

| 参数 | 用法 |
| --- | --- |
| `anomaly`、`stop`、`sky_start`、`sky_full`、`black`、`duration` | 单位为秒，按所列顺序递增。时间表重映射各段的事件与推子曲线，现场录音仍按原设定速度播放 |
| `first_step`、`step_period`、`seed` | 在没有 `steps` 时自动生成步伐。定稿随机种子为 1691。要重新推算步点，先从展开版删除 `steps` |
| `steps` | 时间递增的秒数列表，或逐步写入 `time`、`foot`、`weight`、`wet`、`scuff`、`distance`、`pan`。仅 `time` 必填。脚别为 L 或 R，重量为倍率，湿度从 0 到 1，蹭地为布尔值 |
| `perspective` | 一系列 `[时间, 距离米数, 声像]`，在脚步之间线性插值。声像 −1 为左，+1 为右 |
| `dialogue` | 一系列 `[起点, 终点]`。提前柔和压低总能量并额外衰减 285–4300 Hz。无需读取人物录音 |
| `events` | 键名取自 Mix.json 的 `event`。值可为新的剪辑起点秒数、`false` 静音，或包含 `time`、`offset`、`db`、`pan`、`enabled` 的对象。改落脚同步请直接用 `steps`，鞋跟的剪辑起点比着地点早 25 毫秒 |
| `faders_db`、`reflections_db`、`master_db` | 分别修改指定分轨、反射量和总增益，单位 dB。分轨名省略 .wav |
| `ceiling_dbtp` | 默认 −6 dBTP。总线将超限时，所有分轨等量衰减，保留相对动态 |

例如，将下列字段并入主时间表，可延迟栏杆异响 0.12 秒、移除鸥叫，并将衣料提高 1 dB。

```json
{
  "events": {
    "rail.pin": { "offset": 0.12, "db": -2.0, "pan": 0.26 },
    "street.gull": false
  },
  "faders_db": { "Cloak": 1.0 }
}
```

## 录音与来源

桥头的声场由开放录音与程序合成重建。没有使用 Waverley Bridge 的现场同期录音。街道方向、传播距离与空间尾音均按本片剪辑设计。

[Sources.json](../assets/foley/Sources.json) 列出 23 份原始录音和 25 个入选裁片。每项保留原作者、编号、原始页面和 WAV 链接、CC0 声明、采样率、裁切区间以及原件和裁片各自的 SHA-256。复建只读取同目录下约 44 MB 的裁片。

原始录音由 BigSoundBank 提供。Joseph SARDIN 的素材包括[雨后街道](https://bigsoundbank.com/night-after-rain-s0621.html)、[石阶鞋声](https://bigsoundbank.com/step-shoe-on-stone-staircase-s0606.html)、[接触式拾音](https://bigsoundbank.com/trafic-at-the-geofon-s2752.html)及[冶金工厂](https://bigsoundbank.com/metallurgical-factory-s0749.html)。[重链](https://bigsoundbank.com/heavy-chain-s0359.html)、[金属门](https://bigsoundbank.com/grinding-metal-gate-1-s0303.html)和[铁棒](https://bigsoundbank.com/iron-bar-falls-2-s0235.html)出自 DenisChardonnet。[雷声](https://bigsoundbank.com/thunder-2-s3113.html)由 Joseph SARDIN 与 Axeline T. 录制。
