# 万磁王 Magneto · 用 GPT-6.3 Astra 和 Blender 做真实人物建模

[English](README.en.md)　/　[创作提示词](docs/prompt.md)　/　[重建头雕](REBUILD.md)　/　[拍摄短片](docs/film.md)　/　[许可与署名](THIRD_PARTY.md)

这个真实人物建模案例取材于伊恩·麦克莱恩（Ian McKellen）在《X 战警》中饰演的万磁王。去掉皮肤贴图和胡须，光凭灰模上的眼窝、眼睑和嘴角，你还能认出他吗？

我在 Codex 里用 GPT-6.3 Astra 编写 Python 脚本，从空白的 Blender 场景开始构建头雕、头盔和面部表情控制系统。运行[重建指南](REBUILD.md)里的脚本可以在本地生成两份可编辑的 `.blend` 工程，分别查看灰模和最终材质。

**[查看万磁王灰模对比和短片《钢铁巨环》](https://w1379.com/works/magneto/)**　/　[哔哩哔哩](https://www.bilibili.com/video/BV1HsmXzXESD/)　/　[X](https://x.com/w1379_/status/2133388597793558759)

![韦弗利桥上的埃里克，短片第一帧](docs/gallery/bridge.webp)

我用这个模型制作了 50 秒的同人短片《钢铁巨环》（The Iron Ring）。另一颗地球从平行宇宙闯进了爱丁堡的夜空。

下图是同一机位、同一表情的渲染与灰模。拖动[作品页上的滑块](https://w1379.com/works/magneto/#portrait)，可以逐一对照眼睑、嘴角和脸颊的细节。

<p align="center">
  <a href="docs/gallery/foundry.webp"><img src="docs/gallery/foundry.webp" width="49%" alt="决意与倾听"></a>
  <a href="docs/gallery/sculpt.webp"><img src="docs/gallery/sculpt.webp" width="49%" alt="同机位灰模"></a>
</p>

## 万磁王的表情

<p align="center">
  <a href="docs/gallery/wry.webp"><img src="docs/gallery/wry.webp" width="32%" alt="侧笑"></a>
  <a href="docs/gallery/regard.webp"><img src="docs/gallery/regard.webp" width="32%" alt="回望"></a>
  <a href="docs/gallery/above.webp"><img src="docs/gallery/above.webp" width="32%" alt="仰望"></a>
</p>
<p align="center">
  <a href="docs/gallery/still.webp"><img src="docs/gallery/still.webp" width="32%" alt="闭目"></a>
  <a href="docs/gallery/listen.webp"><img src="docs/gallery/listen.webp" width="32%" alt="倾听"></a>
  <a href="docs/gallery/wrath.webp"><img src="docs/gallery/wrath.webp" width="32%" alt="怒意"></a>
</p>

这六张肖像使用同一个头雕。选择两组神态，混合后再分别调节眼神、眉弓、脸颊、口角、下颌和舌头。脸上有 **18 组起始神态、56 个手调通道和 64 个头部形态键**。眉毛、睫毛和胡须跟随表面移动。

[人物与控制说明](docs/portrait.md)记录了观察依据、预设和操作方式。构建过程使用局部影像测量与程序材质，三维形体由代码生成。仓库中没有成品人物模型、头部扫描或外部表情模板。

## 从一枚棋子到一颗行星

![从爱丁堡老城的屋檐之间望向另一颗地球](docs/gallery/earth.webp)

影片在 [Edinburgh Through the Lens](https://github.com/w1379/Edinburgh-Through-the-Lens) 的韦弗利桥上取景。另一颗地球和工业巨环来自 [The Devourer](https://github.com/w1379/Devourer)。[布景脚本](tools/sets.py)固定两个项目的提交，在本地构建场景。本片的灯光、气候、可见街区、轨道与摄影改动都保留在这里。

正片以 **2560 × 1072、30 fps** 渲染，英语对白，48 kHz 立体声。两个发布版在黑场余响之后加上 12.5 秒动态灰模。开口、抬头和最后的微笑都从同一相机重拍。右侧保留了表情、衣物与动作，去掉贴图和毛发。

![片尾同帧对照，左边是成片，右边是三维灰模](docs/gallery/performance.webp)

## 在本机重建

**只做头雕**可直接按[精简流程](REBUILD.md)操作。制作全片的参考环境为 Windows 11、Python 3.12、Blender 5.2.5 LTS、Cycles OptiX、OpenGL 4.3 和完整的 FFmpeg。请先将 Git、Blender、FFmpeg 与 FFprobe 加入 PATH，在仓库根目录执行以下命令。

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-full.txt
& $py run.py check inputs head preview
```

先看 `film/work/screen/Proof/` 中的两张原尺寸试帧。准备好长时间渲染后继续。

```powershell
& $py run.py feature editions covers portraits
```

| 产物 | 默认路径 |
| --- | --- |
| 材质版头雕和灰模 | `deliver/Magneto.blend`、`deliver/Sculpt.blend` |
| 三个场景、动作、剪辑和分轨 | `film/masters/Project/` |
| 50 秒 ProRes 母版与可切换字幕播放版 | `film/masters/` |
| 62.5 秒中文字幕版和两种封面 | `film/share/Bilibili/` |
| 62.5 秒英文字幕版 | `film/share/X/` |
| 新拍的 16 位肖像与封面底图 | `film/work/Press/Still/` |

[全片指南](docs/film.md)包含按镜头试拍、断点续建和生成离线相册的命令。项目从已选定的合成录音和整理后的测量数据开始，首次构建布景需要联网。成片与可编辑工程都由脚本在本地写出。

[镜头表](film/docs/Production.md) · [表演](film/docs/Articulators.md) · [摄影](film/docs/Optical.md) · [服装](film/docs/Wardrobe.md) · [天体](film/docs/Orbit.md) · [声音](film/docs/Sound.md)

## 许可

© 2026 [w1379](https://github.com/w1379) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)

本项目可授权的原创 Python、GLSL、造型、动画、影像与声音设计采用同一许可。**通过 Python 构建的 Blender 文件（`.blend`）中包含的上述原创内容同样受此许可约束。此许可不允许商用。** 分享时请署名、附上许可与来源、标明修改，并以相同或兼容许可分享改编作品。

本片使用合成英语声线。演员本人没有参与录制或背书。角色、肖像、标识、上游代码和第三方素材的权利各自保留。请阅读[许可全文](LICENSE)和[素材署名及授权范围](THIRD_PARTY.md)。
