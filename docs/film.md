# 从空目录到短片

这里以 Windows 11、CPython 3.12.10、Blender 5.2.5 LTS 和完整的 FFmpeg 为例。全片使用 Cycles OptiX 和 OpenGL 4.3。已在 32 GB 内存、16 GB 显存的 RTX 5070 Ti 上测试。建议在本地 SSD 预留 80 GB，保留多轮底片时留出更多空间。电影渲染比试拍耗时得多，先看片再跑全片。

## 环境

在仓库根目录执行。命令里的 `$py` 指向新环境，打开新的 PowerShell 窗口后需要重新给它赋值。请使用可写目录。重建会替换本地同名产物，保留手工修改的文件时请另存。

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-full.txt
& $py run.py check
```

- 保证 `git`、`blender`、`ffmpeg`、`ffprobe` 在 PATH。也可以先把 `$env:BLENDER_BIN` 设为 Blender 可执行文件的完整路径。若使用自定义 Blender 布局，可将 `$env:IRON_OCIO` 指向同版 `datafiles/colormanagement/config.ocio`。
- 检查器会读回[随库发布的数值、录音、眼球图和字形](inputs.json)，并验证显卡和转码器。请使用含 `zscale`、`ass`、`prores_ks`、`libx264`、`libvo_amrwbenc` 和 AMR-WB 解码器的 FFmpeg。最小版常缺少听筒音效需要的编码器。
- 单独制作头部可以按[头雕说明](../REBUILD.md)安装精简环境。无需 GPU 租赁服务、API 密钥、语音模型或真人访谈文件。正片从已选好的 17 份合成对白及呼吸素材开始。每条声线的生成与选角留在前期，重建从 WAV 开始。

## 第一次试拍

```powershell
& $py run.py inputs head preview
```

1. `inputs` 首次联网下载两张 CC0 环境图，按[固定提交](sets.md)获取街区与天体的建模脚本，运行两个项目各自的准备和建模步骤。完成后可运行 `& $py tools/sets.py --check` 与 `& $py tools/skies.py --check` 离线核对。
2. `head` 计算网格、表情差量、毛发及皮肤材质，生成和回读 `deliver/Magneto.blend`、`deliver/Sculpt.blend`。
3. `preview` 生成声音、表演、老城和轨道场景，组装角色，核对相机、打包素材、绑定与桥头立面，最后按成片规格渲染两帧。

| 核对点 | 文件 |
| --- | --- |
| 第一帧的眼睛、肤色、盔口反光与后颈 | `film/work/screen/Proof/b06_f0001.png` |
| 第二个天体机位的屋檐、受损地表和环 | `film/work/screen/Proof/b05_f0975.png` |
| 人物、街景、天体与动作数据 | `film/masters/Project/` 下的 `01_Erik.blend`、`02_Waverley.blend`、`03_Orbit.blend`、`Data/` |
| 十条分轨、成片混音及会话 | `film/masters/Project/Sound/` |

三个场景以画面、摄影机和表演为主。城市和天体经合成程序叠合，人物也经过独立显影。直接按 F12 与最终调色会有差异。

## 正片与片尾

```powershell
& $py run.py feature
& $py run.py editions
```

- `feature` 完成 1,500 帧正片、九段素材、十条分轨、剪辑工程、母版、带可关闭字幕的播放版和解码核验。见[拍摄表与镜头参数](../film/docs/Production.md)。
- `editions` 用人物工程重拍 375 帧灰模，通过独立灯光显示无贴图的立体结构。左边从 10 位母版按原帧裁切，右边用相同的三维相机与快门单独渲染。对白取自分轨，配近处的气息和一声木响。
- 正片和片尾合计 1,875 帧。片尾的三个区间为 A 的 55–207、D 的 666–797、G 的 1342–1431。画面帧号从 1 开始，首尾都计入。字幕从零计数且不含结束位置。每个画面对应 1,600 个立体声采样帧。
- `film/masters/` 保存 `The_Iron_Ring_HQ.mov`、`The_Iron_Ring.mp4` 与原始字幕。`film/share/Bilibili/The_Iron_Ring_ZH.mp4` 和 `film/share/X/The_Iron_Ring_EN.mp4` 分别烧录简体中文与英文。字幕用随库附带的字形子集，新增台词前请补齐字符或换用完整字体。
- [正片回读](../film/src/conform.py)与[发布版回读](../film/press/verify.py)分别写出 `Verification.json`。发布版核对逐帧时间戳、两种字幕的起止和中间帧、黑场、配对画面、三通道颜色与 26 段声音的位置。

## 封面、静帧与离线相册

```powershell
& $py run.py covers portraits
& $py build.py render
& $py film/press/photos.py
& $py film/press/album.py
```

- `covers` 只依赖两份头雕，拍摄两张横幅底图和灰模，在 `film/share/Bilibili/` 写出 16∶9 和 4∶3 的 JPG。`portraits` 另拍七张肖像，保存在 `film/work/Press/Still/`。
- `build.py render` 拍摄前 15 张。`photos.py` 汇总上述静帧并从无字幕正片母版输出八张剧照。`album.py` 生成 `film/share/index.html`，连同相邻文件夹可离线打开。
- 可选的 `& $py tools/gallery.py` 使用 `libwebp` 更新 README 的压缩图。运行前先另存自己的版本。
- 从零运行 `& $py run.py all` 包含环境检查、下载和所有电影、发布版、封面与新增肖像阶段。最初 15 张静帧和离线相册是可选项，单独运行上面最后三条命令。

## 续建与局部试拍

完整影片可以分步运行。已生成头雕与布景时，以下命令等价于 `preview` 的内部步骤。单独执行某步前请准备好前面的结果。

```powershell
& $py film/src/rebuild.py sound score
& $py film/src/rebuild.py location orbit portrait validate smoke
```

拍摄时 [magazine.py](../film/src/magazine.py) 检查已有 EXR，保留有效帧。相同机位的任务中断，可重跑 `& $py run.py feature`。灰模会复用已有的对应 PNG。改过模型、材质、动作、相机或光照后，旧缓存不会自动失效。整片重拍请先另存 `film/work/screen/`、`film/work/Press/Clay/` 与既有成片。只改一镜时，可使用单独的卷号。例如复拍第一个外景机位的首帧和结尾表情，输出到 `film/work/screen/Test/`。

```powershell
& $py film/src/release.py --shots E1 --frames 841 --roll Test
& $py film/src/negative.py --tag AirFinalTest --frames 841 --out Test
& $py film/src/release.py --shots G --frames 1430 --roll Test
& $py film/src/negative.py --tag LeadTest --frames 1430 --out Test
```

正式成片用默认卷。另命名的试拍不会自动进入剪辑。修改对白要同步检查[时间表](../film/src/editlist.py)、[口形](../film/docs/Articulators.md)和[字幕](../film/press/titles.py)。不同设备、驱动、降噪和转码器可能产生细小差别。请比较构图、表演、色彩和时间，不要求不同机器上的 .blend 或视频哈希相同。

[肖像](portrait.md) · [表演](../film/docs/Articulators.md) · [服装](../film/docs/Wardrobe.md) · [摄影](../film/docs/Optical.md) · [天体](../film/docs/Orbit.md) · [拟音](../film/docs/Sound.md) · [听筒](../film/docs/Receiver.md) · [来源与授权](../THIRD_PARTY.md)
