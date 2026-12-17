# 从代码重建头雕

这一步只用仓库内的文件。建模脚本从空场景写出两份独立工程，包含完整材质的 `deliver/Magneto.blend` 和去掉贴图与毛发的 `deliver/Sculpt.blend`。两者共用面部控制。打开时可以禁用脚本自动运行。

首次运行请使用单独的工作目录。重复构建会更新 `work/`、`review/` 和 `deliver/` 中的同名文件。请另存手改的工程。已有[全片环境](README.md)的读者可跳过下方依赖安装。

## 本机验证环境

Windows 11，Blender 5.2.5 LTS，CPython 3.12.10，32 GB 内存，RTX 5070 Ti 16 GB。数值计算和贴图生成在独立 Python 里进行，Blender 内只使用自带模块。建议预留 8 GB 或更多磁盘空间。渲染设备优先尝试 OptiX，非 NVIDIA 设备可以在 Blender 里自行更换后端。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build.py model
```

如果 Blender 未在 PATH 中，追加 `--blender "本机的 blender.exe 完整路径"`。安装依赖后不需要联网。项目使用相对路径，无须复制研究原片、旧工程、缓存网格或人工修改场景。

## 任务

| 命令 | 执行内容 |
|---|---|
| `python build.py model` | 从零创建几何、表情、毛发及皮肤，组装、装配检查并输出两份可移植工程 |
| `python build.py head` | 仅重算基础头、UV、形变与毛发采样 |
| `python build.py maps --fresh-eyes` | 生成 6144 × 6144 皮肤组并重建 10 张程序眼球图 |
| `python build.py assemble` | 读取上两步的结果，新建 Blender 场景，生成所有部件、调整毛发、保存工作母版 |
| `python build.py publish` | 从母版在本地写出 Magneto.blend 和 Sculpt.blend |
| `python build.py verify` | 禁用 Python 自动运行后重开两份工程，核对打包、层级、驱动与混合控制 |
| `python build.py check` | 扩展检查，包括基础网格、预设两两混合、眼睑、口腔、胡须、盔内接触和二级细分 |
| `python build.py render --draft --sheets 01_Crown 07_Clay` | 在 review 下试渲两张独立的低采样静帧 |
| `python build.py render` | 渲染 01 至 15 号肖像到 deliver/Plates |
| `python build.py all` | 一次运行 model 及 render |

可以将代码分阶段运行。改变基础网格后要从 head 开始重算后续步骤。修改脸部动作或姿态后，重新运行 head、assemble、publish、verify。只调整相机和布光时可改摄影脚本后只重拍所需照片。程序化灯组在 src/cinematography.py 中，相机定义在 src/studio.py 中。不同设备、驱动与降噪器的成片可能有轻微差异。

## 数值输入

三维连接、顶点、眼睛、口腔、头盔、毛发及表情差量都由 [src](src) 中的代码生成。重建使用作者整理的局部观测数据。这里只从观测值开始，不包含摄影原图、访谈、音轨或研究时的相机拟合缓存。请保留下面的输入文件。

| 文件 | 用途 |
| --- | --- |
| `measured.npz` | 103,021 个网格位置的局部高度观测，沿程序计算的表面法线使用 |
| `pairs.npz` | 80,230 个位置的坡度与置信值，用于调整不同光照下都可见的起伏 |
| `oblique.npz` | 44,880 个侧面样点的索引、二维坐标、权重与局部测量 |
| `micro.npz`、`chroma.npz` | 固定在 6144 × 6144 皮肤 UV 上的起伏与颜色系数，供程序材质使用 |
| `optics_maps/` | 十张程序眼球图，可用 `python build.py maps --fresh-eyes` 一起重算 |

这些索引依赖当前顶点顺序。改动拓扑或 UV 后，需要重新建立对应关系。没有随库分发头部扫描、三维模板或预制的形态键模型。关于测量、表情索引、控制方式与适用范围，见[人物说明](docs/portrait.md)。

## 继续拍摄

在完整影片环境中运行 `python run.py covers portraits` 可从两份工程拍摄两种封面、额外的七张肖像及同机位灰模。仅构建肖像无需下载城市。要给人物加上服装、桥面环境和连续对白表演，请接着执行[影片重建](docs/film.md)的相关阶段。
