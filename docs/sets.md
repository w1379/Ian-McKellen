# 重建老城与巨环

只做[头部肖像](../REBUILD.md)可以跳过这一步。影片从两座独立布景开始拍摄。代码固定到下列版本，方便对照每个零件的来源。

| 出现在画面里 | 原项目与版本 | 本片读入的文件 |
| --- | --- | --- |
| 桥上的倒影、科克本街和屋顶 | [Edinburgh Through the Lens · 1bc5166](https://github.com/w1379/Edinburgh-Through-the-Lens/tree/1bc516634d71f6487d7174be3d831fadf5babc07) | `inputs/Waverley.blend` |
| 另一颗地球、铁环和贯穿云层的缆索 | [The Devourer · 60f91b6](https://github.com/w1379/Devourer/tree/60f91b6d75d243fd0a328366be8029c63b0df574) | `inputs/Devourer.blend` |

## 首次构建

按[首页](../README.md)配置 Python 3.12 环境和依赖。确认 Git 与 Blender 5.2 LTS 在 PATH 中，也可将环境变量 `BLENDER_BIN` 设为 Blender 可执行文件的完整路径。进入本仓库根目录，用同一环境运行

```powershell
python tools/sets.py
python tools/sets.py --check
```

第一条命令从 GitHub 获取指定版本，运行原项目的下载和建模脚本。两套场景依次装配，保存后再用 Blender 打开检查。首次需要连接 GitHub、Poly Haven 和 NASA，建议在影片工作空间外另留 6 GB。第二条命令离线核对本机两份输入的 SHA-256。不同设备或不同次构建的 Blender 文件哈希可能不同。

## 续建与修改

- 只做一座布景可加 `--only city` 或 `--only orbit`。下载中断后重跑原命令，已校验的输入会保留。
- 源码与本机缓存位于 `work/upstream/`，输入摘要在 `work/sets/`。请只使用自己创建的缓存。若 Git 检测到上游改动，先把对应的上游目录移到别处，再重跑。
- 想从头重建某座布景，先另存对应的 `inputs/*.blend` 并移走相应的 `work/upstream/` 子目录。脚本会保留无法核验的现有输入，避免覆盖手工修改。
- 布景进入影片后，[second_unit.py](../film/src/second_unit.py) 决定从桥上能看到哪些街区，[empire.py](../film/src/empire.py) 决定天体的角度与尺度。两套摄影机的配合见[天体拍摄说明](../film/docs/Orbit.md)。

两座布景沿用原项目的许可和第三方署名。请参阅[爱丁堡署名](https://github.com/w1379/Edinburgh-Through-the-Lens/blob/1bc516634d71f6487d7174be3d831fadf5babc07/THIRD_PARTY.md)与[地球和大环署名](https://github.com/w1379/Devourer/blob/60f91b6d75d243fd0a328366be8029c63b0df574/THIRD_PARTY.md)。
