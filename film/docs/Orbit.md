# 桥上的第二颗地球

先让观众认出桥、街灯和地球，然后才有机会细看环上的工业结构。两个天体镜头共 249 帧，长 8.30 秒。第二个机位越过桥头，沿着屋檐看向铁环，保留远处塔尖和下方掠过的低云。

| 镜头 | Blender 帧 | 镜头与光圈 | 摄影 |
| --- | --- | --- | --- |
| E1 | 841–974 | 22.7 mm，f/7.36 | 从湿路抬到屋顶，随上摇把焦点从 24 m 送到 172 m。七只鸥穿过天空左侧 |
| E2 | 975–1089 | 56.1 mm，f/5.135 | 前进至屋顶夹出的视野，焦点约 178 m。旧城基本静止，地球仍在增大 |

两组相机都在 36 mm 宽的成像面上工作。第 975 帧是机位切换。两边都有快门所需的运动延伸，曝光期为一帧的 0.463。每个画面分别对老城、天体进行三维采样，再在浮点线性空间逐像素合成。

## 桥头街景修订

两台相机都使用同一套街景。保留 Cockburn Street 6 号临街的石墙、窗户与屋顶，也保留 Advocate’s Close 和桥旁的花园。Warriston’s Close 的石阶仍在巷内。远处北翼单独控制，在两个机位都收起，给指向地球下沿的视线留出空间。用 `rebuild.py validate` 可以检查桥头的三条视线是否落在立面和石阶上，再检查长焦镜头中地球下缘是否仍然可见。

## 三份工作材料

1. **`Project/02_Waverley.blend`** 是老城的三维机位，取自原爱丁堡工程。桥面、路灯、屋檐、远处窗光、前景鸟群都由该场景生成。[passage.py](../src/passage.py) 给出位置、俯仰、横摇和焦点。[firth.py](../src/firth.py) 给七只鸟安排不同的滑翔、拍翼、翼尖延迟和转向。[strata.py](../src/strata.py) 在渲染 Combined 与 Mist 时记录实际相机矩阵。
2. **`Project/03_Orbit.blend`** 保留《吞食者》的钢环、内壁、灯列、缆索，地球的云壳、海陆和破损地表。打开时为天空摄影的起始帧，天体尚在画幅外或靠近画幅边缘。建议先看第 965 和第 1010 帧。透明背景让轨道底片能与当地天空分开调整。
3. **`Project/Data`** 内的 `camera_Forth05.json` 是老城机位的逐帧变换与焦距。`trajectory_Sea10.json` 保存同帧的天体观测方向、姿态、距离、方位角和仰角，再接轨道机位的位置、四元数与镜头焦距。两表含剪点附近的额外采样。成片见 `Project/Picture/E1.mov` 和 `E2.mov`，包含雾气与云影。

## 尺度与靠近

老城使用米，轨道工程每单位对应一千公里。为使大陆、云盖和裂谷先于环体被辨认，[transit.py](../src/transit.py) 的 `Dawn` 将原地球按 1.42 倍放大，并略微抬离环面。近地设施随地表变换，系索越靠近内壁，调整幅度越小。太阳斜照非洲和欧洲，环体维持在半影中，显露自身的光点。

[empire.py](../src/empire.py) 的 `Forth` 把轨道摄影机的中心距离从 139.84 个轨道单位压到约 122.7。镜头、距离与相对尺寸服务于这次相遇的戏剧节奏。桥上摄影机的移动按一百万分之一送进轨道空间。近处烟囱会很快掠过地球，地球与环的相对位置由轨道轨迹决定。人物镜头的环境反射另用同一工程拍摄的 `Dawn_06.exr` 放入 [firmament.py](../src/firmament.py) 的世界材质，环体在反光里采用简化投影。

## 空气与遮挡

- [air.py](../src/air.py) 从多层 EXR 的覆盖率和 Mist 反推街景有效距离，去除没有击中几何体的射线贡献，在楼顶以下加入一层近地薄雾。抗锯齿边缘仍使用半透明的覆盖率。
- [air.glsl](../src/air.glsl) 从真实机位为每个像素发出射线，以千米为单位，步进穿过高度约 0.81–1.39 km 的破碎云带，并计算光源方向的遮蔽。高处另有 4.9 km 的风切云层。两层有独立的风速与取样坐标。
- [incursion.py](../src/incursion.py) 采用 `LENSES[14]`，每条适用射线按 176 步积分低云。两张 8K 天空环境图补足穹顶和地平线，地球的亮面与夜侧都经过本地大气消光。最终的线性成像交给 [negative.py](../src/negative.py) 的第 5 套显影参数。

## 修改机位

只改房屋材质、环体照明或地球材质时，直接改三维工程副本并用新胶卷名重拍即可。改老城相机轨迹时，应同步生成轨道相机。保留 E1、E2 摄影机命名和切点，在已执行 `rebuild.py sets` 的**源码副本**内，将改好的城市工程另存为 `film/work/town/CityEdit.blend`。下列命令重建两份时间表和匹配的天体副本，保留正式工程。拍摄时选取的 `--project` 目录需包含两份新副本及相配套的 `Data`，命名与上文一致。

```powershell
blender -b --factory-startup --disable-autoexec --python-exit-code 1 film/work/town/CityEdit.blend -P film/src/strata.py -- --name Edited --profile final --mist
blender -b --factory-startup --disable-autoexec --python-exit-code 1 inputs/Devourer.blend -P film/src/empire.py -- --shoot --camera Edited --version Forth --light Dawn --blur --name Adjusted --width 2560 --height 1072 --save work/captive/OrbitEdit.blend
```

新的摄影记录在 `film/work/captive/camera_Edited.json` 和 `trajectory_Adjusted.json`。以上第二条命令从原《吞食者》输入重新排演，之前在轨道工程中手工添加的物件应单独保存。
