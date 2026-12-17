# 盔缘下的脸

这组肖像取伊恩·麦克莱恩晚年短白须、银眉的造型。先在没有皮肤贴图和毛发的状态下校正眼窝、鼻唇与下颌，再给眼睑、胡须和皮肤添加能随表情一起移动的细节。完整造型止于短颈。头盔遮住的耳部和头皮没有精雕。影片另外制作颈肩、衣领和披风。

[重建两份头雕](../REBUILD.md) · [查看表情代码](../src/poses.py) · [对白与表演](../film/docs/Articulators.md) · [回到作品](../README.md)

## 让同一张脸改变神态

打开 `deliver/Magneto.blend` 或 `deliver/Sculpt.blend`，在大纲视图展开 `00 | Portrait controls`。选中 `00 / Portrait`，在物体属性中展开「自定义属性」。为了排版，物体名里的空格可能多于一个。两份工程均可关闭脚本自动运行。

- `Pose` 和 `Pose B` 选两个起始神态。`Mix` 从 0 到 1，`Amount` 缩放混合后的动作。01 至 06 组的滑杆再逐项加上偏移。要完全复位，请清零手调偏移，再把 Pose、Pose B、Mix 设成 0，Amount 设成 1。
- 重现 [Foundry](gallery/foundry.webp) 的表情，选择 `Pose = 1`、`Pose B = 16`、`Mix = 0.4`、`Amount = 0.85`。它也用于 `15_Blend`。表情与取景彼此独立，[肖像机位](../film/press/portraits.py)存放构图、灯光和眼睑微调。
- 从中性起步，将 `LookX` 设为 12°，再缓慢增加 `LookZ` 到 6°。看上睑怎样跟随虹膜。单独拉高 `Blink.L` 可检查左眼的闭合。`.L`、`.R` 按人物自己的左右命名。
- 让 `Pose = 8` 过渡到 `Pose B = 9`，观察口角内收、唇缘前送及下颌转动。若改动单颗牙、眼球或表面索引，请重新检查接触。需要整体移动时，使用 `Head / Move`。

### 姿态索引

| 序号 | 姿态 | 序号 | 姿态 | 序号 | 姿态 |
|---|---|---|---|---|---|
| 0 | rest · 中性 | 6 | still · 闭眼 | 12 | laugh · 大笑 |
| 1 | resolve · 决意 | 7 | grief · 悲悯 | 13 | study · 凝视 |
| 2 | wrath · 愤怒 | 8 | vowelA · 张口 | 14 | sun · 迎光微笑 |
| 3 | regard · 回望 | 9 | vowelO · 圆唇 | 15 | garden · 开怀 |
| 4 | wry · 侧笑 | 10 | vowelI · 展唇 | 16 | listen · 倾听 |
| 5 | joy · 笑意 | 11 | vowelL · 抬舌尖 | 17 | defiance · 抗争 |

## 表面与控制

基础头网格有 **241,549 个顶点**、240,982 个四边面和封口处的 16 个三角面。静帧渲染采用二级细分，主皮肤细分至 3,855,904 个四边面。影片使用一级细分。完整头雕中有 49,139 根曲线毛发，覆盖眉睫、胡须、面部细毛及露出头盔的卷发。

**56 个手调通道**分成 47 个面部主动作、4 个注视与瞳孔参数、5 个舌部动作。主动作加 17 个联动修正得到 64 个头部形态键。眼球、瞳孔、下颌和舌头另有控制。先合成动作强度再计算眨眼、挤压、提颊与唇颏联动。角膜、睑缘、泪线、口腔内衬和毛根使用相应的接触与跟随关系。

| 组 | 可以控制的动作 |
| --- | --- |
| 01 · Sight | 视线水平与垂直角度、会聚和瞳孔。左右独立的闭眼、提睑和眯眼 |
| 02 · Brow | 内外眉抬起、眉心聚拢、眉弓下压 |
| 03 · Midface | 皱鼻、鼻翼开合、提颊、鼓腮和收颊 |
| 04 · Lips | 左右口角上提或下压、酒窝、展唇、上唇提起与下唇压低 |
| 05 · Mouth | 下颌开合、横移、前伸，唇间距、压唇、圆唇、内卷与提颏 |
| 06 · Tongue | 舌尖抬起、前送、舌背与舌沟、侧移 |

两眼共享头部坐标中的注视角并单独控制会聚量。口腔包括 28 颗牙、上下牙龈、腭、颊内壁、唇内衬、舌头及舌底。对白的发音位置按本片录音校准。若换成新对白，需重排口形时序与呼吸。叠加极端控制时请检查穿插。

## 造型参考

- 在 [Disney 影片页面](https://movies.disney.com/avengers-doomsday) 和 [ScreenCrush 的公开剧照](https://screencrush.com/new-avengers-doomsday-images-trailer/) 中，我主要参考了[戴盔正面近景](https://townsquare.media/site/442/files/2026/12/attachment-doomsday-new-4.jpg)。眉间上方的 V 形折线、盔缘露出的眉毛、鬓侧开口、下巴两边的收尖和下齿的露出量共同决定了「抗争」的取景。
- [角色海报](https://www.impawards.com/2026/avengers_doomsday_ver28.html)和 [The Direct 的多角度造型图](https://thedirect.com/article/marvel-studios-ian-mckellen-magneto-suit-avengers-doomsday)补足了盔顶红色外壳、深色槽线、金属压边和侧翼的关系。后者是收藏品照片，只作结构参考。盔壳厚度、内衬、支撑和磨损由项目设计。
- 盔口覆盖太阳穴、耳部和颞侧发际线。因此精细毛发集中在眉睫、唇须、颊侧细毛、下颌和后颈外露的卷发。构图止于短颈。

## 让不同视角说得通

| 观察来源 | 关注的位置 | 对应静帧 |
|---|---|---|
| 两张光线不同的肖像，[正向光](https://image.tmdb.org/t/p/original/g6EGmEncrmQ6LeRZvIAWA7JYy1S.jpg)、[另一侧光](https://image.tmdb.org/t/p/original/je3DAOm04CXZO7mmOk5yO33RkcE.jpg) | 内外眼角的高差、上睑覆盖、分层眼袋、颊部凹陷、两侧口角的静息高度 | 06 中性 · 07 灰模 |
| [《洛杉矶时报》2026 年专访](https://www.latimes.com/entertainment-arts/movies/story/2026-04-08/ian-mckellen-christophers-steven-soderbergh-interview) | 三分之四视角下眉弓至上睑的遮挡、泪沟延伸、鼻尖与鼻翼的前后关系 | 02 倾听 · 05 眼部特写 |
| Frederic Aranda 的 [The Haircut](https://fredericaranda.com/portfolio/ian-mckellen/) 及其中的[正面肖像](https://fredericaranda.com/wp-content/uploads/2024/11/DSCF0457.jpg) | 放松状态下眼裂宽度、眉峰偏移、唇厚、颏唇沟和脸的长宽 | 08 灰模正面 |
| 《The Critic》[近侧面](https://image.tmdb.org/t/p/original/c2eisDK3nax587KjDAbkv6R3MbQ.jpg)和[偏正面](https://image.tmdb.org/t/p/original/t07GHagzBuqJiMDFocMKWEraHYl.jpg)，《The Good Liar》[一个侧面](https://image.tmdb.org/t/p/original/qhWuoyUQ01ZzsbNfjbddAoK6uEc.jpg)与[另一侧](https://image.tmdb.org/t/p/original/z3nOqR0ap2FpCSenMRpucxQMw3P.jpg) | 额鼻转折、鼻尖下缘、唇部前突和下巴的相对深度。不同年龄只借用相对稳定的轮廓关系 | 09 侧面 · 10 反侧 |
| [留须肖像](https://image.tmdb.org/t/p/original/5cnnnpnJG6TiYUSS7qgJheUZgnv.jpg)、[迎光微笑](https://image.tmdb.org/t/p/original/oh76a3fnrkoG32QqEuJ8jFA98GN.jpg)和[开怀时的肖像](https://image.tmdb.org/t/p/original/ekmgX5J9ncGHUr2rHQQlfXtEcp9.jpg) | 唇须覆盖上唇的比例、笑时的下睑挤压、两颊前移和法令纹 | 04 凝视 · 11 微笑 |
| [CBS Sunday Morning 双人访谈](https://www.cbsnews.com/video/from-the-archives-sir-patrick-stewart-and-sir-ian-mckellen/) | 对照访谈中停顿、侧看和开怀大笑的不同瞬间，观察眼角、颊峰、嘴角和下颌的相对位置 | 13 大笑 · 14 圆唇 |

## 从观测值到表面

1. 在七张照片上按可见范围手工标出眼角、眉骨、鼻、口和下颌等位置。用能处理缺失标记的透视拟合估计机位，再从三张偏侧照片采样鼻、唇、下巴的轮廓。为确定比例，采用 **64 毫米瞳距**作为建模尺度。这是尺度假设，没有演员本人的实测数据。
2. 在两张近正面肖像上用 144 对手工对应点、薄板样条和光流配准局部。根据相对亮暗、局部色差和可信程度，估计沿自建网格法线的小幅修正。眼睑回折、唇内侧和遮挡区减弱或排除影像约束。侧面另在 44,880 个自建网格采样位置上记录二维观测量，用来检查正面容易漏掉的体积变化。
3. 眼睑边缘、泪沟、眼袋、鼻孔、主褶和唇缘都进入基础几何。细分后的真实位移补充浅表起伏。更细小的毛孔、高光变化和色差使用程序贴图。眼球和睫毛另建，瞳孔开度与眼球朝向可单独调节。
4. 重建从已整理的[数值输入](../REBUILD.md)开始。影像只用于研究与测量，镜头没有叠加人脸照片。

64 毫米瞳距只是建模尺度。个别深褶、眼角压紧程度、牙齿和口腔内部采用艺术判断。本片为独立同人创作，演员本人没有参与。
