# The Iron Ring · 外景上身服装

服装适用从眼线到胸下的取景。采用 q03 头部的静置坐标，正面朝 −Y，+X 是人物左侧。形体、缝线、银扣、织物和短绒均由本项目代码生成。使用 Blender 5.2.5 自带的 bpy 与 NumPy，无外部网格、图像、模拟缓存或脚本驱动器。

## 加入人物工作副本

将 `film/src` 放到 Blender 的 Python 搜索路径，在 q03 头部和身体仍处于本地原点时执行。

```python
import wardrobe

root = wardrobe.install(fuzz=True, damp=True)
```

- `parent` 接受一个 Blender Collection，省略时使用场景主集合。每次调用新建一套独立的 `06  |  Wardrobe`，返回空物体 `Dress   /   Move`。所有衣物均是它的直接子物体。生成器不改人物、相机、灯光、渲染或单位设置。
- `damp` 默认关闭。桥上建议开启，仅让向上、较少遮蔽的面料出现轻度吸湿、压绒与零星水珠。领扣留有少量雨迹。当前版 817 颗封闭小水滴共用一个网格。
- `fuzz` 默认开启。构图预览可暂时关闭以省去 4 个 CURVES 物体。缝线、边条和经纬纹仍保留。
- `wardrobe.WORN` 默认开启，磨损会随裁片形变。要复现第一版，请在调用 `install` 前设 `wardrobe.WORN=False`。这只影响随后新建的服装。

## 剪裁与衔接

程序用毫米起样，网格以米储存。深梅色战袍的中心搭襟向人物右偏约 29 mm，两组省缝由侧胸转入袖窿。俯视时人物左肩略高，这一侧的披风开口较宽。披风主体厚 3.29 mm，独立翻领厚 3.02 mm，面、里与弧形翻边相连。领前的深色皮襻、铆钉和两片约 47 mm 总宽的旧银扣均有独立轮廓。

| 部位 | 头部局部位置，单位 mm |
| --- | --- |
| `03` 立领顶，正中 | X 0，Y 约 24，Z −150 |
| `03` 两侧 | 内半宽约 66，前后半径约 73，Y 中心 100，Z 约 −166 |
| `03` 内衬中心 | Z −193，围边向上过渡到立领 |
| `01` 战袍内部封口 | Z −197.4，藏在内衬下 |
| `05` 披风最高处 | Z 约 −104，位于肩侧 |
| `22` 领扣中心 | X −7.11，Z 约 −174 |

整套服装移动用根物体。对身体做局部形变时，仅处理子物体中的 MESH，包括扣件、车缝、织带、勾丝和雨珠，并保持各物体的拓扑与顶点序号。短绒的 `Rest on cloth` 节点从所属裁片读取三角形，以重心权重和局部切线架重建位置与朝向。CURVES 只需继承根变换，再施加一次身体局部形变会重复偏移。重拓扑后需重建短绒的绑定。

每个网格有独立 `Dress pattern` UV。经纬纹另用近似展平的毫米场 `Cut cloth  |  grain mm`，纱线方向沿褶裥走。材质噪声基于 `Cut cloth  |  rest position`。雨后版另有 `Cut cloth  |  exposure`。织距、起绒、染色与微小凹凸可以在材质的 `Dress  |  Twill and nap` 节点调整。

## 领口与扣具的使用痕迹

在第 554 和 1090 帧，摄影机的焦点落在眼睛，领口的单根纱线大多离开焦平面。细节在几个尺度上叠加，颜色沿用初版。

- `wardrobe_age.py` 依翻领每一段实际最高点确定翻折线，沿凸起部位分布顺纹磨痕。经常摩擦的区域绒面压低，边缘有局部褪色，沟槽保留深色。翻领表面位移最大 0.434 mm，领座和贴颈内衬沿用原形。
- `Cut cloth  |  wear and handling` 是逐点三分量属性。X 表示磨露的表面，Y 是接触和按压，Z 是凹处积色。`wardrobe_loom.py` 在呢料、皮革和金属三个节点组内分别读取。铆钉周围有压圈，银扣棱面在手指容易碰到的部位磨亮，凹槽保留氧化色。
- `27  ·  Worked ends` 含 363 组线圈、勾丝和细绒结，跨度中位数 1.05 mm，最长约 4 mm。它是根物体的直接网格子物体，与其他裁片共用 `staging.fabric` 的形变。另有少量散开的毛梢在原有 CURVES 中生成，绒毛总数不变。

| 当前版本 | 网格数 | 顶点 | 三角面 | 短绒 |
| --- | ---: | ---: | ---: | ---: |
| 做旧、干燥 | 30 | 443,680 | 877,932 | 196,864 根 |
| 做旧、雨后 | 31 | 500,870 | 989,044 | 196,864 根 |

当前版在独立空场景完成 CPU 几何检查。两套通过闭合、绕序、UV 和短绒绑定检查。雨后版未发现网格自相交及战袍、主披风和翻领之间的互穿。雨后版短绒控制点在约 79 m 处做非线性弯曲测试，最大误差低于 0.0078 mm。另对线头逐一测量，原位和模拟肩胸形变的第二个静态位置均无悬空。

## 从盔沿一直到披风

[staging.py](../src/staging.py) 把头、颈部和衣身放在共用的行走坐标里。胸廓携带重心的横移，颈根连着肩线。抬头时，颈前的皮肤滑动、颈阔肌的两项局部形变与气息分开求值。[cervical.py](../src/cervical.py) 的肤色与表面颗粒随局部皮肤运动。颈根与衣领在 26 个姿势上做过网格反折与相交检查。

- **盔缘**　[lacquer.py](../src/lacquer.py) 给原漆面增加可独立调节的 `Street | Rain, hand polish and nicks` 节点组。[varnish.py](../src/varnish.py) 在头盔自己的毫米坐标上生成 4096 级极坐标图谱，磨亮、旧划痕与缺漆集中在鬓角手握点、帽檐与后领摩擦处。另有 545 颗小雨珠，随头盔运动。
- **颈发**　[silver.py](../src/silver.py) 对头雕的 19,494 根原生发丝曲线施加局部形变。[dress_hair.py](../src/dress_hair.py) 梳理末端。压到衣领的发束收回，表面散发单独响应风和惯性。抬头与回落时发根跟随头，发梢受到衣领阻力。
- **身体**　服装动作保留 Respiration、Arm swing、Weight、Gust、Undertow 和 Ripple 六类变化。镜头取景到胸下及上臂，造型延伸至头部局部 Z 约 −670 mm。为镜头设计的形态键、附着与程序运动覆盖这段行动。腰腿、双手和任意风况下的全身布料模拟未制作。

从第 226 帧可同时检查盔沿、发根和衣领。第 554 帧可看领扣、肩部压褶与收步前的晃动。第 1090 帧回到仰望的脸，左侧耳后头发与领座的距离最容易观察。

## 设计参考

- 用 [ScreenCrush 刊出的戴盔近景](https://townsquare.media/site/442/files/2026/12/attachment-doomsday-new-4.jpg) 核对盔下空间与肩部关系，用 [Sideshow 展示的 Hot Toys 多角度造型](https://www.sideshow.com/collectibles/marvel-magneto-hot-toys-915928?var=9159282) 校读层次。收藏品说明采用深灰披风与勃艮第红内里。本片另外设计了深紫红毛披风、近黑战袍和较小的双片扣。
- 立领的挺度与内衬分层参考 [Anderson & Sheppard 的制领记录](https://www.anderson-sheppard.co.uk/thenotebook/preparing-the-collar/)。肩衬塑型和细缝线参考 [Savile Row Bespoke Association 的工艺图示](https://www.savilerowbespoke.com/wp-content/uploads/2015/06/Savile-Row-Inside-Out.pdf#page=7)。
- 翻领和领扣的尺度关系参考 [New Bedford Whaling Museum 收藏的羊毛披风](https://newbedford.emuseum.com/objects/199822/capote--flemish-cloak)。该件有双层领、边衬和银色装饰扣。
