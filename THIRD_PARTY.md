# 许可、署名与素材来源

本页和[许可全文](LICENSE)一起界定本项目的授权范围。项目由 [w1379](https://github.com/w1379) 制作，是独立的三维肖像研究与同人短片。角色、姓名与片名仅用于说明题材。演员本人未参与表演、配音或背书。

## 本项目的原创内容

© 2026 w1379。本项目有权授权的原创 Python 与 GLSL 代码、文档、人物和头盔造型、服装、装配、动画、镜头、声音设计、渲染图与短片采用 [CC BY-NC-SA 4.0 国际许可](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.zh-hans)。本项目明确将这些原创内容**在运行脚本后写进 Blender 工程的形式**一并纳入授权。包括 `Magneto.blend`、`Sculpt.blend`、`01_Erik.blend`、`02_Waverley.blend`、`03_Orbit.blend` 与 `Cut.blend` 中相应的原创部分，以及从它们导出且保留这些内容的网格、贴图、动作与影像。

- 这份许可允许非商业复制、研究和改编。**不授权商业使用。** 商业用途需要先取得相关权利人的另行许可。
- 对外分享时请署名、附上来源与许可链接，保留适用的声明，注明所作修改。分享改编成果时使用相同许可或该许可认可的兼容许可。
- 许可只涉及项目作者能够授权的权利。适用法律允许的例外、单独创作的独立内容和第三方已有权利不变。角色及标识、演员肖像与人格权益等没有因此获得授权。发布者需自行确认使用情境所需的权利。
- 本作把自产的建模程序作为创作的一部分按同一许可提供。[Creative Commons 的软件说明](https://creativecommons.org/faq/#can-i-apply-a-creative-commons-license-to-software)解释了通用内容许可用于代码时的局限。这里提供可阅读、可复现的源码，商业使用有限制。

署名可按实际使用情况改写

```text
Ian McKellen · The Iron Ring — w1379
https://github.com/w1379/Ian-McKellen
CC BY-NC-SA 4.0 — https://creativecommons.org/licenses/by-nc-sa/4.0/
修改说明请按实际填写。使用外景或天体时请一并保留下列相关署名。
```

## 爱丁堡与地球

制作脚本在本地构建两套独立布景。本库只存版本号、重建步骤以及本片自己的改动。上游各自的许可继续有效，原仓库中获得的许可不被本片的非商业条款撤销。以下列出本片用到的主要来源。完整名单随固定版本提供。

- [Edinburgh Through the Lens](https://github.com/w1379/Edinburgh-Through-the-Lens/tree/1bc516634d71f6487d7174be3d831fadf5babc07)，w1379。原创街区与模型按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。本片修改街景可见范围、灯光、天气与摄影，新增仰拍视线和鸟群。© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)，ODbL。Scottish Public Sector LiDAR，Contains Scottish Government data © Crown copyright. Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Contains OS data © Crown copyright and database right. [地图、高程、坐标网格、字库、材质的完整署名](https://github.com/w1379/Edinburgh-Through-the-Lens/blob/1bc516634d71f6487d7174be3d831fadf5babc07/THIRD_PARTY.md)
- [The Devourer](https://github.com/w1379/Devourer/tree/60f91b6d75d243fd0a328366be8029c63b0df574)，w1379。大环的造型灵感源自刘慈欣的《吞食者》。本片保留工业构造与受损地球，调整相对尺度、缆索连接、来向、光照与大气。日间影像来自 Reto Stöckli / NASA GSFC，城市夜光来自 NASA Black Marble，Miguel Román、Joshua Stevens。云量使用 Solar System Scope 的 [Earth Clouds](https://www.solarsystemscope.com/textures/)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用，灰度化并用于云层与散射。Made with Natural Earth. 星空由 Ernie Wright / NASA GSFC Scientific Visualization Studio 制作，使用 Gaia DR2（ESA/Gaia/DPAC）等星表。[地球、天气、地形、星图的完整署名与改动](https://github.com/w1379/Devourer/blob/60f91b6d75d243fd0a328366be8029c63b0df574/THIRD_PARTY.md)
- 两张 8K 天空环境图来自 Poly Haven 的 [Citrus Orchard Road](https://polyhaven.com/a/citrus_orchard_road) 与 [Industrial Sunset](https://polyhaven.com/a/industrial_sunset)，按 [CC0](https://polyhaven.com/license) 获取，重设投影、对比和天空层次。

## 人物、声音和字形

- 皮肤的部分细节来自公开人像的局部测量，经过形体配准与表面求解。库中提供[顶点与皮肤参数](REBUILD.md)，不附摄影原片、采访录像、演员录音、语音模型权重或真人头部扫描。上游影像的著作权仍归原权利人。[造型依据](docs/portrait.md)与[表演参考](film/docs/References.md)记录了具体来源和操作。
- 两个英语声线使用 [VoxCPM2](https://github.com/OpenBMB/VoxCPM) 分别设计。工程从已经选好的合成录音开始，未克隆演员声音。[拟音片段清单](film/assets/foley/Sources.json)记录了 BigSoundBank 上 23 份 CC0 原录音的作者、原始网址、选取范围和处理后摘要，共 25 个片段。环境和金属声的处理见[声音设计](film/docs/Sound.md)。
- 字幕随附字形 ForthHan 和 ForthLatin 分别来自 [Noto Sans SC](https://github.com/google/fonts/tree/main/ofl/notosanssc) 与 [Source Sans 3](https://github.com/google/fonts/tree/main/ofl/sourcesans3)。固定字重、裁为本片所用字形后重新命名，保留 SIL Open Font License 1.1。[ForthHan 许可](film/press/type/ForthHan-OFL.txt) · [ForthLatin 许可](film/press/type/ForthLatin-OFL.txt)
- Blender、Python、FFmpeg、CUDA 与所用软件包遵循各自许可，未随本库重新分发。

## English

© 2026 w1379. The original code, documentation, designs, characters as modelled here, rigs, shots, animation, sound design, stills and film are offered under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) to the extent the author can license them. This grant expressly includes those original elements when built into Blender files by the scripts or retained in exports. **Commercial use is not permitted under this licence.** Credit w1379, link to the project and licence, indicate changes, and share adaptations under the same or a compatible licence. Third-party terms, statutory exceptions, rights in the underlying characters, likeness rights and trademarks are unaffected. The performers depicted or referenced did not participate or endorse this fan production. Retain the applicable credits above when sharing. The two original scene repositories remain available under their own terms.
