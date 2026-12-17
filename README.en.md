# Magneto · Realistic human modeling with GPT-6.3 Astra and Blender

[中文版](README.md)　/　[Creative prompts](docs/prompt.en.md)　/　[Portrait](docs/portrait.md)　/　[Film production](docs/film.md)　/　[Credits](THIRD_PARTY.md)

Can you recognize Ian McKellen as Magneto from *X-Men* by the shape of his eyes and mouth alone? The clay render strips away the skin textures and beard so you can judge the likeness for yourself.

For this 3D character modeling case study, I used GPT-6.3 Astra in Codex to write Python scripts that build the head, helmet and facial controls from an empty scene. [Rebuild the portrait](REBUILD.md) to inspect the clay model and the shaded version as separate, editable `.blend` files.

**[Explore the 3D portrait and watch The Iron Ring](https://w1379.com/en/works/magneto/)**　/　[Bilibili](https://www.bilibili.com/video/BV1HsmXzXESD/)　/　[X](https://x.com/w1379_/status/2133388597793558759)

![The first frame on Waverley Bridge](docs/gallery/bridge.webp)

I animated the portrait for *The Iron Ring*, a 50-second fan film in which a second Earth breaks through from a parallel universe into the skies over Edinburgh.

The two images below show the same expression from the same camera. [Drag the slider](https://w1379.com/en/works/magneto/#portrait) to compare the eyelids, cheeks and corners of the mouth in clay and in the finished render.

<p align="center">
  <a href="docs/gallery/foundry.webp"><img src="docs/gallery/foundry.webp" width="49%" alt="Resolve and attention"></a>
  <a href="docs/gallery/sculpt.webp"><img src="docs/gallery/sculpt.webp" width="49%" alt="Same camera and expression in clay"></a>
</p>

## Facial expressions

<p align="center">
  <a href="docs/gallery/wry.webp"><img src="docs/gallery/wry.webp" width="32%" alt="Wry smile"></a>
  <a href="docs/gallery/regard.webp"><img src="docs/gallery/regard.webp" width="32%" alt="Side glance"></a>
  <a href="docs/gallery/above.webp"><img src="docs/gallery/above.webp" width="32%" alt="Looking up"></a>
</p>
<p align="center">
  <a href="docs/gallery/still.webp"><img src="docs/gallery/still.webp" width="32%" alt="Eyes closed"></a>
  <a href="docs/gallery/listen.webp"><img src="docs/gallery/listen.webp" width="32%" alt="Listening"></a>
  <a href="docs/gallery/wrath.webp"><img src="docs/gallery/wrath.webp" width="32%" alt="Anger"></a>
</p>

All six studies come from a single mesh. Start with a blend of two expressions, then adjust gaze, lids, cheeks, lips, jaw and tongue. The rig has **18 starting poses, 56 manual controls and 64 facial shape keys**. Eyebrows, lashes and beard follow the deforming skin.

### Realistic human modeling examples to try in Blender

After you [rebuild the portrait](REBUILD.md), open `deliver/Magneto.blend` or `deliver/Sculpt.blend`. Select `00 / Portrait` under `00 | Portrait controls` in the Outliner, then open **Object Properties → Custom Properties**.

- **Recreate the [Foundry expression](docs/gallery/foundry.webp).** Blend resolve (`Pose = 1`) with listening (`Pose B = 16`). Set `Mix = 0.4` and `Amount = 0.85`. Move the mix slider to see how the expression changes around the eyes.
- **Watch the eyelids follow the gaze.** Start from a neutral pose, set `LookX` to 12°, then slowly raise `LookZ` to 6°. Watch the upper lids as the irises move.

[The portrait notes](docs/portrait.md) describe the shapes, measurements and controls. The scripts calculate the geometry using local measurements and procedural modelling. No character mesh, face scan or stock expression library is included.

## From a chess piece to a planet

![The other Earth over the Old Town](docs/gallery/earth.webp)

The bridge and skyline come from [Edinburgh Through the Lens](https://github.com/w1379/Edinburgh-Through-the-Lens). The other Earth and its industrial ring come from [The Devourer](https://github.com/w1379/Devourer). The [set builder](tools/sets.py) checks out specific revisions and builds each scene locally. Lighting, weather, visibility, orbit and cameras for this film live in this repository.

The film runs at **2560 × 1072, 30 fps** with English dialogue and 48 kHz stereo sound. After the last metallic resonance, the two sharing editions add 12.5 seconds of side-by-side performance. The clay pass uses the original animation, camera and shutter. The three moments show speech, a change of gaze and a smile.

![Final render and clay pass at the same instant](docs/gallery/performance.webp)

## Rebuild

The reference setup is Windows 11, Python 3.12, Blender 5.2.5 LTS, 32 GB RAM and a 16 GB RTX GPU. Use a writable working directory. The full production needs OpenGL 4.3, OptiX, Git and a full FFmpeg build with FFprobe, zscale, libass, ProRes, x264 and AMR-WB encoding. Allow about 80 GB of free space. Put Blender on PATH or set `BLENDER_BIN` to its executable.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-full.txt
& $py run.py check inputs head preview
```

The first build fetches the two sets and two skies. The production starts with selected synthetic takes and measured surface parameters. No voice model or API key is required. Inspect the two full-resolution frames in `film/work/screen/Proof/` before committing to a long render.

```powershell
& $py run.py feature editions covers portraits
```

| Output | Location |
| --- | --- |
| Textured portrait and clay sculpt | `deliver/Magneto.blend` and `deliver/Sculpt.blend` |
| Three sets, performance data, edit and sound stems | `film/masters/Project/` |
| 50-second ProRes master and caption-selectable MP4 | `film/masters/` |
| 62.5-second Chinese-subtitled film and two covers | `film/share/Bilibili/` |
| 62.5-second English-subtitled film | `film/share/X/` |
| Additional 16-bit portraits and thumbnail plates | `film/work/Press/Still/` |

For just the head, install `requirements.txt` in the new environment and run `& $py build.py model`. Try `& $py build.py render --draft --sheets 01_Crown 07_Clay` for two quick proofs. To generate the full offline album after the film and portraits, run `build.py render`, `film/press/photos.py` and `film/press/album.py` with the full Python environment.

Keep personal edits separate. Repeating a build rewrites generated files. The film renderer reuses valid EXRs after an interruption. When changing a shot, use a new `--roll` for tests or archive the previous generated frames before the next full render. See the [production guide](docs/film.md) for individual shots and recovery.

[Shot list](film/docs/Production.md) · [Performance](film/docs/Articulators.md) · [Camera](film/docs/Optical.md) · [Wardrobe](film/docs/Wardrobe.md) · [Orbit](film/docs/Orbit.md) · [Sound](film/docs/Sound.md)

## Licence

© 2026 [w1379](https://github.com/w1379) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

This licence covers the author's original Python and GLSL code, modelling, animation, pictures and sound design to the extent the author can license them. **It also covers these original elements in the Blender files (`.blend`) built by the scripts. Commercial use is not permitted under this licence.** Give credit, link to the source and licence, note changes and share adaptations under the same or a compatible licence.

An independent fan production with synthetic voices. The actors did not perform in or endorse this film. Rights in the underlying characters, likenesses, marks, upstream software and third-party assets remain with their respective owners. Read the [licence](LICENSE) and [credits and scope](THIRD_PARTY.md).
