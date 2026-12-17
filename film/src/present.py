"""Label and lay out the working copies, without touching a source project."""
from pathlib import Path
import argparse,sys,bpy,math
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(SRC))
from editlist import CUT,W,H
def guide(num):
    title=f'MAGNETO    /    THE IRON RING\nEDINBURGH     •     {W} × {H}     •     30 fps\n\n'
    texts={
    1:"""01    /    ERIK    •    表演

这份工程包含 A、B、C、D、F、G 六组镜头。
841–1089 是第二组外景的剪辑位置，时间保留。
动作、口形、眼神、呼吸、走姿、颈部和衣料都可单独编辑。

人物控制放在 00  |  Portrait controls。
表情曲线放在 Erik 命名的动作中。
编辑 Mouth 的 Seal、Labiodental 和 Drape 可调整唇缘支撑。
Midface 的两条 Glide 曲线调节颊部传动。
表情、口腔、披风和发梢都在同一条拍摄时间轴上。
拍摄使用 Cycles，摄像机焦点也有独立曲线。
有些控制器和不可见的场外布景在视图中默认收起。

This set holds the walking and listening performance.
No script execution is needed for playback or posing.
For a different take, duplicate the relevant action or edit its curves.
""",
    2:"""02    /    WAVERLEY    •    老城

841–974    桥面开始的仰拍，22.7 mm
975–1089   屋顶之间，56.1 mm

这里保留桥、街道、雨水、屋檐和鸥群。天空通道透明。
渲染时保留 Combined 和 Mist 两个通道。
将两组天空机位的参数记录在 Data 下。
切换机位时相邻摄影机均有快门延伸。
需要移动相机时，同步调整天体机位并重算投影。

The street pass feeds premultiplied radiance and integrated mist to air.glsl.
The finished composite can be viewed in Picture/E1.mov and Picture/E2.mov.
""",
    3:"""03    /    ORBIT    •    另一颗地球

841–974    桥面远景
975–1089   长焦近景

保留《吞食者》的原生地球、云带、火山裂谷、钢铁环体和索系。
渲染以透明背景输出线性 RGBA。地球的全球贴图署名保留在文本编辑器中。
这里只包含天体摄影。天空、云层以及老城遮挡在后期按相机投影完成。
本片声音在 Cut.blend 和 Sound 目录。

This scene operates in the orbital coordinate system.
See Data/trajectory_Sea10.json for the angular projection into the city plate.
The two views change focal length at the same frame as the street cameras.
"""}
    detail=''.join(f'{tag:>3}   {i:04d} – {j:04d}    {name}\n' for tag,name,i,j,_,_ in CUT)
    return title+texts[num]+'\n'+detail+'\n完整剪辑见同目录下的 Cut.blend，母版与成片位于上一级。'
def run(dest):
    s=bpy.context.scene;d=bpy.data
    num=int(dest.name[:2])
    from bpy import context as ctx
    text=d.texts.new('00     /     THE IRON RING    •    导览')
    text.write(guide(num))
    text.use_fake_user=True;text.use_module=False
    # Legacy readme files describe the unmixed parent sets. Keep credits.
    for t in d.texts:
        if t!=text and t.name.startswith(('Read me','READ ME','Film music','制作手记','Read Me')):
            t.name='Original  /  '+t.name
    s.frame_set(s.frame_start)
    s.render.filepath='//Frames/'+dest.stem+'/f####'
    s.render.resolution_x=W;s.render.resolution_y=H;s.render.resolution_percentage=100
    s.render.fps=30;s.render.fps_base=1.
    s.render.use_motion_blur=True
    s.render.motion_blur_shutter=.463
    s.render.use_overwrite=False
    s.render.use_placeholder=False
    if num==2:
        s.cycles.samples=106;s.cycles.adaptive_threshold=.0097
    elif num==3:
        s.cycles.samples=640;s.cycles.adaptive_threshold=.0032
    s['Picture']='THE IRON RING'
    s['Edit']='Cut.blend'
    s['Display']='AgX dailies. Film trim is applied with negative.py at print time.'
    for screen in d.screens:
        for area in screen.areas:
            v=area.spaces.active
            if area.type=='TEXT_EDITOR':
                v.text=text;v.show_word_wrap=True;v.top=0;v.show_region_ui=False
            if area.type=='VIEW_3D' and (screen==ctx.screen or screen.name in ('Layout','Animation')):
                v.shading.type='SOLID'
                v.shading.color_type='MATERIAL'
                v.overlay.show_overlays=False
                v.show_gizmo=False
                v.show_region_ui=False
                v.use_local_camera=False
                v.camera=s.camera
                v.region_3d.view_perspective='CAMERA'
                v.region_3d.view_camera_zoom=16.
                v.region_3d.view_camera_offset=(0.,0.)
                if num==3:v.clip_end=max(v.clip_end,20000.)
            elif area.type=='PROPERTIES' and screen==ctx.screen:v.context='OUTPUT'
            elif area.type in ('GRAPH_EDITOR','DOPESHEET_EDITOR'):
                if hasattr(v,'show_seconds'):v.show_seconds=True
    dest.parent.mkdir(exist_ok=True,parents=True)
    ctx.preferences.filepaths.save_version=0
    print('PACKAGE',num,s.name,s.camera.name,len(s.objects),len(d.materials),len(d.actions),flush=True)
    if dest==Path(d.filepath).resolve():raise ValueError('The input and project copy need separate names')
    bpy.ops.wm.save_as_mainfile(filepath=str(dest),check_existing=False,compress=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    run(a.output.resolve())
