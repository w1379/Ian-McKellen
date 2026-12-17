"""Turn an assembled working model into a portable, script-free asset.

Run inside Blender on work/q01.blend. Text data in the file contain user
instructions only. No startup handler, linked library or installed add-on.
"""
from pathlib import Path
import sys,os,math,argparse,re
import bpy
from mathutils import Vector,Matrix
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
import studio as st
from controls import MASTER,set_pose
from poses import poses
D=bpy.data
S=st.SCN
def protect_fold():
    """Avoid embossing both surfaces in a compressed crease.
    Weights are assigned before subdivision on the same underlying skin.
    No pose controls are remapped. The shader microrelief stays unaltered.
    """
    import numpy as np
    obj=D.objects['Ian   |   face']
    dis=next(m for m in obj.modifiers if m.type=='DISPLACE')
    with np.load(st.WORK/'face.npz') as form:
        x=form['verts'][:,0]
        f,k,t=form['feat'].T
    radial=np.sqrt(((t-31.44)/2.81)**2+((k-7.58)/1.41)**2)
    q=np.clip((1.34-radial)/.74,0.,1.)
    q=q*q*(3.-2.*q)*(f==-1)*(x<0.)
    group=obj.vertex_groups.new(name='Dermis  /  Compression relief')
    ids=np.flatnonzero(q>.001)
    for i in ids:group.add([int(i)],float(q[i]*.975),'REPLACE')
    dis.vertex_group=group.name
    dis.invert_vertex_group=True
    print('RELIEF',len(ids),group.name,flush=True)

def movement():
    controls=D.collections['00  |  Portrait controls']
    root=st.object_('Head   /   Move',None,controls)
    root.empty_display_type='CIRCLE'
    root.empty_display_size=.036
    root['Note']='Move or turn the complete head here. Face controls are independent.'
    members={o.name:o for c in S.collection.children if c.name[:2] in ('01','02','03','04','05')
               for o in c.all_objects}
    for name,obj in members.items():
        if obj.parent or name.startswith('Internal'):continue
        obj.parent=root
        obj.matrix_parent_inverse=Matrix.Identity(4)
    # Controllers stay independent of the object transform. All moving
    # coordinate systems (GN samplers, eyes and jaws) remain head-local.
    bpy.context.view_layer.update()
    return root

def clay():
    import sittings
    h=D.objects['Ian   |   face']
    for mod in list(h.modifiers):
        if mod.type=='DISPLACE':h.modifiers.remove(mod)
    for ob in list(D.collections['05  |  Strands'].objects):
        bpy.data.objects.remove(ob,do_unlink=True)
    D.collections.remove(D.collections['05  |  Strands'])
    sittings.set_lights('atelier')
    for o in D.cameras:o.dof.use_dof=False
    # Flat mineral study. A clear cornea and the three-dimensional iris
    # retain the true pupil opening. The entire study uses no image maps.
    face=st.plain('Clay  /  Sitter',(.378,.365,.354),.62,.26)
    return_=st.plain('Clay  /  Return',(.172,.17,.163),.62,.28)
    helmet=st.plain('Clay  /  Metalwork',(.205,.198,.19),.49,.34)
    dark=st.plain('Clay  /  Recess',(.016,.014,.014),.71,.22)
    tooth=st.plain('Clay  /  Enamel',(.406,.387,.365),.5,.34)
    iris=st.plain('Clay  /  Iris',(.087,.095,.098),.57,.25)
    wet=st.plain('Clay  /  Margin',(.286,.269,.267),.31,.46)
    globe=st.plain('Clay  /  Globe',(.417,.395,.371),.37,.34)
    glass=st.plain('Clay  /  Cornea',(.066,.075,.081),.27,.26)
    tree=glass.node_tree
    from optics import _node,_output,_mix
    tree.nodes.clear()
    l=_node(tree,'LightPath','',-675,186)
    glass1=_node(tree,'BsdfGlass','',-363,72,Color=(1.,1.,1.,1.),Roughness=.062,IOR=1.34)
    clear=_node(tree,'BsdfTransparent','',-361,-147)
    mix=_mix(tree,'',glass1,clear,l.outputs['Is Shadow Ray'],-61,92)
    _output(tree,mix,163,97)
    for ob in list(D.objects):
        if ob.type!='MESH':continue
        for i,source in enumerate(ob.data.materials):
            name=source.name
            if ob==h:dest=return_ if i in [1,2] else face
            elif ob.name.startswith('Globe ·'):dest=globe if i==0 else glass
            elif ob.name.startswith('Iris ·'):dest=iris if i==0 else dark
            elif ob.name.startswith(('Lens ·','Chamber ·')):dest=dark
            elif ob.name.startswith('Optics ·'):dest=wet
            elif name.startswith('Helmet'):dest=helmet
            elif name.startswith('Enamel'):dest=tooth
            elif name.startswith('Oral recess'):dest=dark
            else:dest=return_
            ob.data.materials[i]=dest
    for letter in 'RL':
        pv=D.objects['Gaze · '+letter]
        for k in list(pv.keys()):
            if k not in ('globe_radius_mm','corneal_apex_mm','forward'):del pv[k]
    D.orphans_purge(do_recursive=True)
    print('CLAY',len(D.images),'images left',flush=True)
    assert not any(im.source=='FILE' for im in D.images)
    set_pose('rest',extra={})

def guide(raw):
    titles=['中性','决意','愤怒','回望','侧笑','笑意','闭眼','悲悯','张口 A','圆唇 O','展唇 I','舌尖抬起 L','大笑','凝视','迎光微笑','开怀','倾听','抗争']
    rows='\n'.join([f'    {i:>2}    {name:<12}  {titles[i]}' for i,name in enumerate(poses)])
    kind='形体研究  /  无图像、无毛发、无微位移' if raw else '完整肖像  /  所有图像已打包'
    text=D.texts.new('00   /   阅读我 · Read me')
    text.write(f"""MAGNETO      /      IAN McKELLEN
{kind}

当前文件是一件可调姿态的静态头雕。  F12 使用当前相机渲染。
默认以实体模式打开。使用小键盘 0 查看相机，按住鼠标中键可自由环绕。

在 Outliner 展开 00  |  Portrait controls 。
选中 00   /   Portrait ，在物体属性的「自定义属性」中设置下列四项。

  Pose        主姿态序号
  Pose B      第二姿态序号
  Mix         从主姿态到第二姿态的混合权重。0 为主，1 为第二
  Amount      预设总强度。手动偏移独立于本项

{rows}

例    Pose 1，Pose B 16，Mix 0.40，Amount 0.85。
01–06 六组独立滑杆都是加减量。正 x 在正面观察时指向画面右侧。
.L 表示演员自己的左侧，.R 表示演员自己的右侧。
LookX 与 LookZ 单位为度，Converge 控制双眼内聚。Blink 可以分左右。
清零手动偏移并把 Pose 和 Mix 设为 0 返回中性。请在原文件副本中试调。
要一起移动或旋转头、头盔、牙齿与眼球，请选 Head   /   Move。
请勿直接覆盖带驱动的形态键、眼球和下颌转轴。无须启用自动运行脚本。

Use Object Properties › Custom Properties on 00   /   Portrait.
Pose and Pose B select two studies. Mix blends their input channels.
Amount controls the preset contribution. Groups 01–06 add independent offsets.
Head   /   Move is the common parent of the geometry. Render with F12.
""")
    text.use_module=False
    text.use_fake_user=True
    return text

def interface(raw):
    master=D.objects[MASTER]
    for ob in list(bpy.context.selected_objects):ob.select_set(False)
    master.select_set(True)
    bpy.context.view_layer.objects.active=master
    for c in S.collection.children:
        if c.name[:2] in ('90','91'):
            for o in list(c.all_objects):
                if o.type=='MESH':o.hide_set(True)
                if o.type=='LIGHT':o.hide_select=True
    S.name='Magneto   /   '+('Clay' if raw else 'Portrait')
    S.render.filepath='//renders/'+('Clay' if raw else 'Magneto')+'.png'
    S.render.image_settings.color_depth='16'
    S.render.use_persistent_data=False
    S.render.use_file_extension=True
    S.render.resolution_percentage=100
    S.cycles.samples=112 if raw else 192
    S.cycles.adaptive_threshold=.008 if not raw else .011
    S.camera=D.objects['vigil' if raw else 'crown']
    st.frame(S.camera.name,1800 if raw else 2400)
    for img in D.images:
        if img.source!='FILE': continue
        if not img.packed_file:img.pack()
        filename=Path(img.filepath).name
        img.filepath_raw='//Textures/'+filename
        for entry in img.packed_files:
            if not entry.is_property_readonly('filepath'):entry.filepath=img.filepath_raw
    doc=guide(raw)
    for screen in D.screens:
        for a in screen.areas:
            space=a.spaces.active
            if a.type=='VIEW_3D':
                space.lens=62.
                space.clip_start=.001
                space.clip_end=25.
                ov=space.overlay
                ov.show_extras=False
                ov.show_floor=False
                ov.show_axis_x=False
                ov.show_axis_y=False
                ov.show_cursor=False
                ov.show_relationship_lines=False
                ov.show_object_origins=False
                if hasattr(ov,'show_ortho_grid'):ov.show_ortho_grid=False
                sh=space.shading;sh.type='SOLID'
                sh.light='STUDIO'
                try:sh.studio_light='studio.sl'
                except Exception:pass
                sh.color_type='MATERIAL'
                sh.background_type='VIEWPORT'
                sh.background_color=(.027,.033,.045)
                sh.show_cavity=True;sh.cavity_type='BOTH'
                sh.cavity_ridge_factor=.53;sh.cavity_valley_factor=.83
                sh.curvature_ridge_factor=.43;sh.curvature_valley_factor=.51
                sh.show_specular_highlight=True
                space.overlay.show_outline_selected=False
                view=space.region_3d
                view.view_perspective='PERSP'
                view.view_location=Vector((0.,.058,-.012))
                view.view_rotation=Vector((-.19,-1.,.017)).to_track_quat('Z','Y')
                view.view_distance=.535
            if a.type=='TEXT_EDITOR':space.text=doc
            if a.type=='PROPERTIES':
                try:space.context='OBJECT'
                except Exception: pass
    bpy.context.view_layer.update()

def publish(raw=False,folder='deliver'):
    if raw:clay()
    else:
        protect_fold()
        set_pose('defiance',extra={})
    movement()
    cams=D.collections['91  |  Camera']
    for key in ('side','profile','right'):
        old=D.objects.get(key)
        if old and old.type=='CAMERA':D.objects.remove(old,do_unlink=True)
        cam=st.camera(key,cams)
        if not raw:
            from cinematography import dress
            dress(cam,'forge',key,22.)
    D.orphans_purge(do_recursive=True)
    interface(raw)
    target=st.ROOT/folder/('Sculpt.blend' if raw else 'Magneto.blend')
    target.parent.mkdir(exist_ok=True,parents=True)
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(target),relative_remap=False,compress=True)
    print('SAVED',target,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--clay',action='store_true')
    a.add_argument('--folder',default='deliver')
    cfg=a.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    publish(cfg.clay,cfg.folder)
