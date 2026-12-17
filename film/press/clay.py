"""A second exposure of the animated meshes, through the original gate, in untextured clay."""
import bpy as b,sys,time,os,argparse
from pathlib import Path
from mathutils import Vector
HERE=Path(__file__).resolve().parent
F=HERE.parent
sys.path[:0]=[str(HERE),str(F/'src'),str(F.parent/'src')]
from takes import CUT,window
import studio as st
import location
s=b.context.scene
D=b.data
def material(name,value,rough=.6,shine=.27):
    return st.plain('Porcelain · '+name,(value*1.035,value*1.012,value*.971),rough,shine)

def sculpt():
    for c in s.collection.children:
        if c.name[:2] in ('05','09','10','90','91'):
            c.hide_render=c.hide_viewport=True
    for c in ('D  |  Raised nap','E  |  After rain'):
        D.collections[c].hide_render=True
    face=D.objects['Ian   |   face']
    for m in list(face.modifiers):
        if m.type=='DISPLACE':m.show_render=False
        if m.name=='Limit surface':m.render_levels=1
    skin=material('Sitter',.38)

    lip=material('Interior',.17)
    helm=material('Shell',.26,.46,.34)
    garment=material('Garment',.175)
    dark=material('Recess',.012)
    tooth=material('Enamel',.42,.53)
    iris=material('Iris',.073,.52)
    wet=material('Margin',.25,.34,.42)
    globe=material('Sclera',.397,.38,.34)
    glass=material('Cornea',.08)
    tree=glass.node_tree
    from optics import _node,_output,_mix
    tree.nodes.clear()
    light=_node(tree,'LightPath','',-675,186)
    pane=_node(tree,'BsdfGlass','',-363,72,Color=(1.,1.,1.,1.),Roughness=.064,IOR=1.34)
    clear=_node(tree,'BsdfTransparent','',-361,-147)
    _output(tree,_mix(tree,'',pane,clear,light.outputs['Is Shadow Ray'],-61,92),163,97)
    shell=set(D.collections['03  |  Corona'].all_objects)
    coat=set(D.collections['06  |  Wardrobe'].all_objects)
    for ob in list(s.objects):
        if ob.type=='CURVES' or ob.name.startswith('Mist   |'):ob.hide_render=True
        if ob.type!='MESH' or ob.hide_render:continue
        for j,source in enumerate(ob.data.materials):
            name=source.name if source else ''
            if ob==face:dest=lip if j in (1,2) else skin
            elif ob in shell:dest=helm
            elif ob in coat:dest=garment
            elif ob.name.startswith('Globe ·'):dest=globe if j==0 else glass
            elif ob.name.startswith('Iris ·'):dest=iris if j==0 else dark
            elif ob.name.startswith(('Lens ·','Chamber ·')):dest=dark
            elif ob.name.startswith('Optics ·'):dest=wet
            elif name.startswith('Enamel'):dest=tooth
            elif name.startswith('Oral recess'):dest=dark
            else:dest=lip
            ob.data.materials[j]=dest
    s.world=D.worlds.new('Gallery')
    s.world.use_nodes=True
    t=s.world.node_tree
    bg=next(n for n in t.nodes if n.type=='BACKGROUND')
    bg.inputs[0].default_value=(.046,.054,.063,1.)
    bg.inputs[1].default_value=1.
    s.view_settings.view_transform='AgX'
    s.view_settings.look='AgX - Medium High Contrast'
    s.view_settings.exposure=-.54
    root=D.objects['00   /   Waverley Bridge']
    def soft(tag,xyz,size,watts,tone=(1.,1.,1.)):
        data=D.lights.new(tag,'AREA')
        o=D.objects.new(tag,data)
        s.collection.objects.link(o)
        o.parent=root
        o.location=xyz
        o.rotation_euler=(Vector((0,0,-.016))-o.location).to_track_quat('-Z','Y').to_euler()
        data.energy=watts
        data.shape='DISK'
        data.size=size
        data.color=tone
    soft('High silk',(-.57,-.396,.59),.343,18.55,(1.,.971,.94))
    soft('Card',(.38,-.61,.19),.62,3.85,(.9,.95,1.))
    soft('Gallery strip',(.32,.38,.27),.302,14.55,(.87,.927,1.))
    soft('Paper',(-.015,-.288,-.42),.42,.55)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frames',nargs='+',type=int)
    p.add_argument('--dest',type=Path,default=F/'work'/'Press'/'Clay')
    p.add_argument('--samples',type=int,default=40)
    p.add_argument('--replace',action='store_true')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    a.dest.mkdir(parents=True,exist_ok=True)
    location.optics(s)
    sculpt()
    c=s.cycles
    r=s.render
    r.resolution_x=2560;r.resolution_y=1072
    r.use_motion_blur=True;r.motion_blur_shutter=.463
    r.use_border=r.use_crop_to_border=True
    r.border_min_y=0.;r.border_max_y=1.
    r.image_settings.file_format='PNG'
    r.image_settings.color_depth='16'
    r.image_settings.color_mode='RGB'
    r.image_settings.compression=10
    r.use_simplify=True;r.simplify_subdivision_render=1
    c.samples=a.samples
    c.adaptive_threshold=.012
    c.use_adaptive_sampling=True;c.adaptive_min_samples=6
    c.use_animated_seed=False
    c.use_denoising=True
    if hasattr(c,'denoising_use_gpu'):c.denoising_use_gpu=True
    c.max_bounces=4;c.diffuse_bounces=2;c.glossy_bounces=2;c.transmission_bounces=4
    def validate(image):
        if not image.is_file():return False
        with image.open('rb') as h:
            h.seek(16)
            size=tuple(int.from_bytes(h.read(4),'big') for _ in range(2))
            if size!=(1280,1072):return False
            h.seek(-8,2)
            return h.read(4)==b'IEND'
    def path(i):
        return a.dest.resolve()/f'{i:04}.png'
    t=[0.]
    def complete(scene,*_):
        f=scene.frame_current
        tmp=path(f).with_name('writing-'+path(f).name)
        if not validate(tmp):raise RuntimeError(tmp.name)
        os.replace(tmp,path(f))
        print('CLAY',f,scene.camera.name,round(time.perf_counter()-t[0],3),flush=True)
        t[0]=time.perf_counter()
    b.app.handlers.render_write.append(complete)
    if a.frames:
        for f in a.frames:window(f)
    for cam,lo,hi,x in CUT:
        wanted=[i for i in range(lo,hi+1) if (not a.frames or i in a.frames) and (a.replace or not validate(path(i)))]
        ranges=[]
        for i in wanted:
            if ranges and i==ranges[-1][-1]+1:ranges[-1].append(i)
            else:ranges.append([i])
        for span in ranges:
            s.frame_end=span[-1];s.frame_start=span[0];s.frame_step=1
            s.frame_set(span[0])
            assert s.camera.name.startswith(cam+' ')
            r.border_min_x=x/2560.;r.border_max_x=(x+1280)/2560.
            r.filepath=str(a.dest.resolve()/'writing-####')
            t[0]=time.perf_counter()
            b.ops.render.render(animation=True)
            assert all(validate(path(k)) for k in span)
    b.app.handlers.render_write.remove(complete)
if __name__=='__main__':main()
