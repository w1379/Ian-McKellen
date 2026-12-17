"""Blender scene builder for the photographic portrait. Run with --factory-startup -b."""
import sys,os,time,math,argparse
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector,Matrix,Euler
from math import sin,cos,pi,radians
SRC=Path(__file__).resolve().parent
ROOT=SRC.parent
sys.path.insert(0,str(SRC))
os.chdir(ROOT)
WORK=ROOT/'work'
SCALE=np.array([.001,-.001,.001])
SCN=bpy.context.scene
def collection(name,parent=None):
    c=bpy.data.collections.new(name)
    (parent or SCN.collection).children.link(c)
    return c
def attach(o,c):
    c.objects.link(o)
    return o
def object_(name,data,col):
    return attach(bpy.data.objects.new(name,data),col)
def mm(x,d,z):return (x*.001,-d*.001,z*.001)
def color(col,fac=1):return tuple(c*fac for c in col)+(1.,)
def setinput(node,key,val):
    if key in node.inputs:
        node.inputs[key].default_value=val
def plain(name,col,rough=.56,spec=.34,metal=0):
    mat=bpy.data.materials.new(name)
    mat.diffuse_color=color(col)
    mat.use_nodes=True
    p=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    setinput(p,'Base Color',color(col));setinput(p,'Roughness',rough)
    setinput(p,'Metallic',metal);setinput(p,'Specular IOR Level',spec)
    return mat
def meshobj(name,verts,faces,materials,col,indices=None,tri=None,sub=0,smooth=True,uv=None):
    mesh=bpy.data.meshes.new(name)
    o=object_(name,mesh,col)
    verts=np.ascontiguousarray(verts.reshape(-1,3)*SCALE,dtype=np.float32)
    quads=np.ascontiguousarray(faces,dtype=np.int32).reshape(-1,4)
    nt=0 if tri is None else len(tri)
    nf=len(quads)+nt
    poly=np.concatenate((quads.ravel(),tri.astype(np.int32).ravel())) if nt else quads.ravel()
    starts=np.r_[np.arange(0,quads.size,4),quads.size+np.arange(0,3*nt,3)].astype(np.int32)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set('co',verts.ravel())
    mesh.loops.add(len(poly))
    mesh.loops.foreach_set('vertex_index',poly)
    mesh.polygons.add(nf)
    mesh.polygons.foreach_set('loop_start',starts)
    if smooth:mesh.polygons.foreach_set('use_smooth',np.ones(nf,bool))
    for m in materials:mesh.materials.append(m)
    if indices is not None:
        ix=np.zeros(nf,np.int32)
        ix[:len(indices)]=indices
        mesh.polygons.foreach_set('material_index',ix)
    mesh.update()
    if uv is not None:
        layer=mesh.uv_layers.new(name='Portrait')
        if len(uv)==len(poly):
            uvp=np.ascontiguousarray(uv,np.float32)
        else:
            uvp=np.ascontiguousarray(uv[poly],np.float32)
            q=uvp[:quads.size,0].reshape(quads.shape)
            q[(np.ptp(q,axis=1)[:,None]>.6)&(q<.45)]+=1.
        layer.data.foreach_set('uv',uvp.ravel())
    if sub:
        mod=o.modifiers.new('Limit surface','SUBSURF')
        mod.levels=min(1,sub);mod.render_levels=sub
        mod.show_only_control_edges=True
    return o
def grid(w,h,flip=False):
    ix=np.arange(w*h).reshape(h,w)
    a=ix[:-1]
    f=np.stack((a,np.roll(a,-1,axis=1),np.roll(a,-1,axis=1)+w,a+w),axis=-1).reshape(-1,4)
    return f[:,::-1] if flip else f
def ball(name,center,rad,mat,col,scale=(1,1,1)):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=80,ring_count=48,radius=rad*.001,location=mm(*center))
    o=bpy.context.object; o.name=name
    for a in list(o.users_collection):a.objects.unlink(o)
    attach(o,col);o.scale=scale
    o.data.materials.append(mat)
    o.data.polygons.foreach_set('use_smooth',np.ones(len(o.data.polygons),bool))
    return o
def mockeye(side,col):
    # Gray study only. Fixed dome of the same envelope as the optical assembly.
    mats=[plain('Pearl',(.385,)*3,.3),plain('Graphite',(.116,)*3,.36),plain('Coal',(.02,)*3,.3)]
    a=np.linspace(-pi,pi,120,endpoint=False)[None]
    t=np.linspace(-pi+.001,-.001,142)[:,None]
    r=-12.1*np.sin(t)
    d=np.where(t<-pi/2,12.1*np.cos(t),np.maximum(12.1*np.cos(t),13.05-r*r/(7.95+np.sqrt(np.maximum(0,7.95**2-.76*r*r)))))
    ox,od,oz=(32.02*side,-12.76,-.30) if side==1 else (31.97*side,-12.52,.26)
    v=np.stack(np.broadcast_arrays(ox+r*np.cos(a),od+d,oz+r*np.sin(a)),axis=-1)
    f=grid(a.size,t.size)
    tab=np.where(d>12.73,2,np.where(d>10.6,1,0))
    ix=np.repeat(tab[:-1,0],a.size)
    obj=meshobj('Axis',v,f,mats,col,ix)
    return obj
def new():
    global SCN
    bpy.ops.wm.read_factory_settings(use_empty=True)
    SCN=bpy.context.scene
    SCN.unit_settings.system='METRIC'
    SCN.unit_settings.length_unit='MILLIMETERS'
    SCN.render.engine='CYCLES'
    SCN.render.resolution_percentage=100
    SCN.render.film_transparent=False
    SCN.render.image_settings.file_format='PNG'
    SCN.render.image_settings.color_depth='8'
    SCN.render.image_settings.color_mode='RGB'
    SCN.view_settings.view_transform='AgX'
    SCN.view_settings.look='AgX - Medium High Contrast'
    SCN.cycles.max_bounces=6
    SCN.cycles.transmission_bounces=5
    SCN.cycles.transparent_max_bounces=8
    SCN.cycles.diffuse_bounces=2
    SCN.cycles.glossy_bounces=3
    SCN.cycles.use_denoising=True
    SCN.cycles.use_adaptive_sampling=True
    SCN.cycles.adaptive_threshold=.016
    SCN.cycles.sample_clamp_indirect=5.
    gpu()
def gpu():
    pref=bpy.context.preferences.addons['cycles'].preferences
    try:
        pref.compute_device_type='OPTIX'
        pref.refresh_devices()
        for dev in pref.devices:dev.use=(dev.type=='OPTIX')
        if any(dev.use for dev in pref.devices):SCN.cycles.device='GPU'
    except Exception as ex:print(ex)
def lamps(studio,mode='soft'):
    import cinematography as film
    if mode in film.SETS:
        film.stage(studio,mode)
        return
    world=bpy.data.worlds.new('Studio | graphite')
    SCN.world=world
    world.use_nodes=True
    bg=next(n for n in world.node_tree.nodes if n.type=='BACKGROUND')
    bg.inputs[0].default_value=(.65,.67,.72,1)
    bg.inputs[1].default_value=.076
    def soft(name,loc,tgt,w,h,pow,rgb):
        dl=bpy.data.lights.new(name,'AREA')
        ob=object_(name,dl,studio)
        ob.location=mm(*loc)
        ob.rotation_euler=(Vector(mm(*tgt))-ob.location).to_track_quat('-Z','Y').to_euler()
        dl.shape='RECTANGLE';dl.size=w*.001;dl.size_y=h*.001
        dl.color=rgb;dl.energy=pow
        return ob
    if mode=='day':
        bg.inputs[1].default_value=.243
        bg.inputs[0].default_value=(.75,.746,.87,1.)
        soft('Sky  /  open',(-183,367,393),(0,5,-34),398,245,7.34,(1.,.927,.82))
        soft('Sky  /  left',(-351,178,106),(0,-31,-24),355,401,1.66,(1.,.88,.814)).visible_glossy=False
        soft('Paper  /  fill',(290,290,115),(0,-22,-51),234,410,2.33,(.9,.95,1.))
        soft('Table  /  bounce',(-40,186,-314),(0,-20,-70),330,470,.84,(1.,.76,.61))
        soft('Rear  /  rim',(-132,-280,358),(0,-99,7),461,184,8.67,(1.,.956,.901))
        return
    if mode=='atelier':
        bg.inputs[1].default_value=.062
        soft('Skylight  /  sharp',(-209,321,342),(0,5,-29),134,128,5.55,(1.,.959,.904))
        soft('Foam  /  large',(223,378,79),(0,-20,-39),342,348,1.04,(.93,.957,1.)).visible_glossy=False
        soft('Rim  /  plaster',(218,-334,162),(0,-45,2),186,252,4.25,(.842,.911,1.))
        soft('Table  /  bounce',(-34,166,-319),(0,-24,-74),249,170,.27,(1.,.968,.921))
        return
    if mode=='sky':
        bg.inputs[1].default_value=.138
        soft('Cloud | left',(-198,250,394),(0,0,-14),310,243,8.2,(1,.974,.917))
        soft('Cloud | right',(272,160,222),(0,-18,-28),473,371,2.13,(.95,.96,1))
        soft('Cloud | reflected',(-164,-262,85),(0,-60,25),395,400,2.4,(.94,.97,1))
        return
    if mode=='rake':
        bg.inputs[1].default_value=.045
        soft('Contour | high',(388,72,165),(0,-30,-15),140,273,5.,(1,.98,.94))
        soft('Contour | reflector',(-182,337,10),(0,-36,-18),280,420,1.02,(.91,.92,1.)).visible_glossy=False
        soft('Window | upper',(-272,626,172),(0,0,-1),80,97,.77,(1,.971,.932))
        soft('Contour | silver',(-164,-280,45),(0,-34,-3),138,284,4.6,(.95,.97,1))
        return
    soft('Porcelain | main',(-376,257,348),(0,-33,-25),300,325,6.3,(1,.94,.89))
    soft('Porcelain | bounce',(336,240,44),(0,-15,-10),417,502,1.16,(.77,.868,1.0))
    soft('Porcelain | reference',(-90,342,65),(0,0,0),80,32,.24,(.98,1,1))
    soft('Porcelain | edge',(180,-294,142),(0,-75,-8),174,285,6.9,(.86,.926,1))
    soft('Porcelain | floor',(-50,150,-360),(0,0,-76),320,460,.64,(1,.9,.83))
views={
 'nape':(-154.,1.3,0,(0,-102.,-48.),267.,261.,1210.),
 'back':(180.,2.,0,(0,-91.,-21.),251.,309.,1420.),
 'sitter':(-41.,-2.,0,(0,-69.,-27.),254.,299.,1380.),
 'full':(0.,1.,0,(0,-83.,-25.),246.,298.,1530.),
 'frontal':(0,0,0,(0,-62,-3),210,264,1360),
 'helmet':(-24,-3,0,(0,-43,-5),228,266,1260),
 'face':(0,0,0,(0,-8,-29),177,213,1220),
 'left':(-38,2,0,(0,-41,-20),211,247,1270),
 'right':(39,-2,0,(0,-66,-9),239,274,1290),
 'side':(89,0,0,(0,-85,-10),282,276,1540),
 'profile':(-85,1,0,(0,-85,-10),282,276,1410),
 'up':(-14,-31,0,(0,-9,-34),163,175,1070),
 'close':(9,0,0,(0,0,-25),142,137,1260),
 'detail':(14,1,0,(31,0,-5),76,59,890),
 'bridge':(12.,.8,-4.,(0,19.,-32.),76.,69.,1075.),
 'under':(4.,-46.,0.,(0,15.,-43.),96.,69.,895.),
 'alar':(-45.,-8.,0.,(0,19.,-35.),77.,70.,1010.),
 'muzzle':(1.,5.1,0.,(0,16.,-46.),87.,73.,1330.),
 'ala':(-47.,-6.1,0.,(-2,18.,-35.),86.,68.,1210.),
 'sill':(48.,-4.3,-3.,(8,16.,-32.),79.,67.,1010.),
 'nose':(-23,-26,0,(0,14,-44),92,77,972),
 'lips':(9,-8,0,(0,10,-72),91,64,980),
 'neutral':(0,0,0,(0,-50,-7),218,260,1370),
 'match':(-4.85338,4.77074,2.31486,(0,0,0),800/5.31396,960/5.31396,1448),
 'lat':(-34,-3.56,-9.4,(0,-23,-31),174,200,1212),
 'vigil':(-15.7,-1.8,-2.48,(0,-56.,-9.),223.,275.,1317.),
 'witness':(-17.6,1.96,-2.38,(0,-31.,-12.),189.,243.,1224.),
 'herald':(-26.,-4.8,0,(0,-57.,-8.),209.,266.,1106.),
 'oath':(14.8,1.,4.35,(0,-19.,-22.),159.,194.,1153.),
 'icon':(3.05,-3.9,-3.56,(0,-13.,-16.),227.,264.,1541.),
 'sight':(-9.62,1.96,-3.86,(0,1.,-5.),146.,83.5,1040.),
 'grim':(-1.3,-8.2,-7.42,(0,-32.,-16.),196.,212.,1702.),
 'warm':(29.74,.92,1.3,(0,-27.,-15.),198.,250.,1262.),
 'crown':(-3.88,-4.836,-10.212,(0,0,0),208.23,252.28,2292),
 'board':(10.23564,.888219,-4.64252,(0,0,0),670/4.90999,840/4.90999,1424.21),
 'arc':(.605,1.027,-.135,(0,0,0),360/1.66617,514/1.66617,1485),
 'portrait':(-34.78719,-1.59182,-10.02687,(0,0,0),790./6.10523,724./6.10523,1353.32789),
 'sun':(1.52,1.38,1.12,(0,0,0),400/2.35,510/2.35,1602),
 'garden':(-5.64,-9.47,1.41,(0,0,0),390/2.25,463/2.25,1664),
 'cbs':(5.36,-5.67,5.63,(0,0,0),346/1.97,361/1.97,1445),
 'both':(-4.85,4.77,2.31,(0.,2.,.7),121.,54.,1450.),
 'near':(-26.,-3.5,-6.61,(-31.,-1.1,-2.41),66.,47.,1126.),
 'far':(34.,-1.7,-2.13,(31.,-1.,-3.18),71.,48.,1052.),
 'wedge':(10,2,0,(40,0,-13),38,28,1035),
 'critic':(-90.5682,14.21387,13.5973,(0,0,0),640/4.160395,715/4.160395,1819.8),
 'liar':(-89.9166,-7.1772,18.0042,(0,0,0),800/3.20245,949/3.20245,2246.08)
}
def camera(name,col):
    yaw,pit,roll,target,w,h,dist=views[name]
    yaw,pit,roll=map(radians,(yaw,pit,roll))
    data=bpy.data.cameras.new(name)
    obj=object_(name,data,col)
    t=Vector(mm(*target))
    delta=Vector((sin(yaw)*cos(pit),-cos(yaw)*cos(pit),sin(pit)))
    obj.location=t+delta*dist*.001
    rot=(-delta).to_track_quat('-Z','Y')
    obj.rotation_euler=(rot.to_matrix()@Matrix.Rotation(roll,3,'Z')).to_euler()
    data.sensor_fit='HORIZONTAL'
    data.lens=36*dist/w
    data.clip_start=.002;data.clip_end=10
    if name=='match':
        data.shift_x=.23/800
        data.shift_y=(570.9246-300-480)/800
    if name=='critic':
        data.shift_x=.5-470.34728/640
        data.shift_y=(115.21-357.5)/640
    if name=='liar':
        data.shift_x=.5-581.7583/800
        data.shift_y=(468.4565-474.5)/800
    if name=='board':
        data.shift_x=.5-299.376/670
        data.shift_y=(253.185-420.)/670.
    if name=='portrait':
        data.shift_x=.5-492.22472/790.
        data.shift_y=(200.0397-362.)/790.
    if name=='sun':
        data.shift_x=.5-(314.-111)/400
        data.shift_y=(360.-170.-255.)/400
    if name=='garden':
        data.shift_x=.5-(324.-131.)/390.
        data.shift_y=(368.-197.-231.5)/390.
    if name=='cbs':
        data.shift_x=.5-(293.-120.)/346.
        data.shift_y=(230.-110.-180.5)/346.
    if name=='arc':
        data.shift_x=.5-181.83187/360
        data.shift_y=(263.67-257)/360
    if name=='crown':
        data.shift_x=-.0147*1260/1040
        data.shift_y=-.0308*1260/1040
    data.display_size=.055
    data.passepartout_alpha=1.
    data.dof.focus_distance=dist*.001
    return obj
def frame(name,w):
    h=round(w*views[name][5]/views[name][4])
    SCN.render.resolution_x=w
    SCN.render.resolution_y=h
def render(cam,name,w,dst):
    SCN.camera=cam
    frame(name,w)
    SCN.render.filepath=str(dst)
    bpy.ops.render.render(write_still=True)
def sculpt(a):
    face=np.load(WORK/a.npz)
    main=collection('01  |  Physiognomy')
    ocular=collection('02  |  Lenses')
    stages=collection('90  |  Light')
    cameras=collection('91  |  Camera')
    neutral=plain('Biscuit  /  neutral',(.375,.358,.334),.58,.32)
    inside=plain('Return  /  neutral',(.24,.224,.21),.48,.3)
    materials=[neutral,inside,inside,neutral]
    if a.skin:
        import skin
        materials=skin.skin(WORK/a.skin,a.bump,a.radius,a.sss,a.exposure)
    p=face['verts']+a.blink*face['blink']
    F=face['quads']
    mat=face['tag'][F[:,0]]
    # Continue the same tissue across the integrated nostril skin.
    if a.skin:mat[mat==3]=0
    uv=face['atlas'] if 'atlas' in face else (face['uv']+[249,140])/[498,280]
    if 'loop_uv' in face:uv=face['loop_uv']
    head=meshobj('Ian   |   face',p,F,materials,main,mat,face['tris'],a.sub,uv=uv)
    pivots={}
    for s in (-1,1):
        if a.eye:
            import optics
            centre=mm(32.02,-12.76,-.30) if s>0 else mm(-31.97,-12.52,.26)
            pivots[s]=optics.build(ocular,s,centre)
        else:mockeye(s,ocular)
    if a.eye:
        import optics_contact
        optics_contact.install(head,face,pivots)
        if (SRC/'optics_tear.py').exists() and a.tear:
            import optics_tear
            tissue=optics_tear.install(ocular,head,face,pivots)
            import lacrimal
            lacrimal.apply(pivots,tissue)
    if a.skin or a.height:
        import skin
        skin.topology(head,WORK/(a.height or a.skin),a.displacement)
    import dentition
    jaw=dentition.build(collection('04  |  Dentition'))
    if a.rig:
        if a.blink or not a.eye:raise ValueError('Rig uses the full optical model and neutral base.')
        import controls
        controls.make_keys(head,face)
    if hasattr(dentition,'line_lips'):
        lining=dentition.line_lips(jaw[0],jaw[1],head,face['feat'])
        if a.skin:dentition.finish_lips(head,face['feat'],lining)
    if a.groom:
        import groom
        followers=groom.build(collection('05  |  Strands'),head,a.groom,a.fibre)
    if a.helm:
        import helm
        shell=helm.build(collection('03  |  Corona'))
        if not a.clay and a.finish!='original':
            import patina
            patina.apply(shell,a.finish)
        if a.clay:
            porcelain=plain('Foundry  /  porcelain',(.211,.194,.174),.52,.31)
            for ob in shell.all_objects:
                if ob.type in ('MESH','CURVE','SURFACE') and ob.data.materials:
                    for j in range(len(ob.data.materials)):ob.data.materials[j]=porcelain
        if a.groom and hasattr(helm,'settle') and (not a.bind or not a.rig):
            print('FITTING',helm.settle(shell,followers))
    if a.rig:
        controls.setup(head,pivots,jaw,main,'rest' if a.bind else a.pose)
        if a.bind:
            if a.helm and a.groom:
                from poses import poses
                locks=[ob for ob in followers if ob.name.startswith('Nape.')]
                facial=[ob for ob in followers if ob not in locks]
                if locks:print('FITTING NAPE',helm.settle(shell,locks))
                from loads import brow_limits
                limits=brow_limits()
                def apply_study(k):
                    controls.set_pose('rest' if k in limits else k,extra=limits.get(k,{}))
                studies=list(poses)[1:]+list(limits)
                print('FITTING ALL',helm.settle(shell,facial,studies=studies,evaluate=apply_study))
            controls.set_pose(a.pose,extra={})
    if a.rig and a.groom and a.bind:
        import bend
        bend.comb(prune=True)
        controls.set_pose(a.pose,extra={})
    lamps(stages,a.light)
    shots=[item.split('/') if '/' in item else [None,item] for item in a.views]
    keys=list(dict.fromkeys(key for _,key in shots))
    cams={k:camera(k,cameras) for k in keys}
    import cinematography as film
    for k,cam in cams.items(): film.dress(cam,a.light,k)
    SCN.camera=cams[keys[0]]
    frame(keys[0],a.w)
    SCN.cycles.samples=a.samples
    SCN.render.use_persistent_data=True
    if a.save:
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/a.save),compress=True)
    if a.out:
        for pose,k in shots:
            if pose:
                if not a.rig:raise ValueError('Pose requires --rig')
                controls.set_pose(pose,extra={})
            part=(pose+'_') if pose else ''
            render(cams[k],k,a.w,ROOT/'review'/f'{a.out}_{part}{k}.png')
    return head
def args():
    p=argparse.ArgumentParser()
    p.add_argument('--views',nargs='+',default=['face'])
    p.add_argument('--w',type=int,default=850)
    p.add_argument('--samples',type=int,default=12)
    p.add_argument('--sub',type=int,default=1)
    p.add_argument('--out',default='')
    p.add_argument('--eye',action='store_true')
    p.add_argument('--light',default='soft')
    p.add_argument('--tear',action='store_true')
    p.add_argument('--skin',default='')
    p.add_argument('--height',default='')
    p.add_argument('--displacement',type=float,default=1.)
    p.add_argument('--groom',default='')
    p.add_argument('--fibre',type=float,default=1.)
    p.add_argument('--bump',type=float,default=.71)
    p.add_argument('--radius',type=float,default=1.46)
    p.add_argument('--sss',type=float,default=1.)
    p.add_argument('--exposure',type=float,default=1.)
    p.add_argument('--finish',choices=['screen','original','subtle','weathered'],default='screen')
    p.add_argument('--clay',action='store_true')
    p.add_argument('--helm',action='store_true')
    p.add_argument('--bind',action='store_true')
    p.add_argument('--rig',action='store_true')
    p.add_argument('--pose',default='rest')
    p.add_argument('--blink',type=float,default=0)
    p.add_argument('--save',default='')
    p.add_argument('--npz',default='face.npz')
    return p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
if __name__=='__main__':
    a=args()
    new()
    sculpt(a)
