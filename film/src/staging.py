"""Editable on reopening, without a frame-change handler or scripted drivers."""
from pathlib import Path
import json,sys,time,os,math
import numpy as np
import bpy
from mathutils import Matrix
F=Path(__file__).resolve().parents[1]
ROOT=F.parent
sys.path[:0]=[str(F/'src'),str(ROOT/'src')]
import studio,controls,poses,vermilion,wardrobe,glance
d=bpy.data
S=bpy.context.scene
lens_groups = {}
def smooth(a,b,x):
    u=np.clip((x-a)/(b-a),0.,1.)
    return u*u*(3.-2.*u)
def channels():
    with np.load(F/'work'/'acting'/'score.npz') as f:
        return dict(f)
def reduce(y,tolerance):
    """Maximum vertical error on every sampled value. Uses uniform time steps."""
    n=len(y)
    if not tolerance or n<3:return np.arange(n)
    pick=[0,n-1]; left=[0];right=[n-1]
    step=np.arange(n,dtype=float)
    while left:
        i=left.pop();j=right.pop()
        if j-i<=1:continue
        delta=abs(y[i+1:j]-y[i]-(step[i+1:j]-i)*((y[j]-y[i])/(j-i)))
        k=int(np.argmax(delta))
        if delta[k]>tolerance:
            k+=i+1
            pick.append(k)
            left.extend([i,k]);right.extend([k,j])
    return np.sort(pick)
def action(ob,path,index,frames,values,label=None,tolerance=0.):
    if ob.animation_data is None or ob.animation_data.action is None:
        ob.keyframe_insert(data_path=path,index=index if index is not None else -1,frame=frames[0])
    a=ob.animation_data.action
    f=a.fcurve_ensure_for_datablock(ob,path,index=index if index is not None else 0)
    if label:a.name=label
    k=f.keyframe_points
    k.clear()
    ix=reduce(values,tolerance)
    data=np.column_stack([frames[ix],values[ix]]).astype(np.float32)
    k.add(len(ix))
    k.foreach_set('co',data.ravel())
    # Linear half-frame samples. No overshoot at contact and no handle ringing on a cut.
    lin=bpy.types.Keyframe.bl_rna.properties['interpolation'].enum_items['LINEAR'].value
    k.foreach_set('interpolation',np.full(len(ix),lin,dtype=np.int32))
    f.update()
    return f
def pose(ob,frames,loc,rot=None,label=None):
    ob.rotation_mode='XYZ'
    for i in range(3):
        action(ob,'location',i,frames,loc[:,i],label,.0000095)
        if rot is not None:action(ob,'rotation_euler',i,frames,rot[:,i],label,.000022)
def controller(name,col,size=.009):
    obj=studio.object_(name,None,col)
    obj.empty_display_type='PLAIN_AXES';obj.empty_display_size=size
    return obj
def prop(ob,key,signal,frames,label=None,tol=.00059):
    return action(ob,'["'+key+'"]',None,frames,signal,label,tol)
def face(score):
    fields=list(poses.GROUPS.items())
    for j,(bank,keys) in enumerate(fields,1):
        ob=d.objects[f'{j:02}   /   '+bank]
        ns=[n for k in keys for n in poses.names(k)]
        if bank=='Midface':ns+=['Glide.R','Glide.L']
        if bank=='Mouth':ns+=['Labiodental','Seal','Drape','Continuity','Aperture']
        for n in ns:
            val=score['face/'+n]
            assert n in ob
            prop(ob,n,val,score['frames'],'Erik    /    '+bank,.0032 if n in ['LookX','LookZ']else .0008)
def base(ob):
    coords=np.empty((len(ob.data.vertices),3),np.float32)
    ob.data.vertices.foreach_get('co',coords.ravel())
    return coords
def shape(ob,name,points,mn=0.,mx=1.):
    if ob.data.shape_keys is None:ob.shape_key_add(name='Basis',from_mix=False)
    k=ob.shape_key_add(name=name,from_mix=False)
    k.slider_min=mn;k.slider_max=mx
    k.data.foreach_set('co',np.ascontiguousarray(points,np.float32).ravel())
    return k
def hook(ob,target,w,lab):
    group=ob.vertex_groups.new(name=lab)
    counts=np.round(np.clip(w,0.,1.)*8192).astype('int32')
    order=np.argsort(counts)
    levels,start,nums=np.unique(counts[order],return_index=True,return_counts=True)
    for a,b,c in zip(levels,start,nums):
        if a:
            group.add(order[b:b+c].tolist(),float(a)/8192.,'REPLACE')
    mod=ob.modifiers.new(lab,'HOOK')
    mod.object=target;mod.vertex_group=group.name
    mod.matrix_inverse=Matrix.Identity(4);mod.strength=1.;mod.falloff_type='NONE'
    at=next(i for i,m in enumerate(ob.modifiers)if m.type=='SUBSURF')
    ob.modifiers.move(len(ob.modifiers)-1,at)
def collar_joint(ob,dress,throat):
    # Hooks compose by multiplication. The second sees a point already moved
    # by H^-1 T in skull space. Its target must therefore be D T^-1 H.
    pivot=controller('C7   /   Cervical root',throat.users_collection[0])
    pivot.parent=dress
    c=pivot.constraints.new('COPY_TRANSFORMS')
    c.name='C1 relative to the sternum'
    c.target=ob.parent
    c.target_space='CUSTOM'
    c.space_object=throat
    c.owner_space='LOCAL'
    c.mix_mode='REPLACE'
    return pivot

def sleeves(points):
    # The first 92 uncut quad loops are q03's continuous throat, under the
    # mandible and around to the occiput. Compute material distance along the
    # generators of that surface instead of interpolating in a vertical box.
    # This matters where a ray in z meets the chin three times.
    count,width=92,474
    slab=points[:count*width].reshape(count,width,3)*1000.
    dist=np.r_[np.zeros((1,width)),np.cumsum(np.linalg.norm(np.diff(slab,axis=0),axis=2),axis=0)]
    assert np.max(np.diff(dist,axis=0))<6.,'q03 throat topology required'
    rear=smooth(46.,128.,slab[32,:,1])
    # Base and upper joint divide the available length. Keep the surface
    # attached where the jaw slides underneath the whiskers.
    lower=1.-smooth(7.+4.*rear,55.+8.*rear,dist)
    upper=1.-smooth(29.+8.*rear,84.+29.*rear,dist)
    upper*=1.-smooth(69.,89.,np.arange(count)[:,None])
    res=[]
    for arr in (upper,lower):
        mask=np.zeros(len(points))
        mask[:dist.size]=arr.ravel()
        mask[points[:,2]<-.16799]=1.
        res.append(mask)
    return res

def neck(ob,dress,throat,drive):
    points=base(ob);x,y,z=points.T*1000.
    # The beard, the moving mandible and the corner of the masseter follow the atlas.
    # Skin at the lower cervical root transfers all motion to the upper torso.
    mask,cuff=sleeves(points)
    import cervical
    cervical.install(ob,points,shape,drive,controls)
    # The interior cap is out of sight, tension lessens towards the point of insertion.
    hem=smooth(-141.,-170.,z)
    collar=points+np.stack([x*.028*hem,-3.8*hem*smooth(95.,42.,y),-19.37*hem],axis=1)*.001
    k=shape(ob,'High collar   |   lower insertion',collar)
    k.value=1.
    front=np.exp(-((y-39.)/16.)**2-(x/18.)**2-((z+143.)/17.)**2)*smooth(24.,34.,y)
    hyoid=np.exp(-((z+146.)/6.)**2-.5*(x/9.)**2)
    swallow=points+(.001*front)[:,None]*np.stack((-.031*x,-(1.36+1.57*hyoid),4.21+.44*hyoid),axis=1)
    k=shape(ob,'Hyoid   |   One swallow',swallow)
    controls.drive(k,'value','w',{'w':(drive,'Swallow')})
    # Broadening sternomastoid at extension, each head of the muscle emerges at the jaw.
    tendon=np.exp(-((abs(x)-28.-.47*(z+128.))/7.35)**2-((z+133.)/24.)**2)
    tendon*=smooth(16.,41.,y)*smooth(98.,52.,y)*smooth(-93.,-119.,z)
    tension=points+(.001*tendon)[:,None]*np.stack((.48*np.sign(x),-1.18+0*x,1.18+0*x),axis=1)
    k=shape(ob,'SCM   |   Extension',tension)
    controls.drive(k,'value','w',{'w':(drive,'Extension')})
    hook(ob,throat,mask,'01   /   Atlas blend')
    hook(ob,collar_joint(ob,dress,throat),cuff,'02   /   Base of neck')
    ob.active_shape_key_index=0
def fabric(obj,root):
    # An Eulerian garment field evaluated at every rest vertex keeps embroidery,
    # facing, clasp, hairs and fused cloth together without a baked cloth cache.
    origin=base(obj)
    x,y,z=origin.T
    u=np.abs(x)
    # Below the collar the fabric stops being part of the stand. Tailor to it first.
    cloth=np.maximum(smooth(.067,.115,u),smooth(-.179,-.249,z))
    chest=smooth(.075,-.051,y)*smooth(.261,.094,u)*smooth(-.135,-.286,z)*smooth(-.741,-.474,z)
    shoulder=smooth(.101,.229,u)*smooth(-.671,-.25,z)
    sleeve=smooth(.129,.258,u)*smooth(-.192,-.532,z)
    front=smooth(.083,-.059,y);back=smooth(.117,.209,y)
    fore=smooth(-.198,-.535,z)
    free=(.98*back+.463*front+.348)*(.23*shoulder+.77*fore+.26*sleeve)
    luff=np.sin(57*x+21*y+17*z+.532)
    a=np.tanh(x*27.)
    zero=x*0
    data={
        'Respiration':(.0067*x*chest,-.0063*chest+.0032*back*fore,.0043*chest+.00167*shoulder),
        'Arm swing':(-.001*sleeve,-a*(.021*sleeve+.0033*shoulder),.001*sleeve),
        'Weight':(.0011*shoulder,.0022*a*shoulder,.0033*a*shoulder),
        'Gust':(-.0169*free*(.5+back),free*(.019*back-.013*front+.005*luff),.0051*free),
        'Undertow':(.0083*free*luff,.0117*free*np.sin(29*x+16*y+.92),-.0033*free*luff),
        'Ripple':(.0032*free*np.cos(33*x-59*y+25*z),.0038*free*np.cos(82*x-47*z+.4),.0023*free*luff)
    }
    for name,form in data.items():
        delta=cloth[:,None]*np.stack(form,axis=-1)
        if abs(delta).max()<.0000003:continue
        k=shape(obj,name,origin+delta,-1.55,1.55)
        controls.drive(k,'value','v',{'v':(root,name)})
    obj.active_shape_key_index=0
def create_camera(score,unit,s=S):
    import location
    cs=studio.collection('08   /   Camera department')
    for tag in list(s.timeline_markers):s.timeline_markers.remove(tag)
    for shot in json.loads(str(score['shots'])):
        code,name,a=shot['code'],shot['name'],shot['a']
        lab=code+'    /    '+name
        cam=location.camera(s,lab)
        s.collection.objects.unlink(cam)
        cs.objects.link(cam)
        cam.parent=unit
        key='camera/'+code+'/'
        frames=score[key+'frames']
        pose(cam,frames,score[key+'position'],score[key+'rot'],'Operator    /    '+lab)
        r=cam.data
        r.lens=shot['lens']
        r.dof.use_dof=True
        r.dof.aperture_fstop=shot['fstop']
        r.dof.aperture_blades=9;r.dof.aperture_rotation=.14;r.dof.aperture_ratio=1.125
        r.passepartout_alpha=1.;r.display_size=.172
        action(r,'dof.focus_distance',None,frames,score[key+'focus'],'Focus    /    '+lab,.000012)
        m=s.timeline_markers.new(lab,frame=a)
        m.camera=cam
        lens_groups[code]=cam
    s.camera=lens_groups['A']
    for stamp,name in [(841,'E    /    Second unit'),(1432,'Out    /    Resonance')]:
        s.timeline_markers.new(name,frame=stamp)
    return cs
def init(score=None,fuzz=True,damp=True,polish=True):
    if score is None:score=channels()
    s=S
    s.name='01     /     Waverley   ·   Performance'
    for c in list(s.collection.children):
        if c.name.startswith(('90','91')):
            c.hide_render=c.hide_viewport=True
    s.compositing_node_group=None
    s.frame_start=1;s.frame_end=1431
    s.frame_set(1);s.frame_step=1
    s.render.fps=30;s.render.fps_base=1
    head=d.objects['Head   /   Move']
    head.location=(0.,0.,0.);head.rotation_euler=(0.,0.,0.)
    controls.set_pose('rest',extra={})
    mouth=vermilion.install()
    if polish:
        vermilion.scatter(mouth)
        glance.install()
        import lacquer
        shell=lacquer.install()
        if damp:lacquer.drizzle(shell)
    print('Eyes and articulators',flush=True)
    dress=wardrobe.install(fuzz=fuzz,damp=damp)
    dress['Note']='Follow the upper thorax. Six continuous deformations from the stand out to the edge of the cloak.'
    print('Costume',len(dress.children),flush=True)
    journey=studio.collection('07   /   The crossing')
    unit=controller('00   /   Waverley Bridge',journey,.092)
    drive=controller('07   /   Physical performance',d.collections['00  |  Portrait controls'])
    throat=controller('C1   /   Neck',journey)
    for k,val,lo,hi,help_ in [('Swallow',0.,0.,1.,'Rise and release of larynx'),
            ('Extension',0.,0.,1.,'Sternocleidomastoid tension')]:
        controls.property_(drive,k,val,lo,hi,help_)
    for name in score:
        if name.startswith('coat/'):
            controls.property_(dress,name[5:],0.,-1.55,1.55,'Garment response')
    neck(d.objects['Ian   |   face'],dress,throat,drive)
    for obj in list(dress.children):
        if obj.type=='MESH':fabric(obj,dress)
    print('Fitted',flush=True)
    frames=score['frames']
    pose(unit,frames,score['travel'],label='Walk    /    Waverley Bridge')
    for o,k in [(head,'head'),(throat,'throat'),(dress,'dress')]:
        o.parent=unit
        pose(o,frames,score[k],score[k+'_rot'],'Movement    /    '+k.capitalize())
    prop(drive,'Swallow',score['swallow'],frames)
    prop(drive,'Extension',smooth(-.049,-.368,score['head_rot'][:,0]),frames)
    for k,y in score.items():
        if k.startswith('coat/'):prop(dress,k[5:],y,frames)
    face(score)
    create_camera(score,unit)
    import silver
    silver.install(score)
    s.frame_set(3);s.frame_set(1)
    bpy.context.view_layer.update()
    print('Performance',len(d.actions),'actions',flush=True)
    return unit
if __name__=='__main__':
    t=time.time()
    init(fuzz=False)
    for i in [1,105,247,501,669,695,723,1121,1400]:
        S.frame_set(i)
        print('STAGE',i,S.camera.name,d.objects['Head   /   Move'].matrix_world.translation,d.objects['Internal   /   weights']['JawOpen'])
    print('Staged',round(time.time()-t,2),flush=True)
