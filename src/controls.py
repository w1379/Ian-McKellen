"""Pose library and inspector controls using Blender-native RNA drivers.
All values are local and survive re-opening with Python auto execution off.
"""
from pathlib import Path
import bpy
import numpy as np
from poses import channels, poses, GROUPS, names, bindings
from studio import WORK,SCALE,object_,collection
MASTER='00   /   Portrait'
WEIGHTS='Internal   /   weights'
def control(name,col):
    obj=object_(name,None,col)
    obj.empty_display_size=.0007
    obj.empty_display_type='PLAIN_AXES'
    obj.lock_location=(True,)*3
    obj.lock_rotation=(True,)*3
    obj.lock_scale=(True,)*3
    return obj
def property_(ob,k,value,mn,mx,hint):
    ob[k]=value
    ui=ob.id_properties_ui(k)
    ui.update(default=value,min=mn,max=mx,soft_min=mn,soft_max=mx,description=hint)
def drive(ob,prop,expr,variables,ix=None):
    curve=ob.driver_add(prop) if ix is None else ob.driver_add(prop,ix)
    drv=curve.driver
    drv.type='SCRIPTED'
    for token,(target,key) in variables.items():
        var=drv.variables.new()
        var.name=token
        var.type='SINGLE_PROP'
        var.targets[0].id_type='OBJECT'
        var.targets[0].id=target
        var.targets[0].data_path=f'["{key}"]'
    drv.expression=expr
    if drv.expression!=expr:raise ValueError(expr)
    return curve
def make_keys(head,m):
    with np.load(WORK/'forms.npz') as pack:
        basis=np.ascontiguousarray(m['verts']*SCALE,np.float32)
        head.shape_key_add(name='Basis',from_mix=False)
        for name,expr,src in bindings():
            arr=basis.copy()
            arr[pack[name+'/i']]+=pack[name+'/v']*SCALE
            k=head.shape_key_add(name=name,from_mix=False)
            k.data.foreach_set('co',arr.ravel())
            k.slider_min=channels.get(name,(0.,1.))[0]
            k.value=0.
    head.data.shape_keys.name='Portrait   /   Facial forms'
    head.active_shape_key_index=0
def setup(head,pivots,jaw,primary,pose):
    controls=collection('00  |  Portrait controls')
    master=control(MASTER,controls)
    entries=list(poses)
    property_(master,'Pose',0,0,len(entries)-1,
        '  /  '.join(f'{i} {k}' for i,k in enumerate(entries)))
    property_(master,'Pose B',0,0,len(entries)-1,
        '  /  '.join(f'{i} {k}' for i,k in enumerate(entries)))
    property_(master,'Mix',0.,0.,1.,'0 selects Pose. 1 selects Pose B. Interpolates muscle channels before constraints.')
    property_(master,'Amount',1.,0.,1.,'Weight of the combined expression. Independent sliders are additive.')
    banks=[control('Internal   /   '+suffix,primary) for suffix in ('A','B')]
    for ob in banks:ob.hide_select=True
    output=control(WEIGHTS,primary)
    output.hide_select=True
    tips={'LookX':'Gaze horizontally in head coordinates. Positive towards sitter left, in degrees.',
          'LookZ':'Elevation in degrees. Upper eyelid follows the gaze.',
          'Converge':'Toe-in per eye in degrees relative to the resting focus of 1.50 m.',
          'JawOpen':'Mandibular hinge rotation and translation, with lip and tongue support.',
          'JawSlide':'Lateral displacement in head coordinates.',
          'Pupil':'Iris dilation. 0 gives a pupil diameter of about 2.9 mm.',
          'Nostril':'Raise and flare the nasal ala.',
          'Funnel':'Evert lips and draw the corners in.',
          'Purse':'Press lips forward.'}
    for i,(group,fields) in enumerate(GROUPS.items(),1):
        sub=control(f'{i:02}   /   '+group,controls)
        sub.location.z=.0009*i
        for key in fields:
            for n in names(key):
                lo,hi=channels[n]
                desc=tips.get(key,key+'    /    Offset from selected pose')
                if n.endswith('.R'):desc+='    /    sitter right'
                if n.endswith('.L'):desc+='    /    sitter left'
                property_(sub,n,0.,-hi,hi,desc)
                property_(output,n,0.,lo,hi,'Evaluated '+n)
                terms=[f'{v[n]:g}*(p=={j})' for j,v in enumerate(poses.values()) if n in v]
                vars={'u':(sub,n)}
                expr='u'
                if terms:
                    for obj,preset in zip(banks,('Pose','Pose B')):
                        property_(obj,n,0.,lo,hi,'Pose component '+n)
                        select='+'.join(terms).replace('+-','-')
                        if len(select)>249:raise ValueError('Preset table too long for '+n)
                        drive(obj,f'["{n}"]',select,{'p':(master,preset)})
                    vars.update({'a':(master,'Amount'),'t':(master,'Mix'),'l':(banks[0],n),'r':(banks[1],n)})
                    expr+='+a*(l+(r-l)*t)'
                drive(output,f'["{n}"]',f'min({hi:g},max({lo:g},{expr}))',vars)
    def values(**kw):return {a:(output,k) for a,k in kw.items()}
    for name,expr,inputs in bindings():
        block=head.data.shape_keys.key_blocks[name]
        drive(block,'value',expr,values(**inputs))
    for side,pivot in pivots.items():
        pivot.rotation_mode='XYZ'
        drive(pivot,'rotation_euler','-0.01745329252*v',values(v='LookZ'),0)
        drive(pivot,'rotation_euler',f'0.01745329252*(h-({side})*(1.22+c))',values(h='LookX',c='Converge'),2)
        for ob in pivot.children:
            if ob.type=='MESH' and ob.data.shape_keys:
                pupil=ob.data.shape_keys.key_blocks.get('Pupil')
                if pupil:drive(pupil,'value','p',values(p='Pupil'))
    lower=jaw[1]
    lower.rotation_mode='XYZ'
    drive(lower,'rotation_euler','0.21*q',values(q='JawOpen'),0)
    drive(lower,'location','0.0034*l',values(l='JawSlide'),0)
    drive(lower,'location','0.079-0.0048*q-0.0028*f',values(q='JawOpen',f='JawForward'),1)
    drive(lower,'location','-0.018-0.00235*q',values(q='JawOpen'),2)
    for ob in lower.children:
        if ob.get('oral_part')=='tongue':
            for n in GROUPS['Tongue']:
                drive(ob.data.shape_keys.key_blocks[n],'value','x',values(x=n))
    bpy.context.view_layer.update()
    set_pose(pose)
    master.select_set(True)
    bpy.context.view_layer.objects.active=master
    return master
def set_pose(key,amount=1.,extra=None,refresh=True,alternate=None,ratio=0.):
    master=bpy.data.objects[MASTER]
    master['Pose']=list(poses).index(key)
    master['Amount']=float(amount)
    if 'Pose B' in master:
        master['Pose B']=list(poses).index(alternate or 'rest')
        master['Mix']=float(ratio)
    master.update_tag()
    if extra is not None:
        for i,(group,fields) in enumerate(GROUPS.items(),1):
            sub=bpy.data.objects[f'{i:02}   /   '+group]
            for name in fields:
                for item in names(name):
                    sub[item]=float(extra.get(item,0.))
            sub.update_tag()
    if refresh:bpy.context.view_layer.update()
    return master
