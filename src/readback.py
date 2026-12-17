"""Read back a saved model, with Python autorun disabled. No saved edits."""
from pathlib import Path
import bpy,sys,itertools,collections,math,json,os,time
import numpy as np
from mathutils import Vector
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
import studio as st
import controls as ctl
import poses as ps
D=bpy.data
report={}
head=D.objects['Ian   |   face']
master=D.objects[ctl.MASTER]
out=D.objects[ctl.WEIGHTS]
def check_drivers():
    errors=[]
    curves=collections.Counter()
    ids=list(D.objects)+list(D.shape_keys)+list(D.node_groups)
    ids+=[m.node_tree for m in D.materials if m.node_tree]+list(D.materials)
    for ob in ids:
        if not ob.animation_data:continue
        for c in ob.animation_data.drivers:
            d=c.driver
            curves[d.type]+=1
            if not d.is_valid or d.type=='SCRIPTED' and not d.is_simple_expression:
                errors.append((ob.name,c.data_path,d.expression))
    print('DRIVER',dict(curves),errors[:4],flush=True)
    report['drivers']={'types':dict(curves),'errors':errors}
    assert not errors
    assert not list(D.actions)
def verify_weights(cases):
    high=collections.defaultdict(float)
    snap=[]
    size={}
    def err(tag,actual,expected,extra=''):
        d=abs(actual-expected)
        # Blender snaps sub-1e-4 KeyBlock values to zero. Keep the raw
        # error in the report and bound its physical effect separately.
        high[tag]=max(high[tag],d)
        if tag=='head' and actual==0. and 0.<abs(expected)<1.e-4:
            if extra not in size:
                u=np.empty(len(head.data.vertices)*3,np.float32)
                v=np.empty_like(u)
                blocks[extra].data.foreach_get('co',u)
                blocks[0].data.foreach_get('co',v)
                size[extra]=float(np.linalg.norm((u-v).reshape(-1,3),axis=1).max())*1.e6
            snap.append([i,extra,expected,d*size[extra]])
            return
        if d>4e-6:raise ValueError((tag,d,actual,expected,extra,c))
    eyes=[D.objects['Gaze · '+s] for s in ('R','L')]
    pupils=[next(o.data.shape_keys.key_blocks['Pupil'] for o in root.children if o.data.shape_keys)
        for root in eyes]
    jaw=D.objects['Mandible  |  hinge']
    tongue=D.objects['Tongue  |  articulation'].data.shape_keys.key_blocks
    blocks=head.data.shape_keys.key_blocks
    previous={}
    for i,c in enumerate(cases):
        a,b,t,m,values=c
        ctl.set_pose(a,amount=m,extra=values if values or previous or i==0 else None,alternate=b,ratio=t)
        previous=values
        mix={}
        for name,(x,y) in ps.channels.items():
            w=ps.poses[a].get(name,0.)*(1.-t)+ps.poses[b].get(name,0.)*t
            w=min(y,max(x,m*w+values.get(name,0.)))
            err('input',out[name],w,name)
            mix[name]=w
        for name,w in ps.resolve(mix).items():err('head',blocks[name].value,w,name)
        for j,(pivot,pupil) in enumerate(zip(eyes,pupils)):
            err('look-up',pivot.rotation_euler.x,math.radians(-mix['LookZ']))
            err('look-side',pivot.rotation_euler.z,math.radians(mix['LookX']-(2*j-1)*(1.22+mix['Converge'])))
            err('iris',pupil.value,mix['Pupil'])
        err('jaw',jaw.rotation_euler.x,.21*mix['JawOpen'])
        err('jaw',jaw.location.y,.079-.0048*mix['JawOpen']-.0028*mix['JawForward'])
        err('jaw',jaw.location.x,.0034*mix['JawSlide'])
        for name in ps.GROUPS['Tongue']:err('tongue',tongue[name].value,mix[name])
        if i%20==0: print('CASE',i,c,flush=True)
    report['near_zero']=snap
    cap=collections.defaultdict(float)
    for i,name,amt,err in snap:cap[i]+=err
    report['near_zero_max_um']=max(cap.values(),default=0.)
    print('NEAR ZERO',len(snap),'upper bound um',report['near_zero_max_um'],flush=True)
    report['pose_count']=len(ps.poses)
    report['input_count']=len(ps.channels)
    report['cases']=len(cases)
    report['absolute_error']=dict(high)
    print('WEIGHTS',len(cases),dict(high),flush=True)
def integrity():
    files=[]
    for img in D.images:
        if img.source=='FILE':
            assert img.packed_file and img.packed_file.size>0,img.name
            files.append([img.name,img.packed_file.size])
    report['packed']=files
    assert not list(D.libraries)
    assert not any(t.use_module for t in D.texts)
    report['vertices']=len(head.data.vertices)
    report['face_shapes']=len(head.data.shape_keys.key_blocks)-1
    report['polygons']=len(head.data.polygons)
    report['strands']=sum(len(o.data.curves) for o in D.objects if o.type=='CURVES')
    report['strand_points']=sum(len(o.data.points) for o in D.objects if o.type=='CURVES')
    report['objects']=dict(collections.Counter(o.type for o in D.objects))
    report['camera']=bpy.context.scene.camera.name
    report['default']=[int(master['Pose']),int(master['Pose B']),master['Mix'],master['Amount']]
    print('ASSET',report,flush=True)
def roots():
    root=D.objects.get('Head   /   Move')
    if not root:
        if '--released' in sys.argv:raise RuntimeError('Missing transform')
        return
    geom={o.name:o for c in st.SCN.collection.children if c.name.startswith(('01','02','03','04','05')) for o in c.all_objects if o.type in {'MESH','CURVES'}}
    family=set(root.children_recursive)
    for o in geom.values():
        assert o in family,o.name
    def memory():
        graph=bpy.context.evaluated_depsgraph_get()
        d={}
        for k,o in geom.items():
            e=o.evaluated_get(graph)
            v=e.data.vertices if o.type=='MESH' else e.data.attributes['position'].data
            values=np.empty(3*len(v),np.float32)
            v.foreach_get('co' if o.type=='MESH' else 'vector',values)
            q=values.reshape(-1,3).astype('float64')
            assert np.all(np.isfinite(q)),k
            # Captures both a dependency-graph deformation and the world matrix.
            d[k]=(np.array(e.matrix_world),q)
        return d
    ctl.set_pose('defiance',alternate='regard',ratio=.46)
    a=memory()
    root.location=(.18,-.34,.019)
    root.rotation_euler=(.34,.22,-.13)
    root.update_tag()
    bpy.context.view_layer.update()
    b=memory()
    T=np.array(root.matrix_world)
    errs={}
    for k,(M,x) in a.items():
        S,y=b[k]
        assert len(x)==len(y),(k,len(x),len(y))
        G=T@M
        dif=x@G[:3,:3].T+G[:3,3]-y@S[:3,:3].T-S[:3,3]
        errs[k]=float(np.max(np.linalg.norm(dif,axis=1))*1000) if len(x) else 0.
    report['transform_max_mm']=max(errs.values())
    report['transform_count']=len(errs)
    print('TRANSFORM',len(errs),sorted(errs.items(),key=lambda x:-x[1])[:6],flush=True)
    assert max(errs.values())<.02
    root.location=(0.,0.,0.)
    root.rotation_euler=(0.,0.,0.)
    root.update_tag()
    bpy.context.view_layer.update()
def trials():
    keys=list(ps.poses)
    jobs=[(a,'rest',0.,1.,{}) for a in keys]
    jobs+=[('rest',a,1.,1.,{}) for a in keys]
    combos=list(itertools.combinations(keys,2))
    if '--short' in sys.argv:combos=combos[4::11]
    for j,(a,b) in enumerate(combos):
        jobs.append((a,b,(.347,.5,.772)[j%3],(.71,1.,1.,.92)[j%4],{}))
    jobs.extend([('rest','sun',.28,.55,{'LookZ':16.8,'LookX':-21.,'Blink.L':.88,'Converge':1.54,'Pupil':-.68}),
        ('vowelO','vowelL',.44,.7,{'Purse':-.11,'JawOpen':-.21,'Tip lateral':-.32,'LookZ':-19.}),
        ('joy','wrath',.63,.94,{'Smile.L':-.13,'BrowInnerUp.L':.46,'JawSlide':.35,'LipPress':.08}),
        ('still','grief',.42,1.,{'LookZ':-4.3,'Blink.R':.5,'Nostril.L':-.53,'Groove':.31})])
    return jobs
if __name__=='__main__':
    now=time.perf_counter()
    integrity()
    check_drivers()
    roots()
    if '--weights-only' in sys.argv:
        # Geometry was evaluated with all modifiers active above. Reading
        # scalar drivers alone requires no evaluation of the subdivision.
        for o in D.objects:
            if o.type=='CURVES':o.hide_viewport=True
            if o.type=='MESH':
                for m in o.modifiers:m.show_viewport=False
    if '--root' not in sys.argv:verify_weights(trials())
    path=st.WORK/('checks_'+Path(D.filepath).stem+'.json')
    path.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('VERIFIED',round(time.perf_counter()-now,1),flush=True)
