"""Measure the evaluated jaw/neck transition in collar space, including actual hook matrices.
This script only reads the supplied performance file. Distances in mm.
"""
import numpy as np, bpy, sys, json, argparse
from pathlib import Path
from mathutils.bvhtree import BVHTree
F=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(F/'src'),str(F.parent/'src')]
from surface_check import read,check_angles,overlaps
d=bpy.data;s=bpy.context.scene
def command():
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='neck')
    p.add_argument('--sub',type=int,default=0)
    p.add_argument('--frames',type=int,nargs='+',default=[1,103,211,290,365,414,520,658,688,714,725,767,839,1100,1231,1408])
    p.add_argument('--sleeves',action='store_true')
    p.add_argument('--joint',action='store_true')
    p.add_argument('--deep',action='store_true')
    p.add_argument('--base',action='store_true')
    return p.parse_args(sys.argv[sys.argv.index('--')+1:])
def local(obj,dress):
    m=np.array(dress.matrix_world.inverted()@obj.matrix_world,dtype=float)
    pos=read(obj.data.vertices,'co',n=3)
    return 1000.*(pos@m[:3,:3].T+m[:3,3])
def bvh(positions,indices):
    ids,relabel=np.unique(indices,return_inverse=True)
    faces=relabel.reshape(indices.shape)
    return BVHTree.FromPolygons(positions[ids].tolist(),faces.tolist())
def array(x):return np.round(np.asarray(x),3).tolist()
def test(a):
    actor=d.objects['Ian   |   face']
    torso=d.objects['Dress   /   Move']
    collar=d.objects['03  ·  Melton stand']
    if a.joint:
        import staging
        m=actor.modifiers['02   /   Base of neck']
        m.object=staging.collar_joint(actor,torso,d.objects['C1   /   Neck'])
        m.matrix_inverse=staging.Matrix.Identity(4)
    if a.sleeves:
        import staging
        mid=d.objects['C1   /   Neck']
        base=staging.collar_joint(actor,torso,mid)
        for k in ['01   /   Atlas blend','02   /   Base of neck']:
            actor.modifiers.remove(actor.modifiers[k])
            actor.vertex_groups.remove(actor.vertex_groups[k])
        top,bot=staging.sleeves(staging.base(actor))
        staging.hook(actor,mid,top,'01   /   Atlas blend')
        staging.hook(actor,base,bot,'02   /   Base of neck')
    for obj in s.objects:
        if obj.type in {'CURVE','CURVES','FONT'}:obj.hide_viewport=True
        if obj.name.startswith('Location   /'):obj.hide_viewport=True
    for mod in actor.modifiers:
        if mod.type=='SUBSURF':mod.levels=a.sub;mod.show_viewport=a.sub>0
        if mod.type=='DISPLACE':mod.show_viewport=a.sub>0
    results={}
    def pose(f):
        s.frame_set(f)
        dg=bpy.context.evaluated_depsgraph_get()
        head=actor.evaluated_get(dg)
        neck=collar.evaluated_get(dg)
        dress=torso.evaluated_get(dg)
        return head,neck,local(head,dress),local(neck,dress)
    head,neck,p0,c0=pose(1)
    faces=read(head.data.loops,'vertex_index',np.int32).reshape(-1,4)
    x,y,z=p0.T
    visible=(z<-89.)&(z>-187.)&(y>10.)&(y<176.)
    ff=faces[visible[faces].all(axis=1)]
    # Contact measurement stops at the inner light baffle, which deliberately
    # plugs the lower end hidden inside the chest.
    neck.data.calc_loop_triangles()
    cloth=read(neck.data.loop_triangles,'vertices',np.int32,n=3)
    cf=cloth[c0[cloth][:,:,2].mean(axis=1)>-165.]
    edges=ff[:,[0,1,2,3,0]]
    e=edges[:,:-1].ravel();g=edges[:,1:].ravel()
    def length(p):return np.linalg.norm(p[e]-p[g],axis=1)
    l0=length(p0)
    print('NECK',len(p0),len(ff),len(c0),len(cf),p0[:,2].min(),p0[:,2].max(),actor.parent,flush=True)
    if a.joint:
        print('M',actor.modifiers['02   /   Base of neck'].object.matrix_world)
        print('D*invT*H',torso.matrix_world@d.objects['C1   /   Neck'].matrix_world.inverted()@actor.matrix_world,flush=True)
    for f in a.frames:
        head,neck,p,c=pose(f)
        st=check_angles(p,ff)
        if a.deep:st.update(overlaps(p,ff))
        strain=length(p)/np.maximum(l0,1.e-7)
        strain[l0<.0001]=1.
        hidden=p0[:,2]<p0[:,2].min()+2.
        st['hem_max_mm']=round(float(np.max(np.linalg.norm(p[hidden]-p0[hidden],axis=1))),6)
        st['edge_ratio']=array(np.percentile(strain,[0,.01,1,50,99,99.99,100]))
        st['short']=array(p0[e[strain.argmin()]])
        st['long']=array(p0[e[strain.argmax()]])
        contact=bvh(p,ff).overlap(bvh(c,cf))
        st['contact_faces']=len(contact)
        if contact:
            contact_p=p[ff[np.array(contact)[:,0]]].mean(axis=1)
            st['box']=[array(contact_p.min(0)),array(contact_p.max(0))]
        if a.base and f==a.frames[0]:
            np.savez_compressed(F/'work'/'acting'/'anatomy.npz',vertices=p,base=1000.*read(actor.data.vertices,'co',n=3),faces=ff,stand=c,cloth=cf)
        results[f]=st
        print(f,st['fold'],st.get('pairs','--'),st['edge_ratio'],st['contact_faces'],st['hem_max_mm'],flush=True)
    (F/'work'/'acting'/(a.name+'.json')).write_text(json.dumps(results,indent=1),'utf8')
if __name__=='__main__':test(command())
