"""Test lash shafts against the evaluated eyelid and eyeball.
Blender -b path.blend -P src/lashes_check.py -- rest still ...
"""
from pathlib import Path
import sys
import numpy as np
import bpy
from mathutils.bvhtree import BVHTree
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
import poses,controls
def array(lst,field,n=3,dtype=np.float32):
    x=np.empty((len(lst),n),dtype)
    lst.foreach_get(field,x.reshape(-1))
    return x
def world(o,x):
    M=np.array(o.matrix_world)
    return (x@M[:3,:3].T+M[:3,3])*1000
def oculars(graph):
    obstacles=[]
    for ob in bpy.data.objects:
        if ob.type!='MESH':continue
        if ob.get('optical_surface') or ob.name.startswith('Globe') or ob.name=='Ian   |   face':
            obj=ob.evaluated_get(graph)
            pp=world(obj,array(obj.data.vertices,'co'))
            tri=array(obj.data.loop_triangles,'vertices',3,np.int32)
            if ob.name.startswith('Ian'):
                # Clip by head-local coordinates. Transform afterwards for consistency.
                x,y,z=array(obj.data.vertices,'co').T*1.e3
                sel=(np.abs(z)<16)&(abs(x)<56)&(y<19)&(abs(x)>10)
                tri=tri[sel[tri[:,0]]]
                keep,tri=np.unique(tri,return_inverse=True)
                pp=pp[keep]
                tri=tri.reshape(-1,3)
            obstacles.append((ob.name,BVHTree.FromPolygons(pp.tolist(),tri.tolist(),all_triangles=True)))
    return obstacles
def sample(p,t):
    n,k,_=p.shape
    seg=np.clip(np.floor(t).astype(int),0,k-2)
    f=(t-seg)[None,:,None]
    a,b,c,d=(p[:,(seg+i).clip(0,k-1)] for i in (-1,0,1,2))
    return b+.5*f*((c-a)+f*(2*a-5*b+4*c-d+f*(3*(b-c)+d-a)))
def signed(bvh,point,limit=1.2):
    P=Vector(point)
    Q,N,_,r=bvh.find_nearest(P,limit)
    if Q is None:return limit
    return r if (P-Q).dot(N)>=0 else -r
def assess(graph,verbose=False):
    import collections
    coll=collections.defaultdict(dict)
    obs=oculars(graph)
    for ob in bpy.data.objects:
        if ob.type!='CURVES' or not ob.name.startswith('Lash.'):continue
        obj=ob.evaluated_get(graph)
        g=obj.data
        co=world(obj,array(g.attributes['position'].data,'vector')).reshape(len(g.curves),-1,3)
        s=np.linspace(0.,co.shape[1]-1,(co.shape[1]-1)*3+1)
        strands=sample(co,s)
        for name,bvh in obs:
            if name[-1:] in ('L','R') and name[-1:]!=ob.name[-1:]:continue
            head=name.startswith('Ian')
            d=np.array([[signed(bvh,x,2.8) for x in p] for p in strands])
            # Exclude the portion intentionally inserted into tissue.
            excursion=(d[:,s>=1.67] if head else d).min(axis=1)
            buried=np.flatnonzero(excursion<-.01)
            coll[ob.name][name]=buried.tolist()
            if verbose:
                print('%-16s %-16s  n=%3d  min=%+.3f tip=%+0.3f beyond=%2d'%(ob.name,name,len(co),excursion.min(),d[:,-1].min(),len(buried)))
                if len(buried): print('  id/xyz/min:',np.c_[buried,co[buried,0,:],excursion[buried]][:6].round(2))
    if not obs or not coll:raise RuntimeError('No geometry')
    return coll
def main(args):
    detailed='--details' in args
    names=[a for a in args if a not in ('--details','--strict')] or list(poses.poses)
    failures=[]
    for key in names:
        override={}
        if key.startswith('close'):
            val=float(key[5:])/100
            override={'Blink.R':val,'Blink.L':val}
        controls.set_pose('rest' if override else key,extra=override)
        out=assess(bpy.context.evaluated_depsgraph_get(),detailed)
        counts={n:{k:len(ids) for k,ids in o.items() if len(ids)} for n,o in out.items()}
        print(key,counts,flush=True)
        if any(counts.values()): failures.append(key)
    if failures and '--strict' in args:
        raise RuntimeError('Lash contacts in '+', '.join(failures))
if __name__=='__main__':
    main(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
