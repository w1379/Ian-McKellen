"""Audit final modifier-stack geometry on neutral and posed portrait studies.
Run on a saved .blend with automatic execution disabled. Does not save it.
"""
import bpy,sys,numpy as np,json,argparse,time,gc
from mathutils.bvhtree import BVHTree
from pathlib import Path
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
import poses,controls
out=src.parent/'work'

def read(seq,key,dtype=np.float32,n=1):
    x=np.empty(len(seq)*n,dtype)
    seq.foreach_get(key,x)
    return x.reshape(len(seq),n) if n>1 else x

def positions(mesh):
    v=read(mesh.vertices,'co',n=3)
    v*=np.array([1000.,-1000.,1000.],np.float32)
    return v

def check_angles(P,F):
    low=1.
    bad=[];adj=0
    lens=[]
    for j in range(0,len(F),110000):
        q=F[j:j+110000]
        a,b,c,d=P[q].transpose(1,0,2)
        def corner(u,v):
            n=np.cross(u,v)
            return n/np.maximum(1.e-18,np.linalg.norm(n,axis=1,keepdims=True))
        n0=corner(a-d,b-a);n1=corner(b-a,c-b);n2=corner(c-b,d-c);n3=corner(d-c,a-d)
        score=np.minimum(np.einsum('ij,ij->i',n0,n2),np.einsum('ij,ij->i',n1,n3))
        low=min(low,float(score.min()))
        bad.extend((np.flatnonzero(score<=0)+j).tolist())
        adj+=int((score<.35).sum())
        lens.append(np.linalg.norm((a-c)[::11],axis=1))
    lens=np.concatenate(lens)
    stats=dict(min=round(low,6),fold=len(bad),extreme=adj,
               diagonal_mm=np.percentile(lens,[1,25,50,75,99]).round(4).tolist())
    if bad:stats['issues']=P[F[bad[:23],0]].round(3).tolist()
    return stats

def overlaps(P,F):
    # Overlapping slabs. If two quads meet their x intervals have a
    # nonempty intersection and they are tested together in at least one.
    lo=np.full(len(F),1000.,np.float32)
    hi=-lo.copy()
    for c in range(4):
        x=P[F[:,c],0]
        np.minimum(lo,x,out=lo);np.maximum(hi,x,out=hi)
    limits=np.linspace(float(lo.min())-.3,float(hi.max())+.3,max(5,len(F)//216000+1))
    bad=set()
    for start,end in zip(limits,limits[1:]):
        ids=np.flatnonzero((lo<=end+.0002)&(hi>=start-.0002))
        q=F[ids]
        if not len(q):continue
        idx,k=np.unique(q,return_inverse=True)
        tri=k.reshape(q.shape)
        tree=BVHTree.FromPolygons(P[idx].tolist(),tri.tolist(),all_triangles=False)
        pairs=np.asarray(tree.overlap(tree),np.int32).reshape(-1,2)
        del tree
        pairs=pairs[pairs[:,0]<pairs[:,1]]
        for j in range(0,len(pairs),100000):
            a,b=pairs[j:j+100000].T
            share=(q[a][:,:,None]==q[b][:,None,:]).any(axis=(1,2))
            bad.update(zip(ids[a[~share]].tolist(),ids[b[~share]].tolist()))
    samples=[P[F[i,0]].round(3).tolist() for i,j in sorted(bad)[:16]]
    return dict(pairs=len(bad),crossings=samples)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--level',type=int,default=1)
    p.add_argument('--poses',nargs='+',default=['rest'])
    p.add_argument('--deep',action='store_true')
    p.add_argument('--strict',action='store_true')
    p.add_argument('--out',default='')
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    head=next(o for o in bpy.data.objects if o.type=='MESH' and o.data.shape_keys and len(o.data.shape_keys.key_blocks)>45)
    sub=next(m for m in head.modifiers if m.type=='SUBSURF')
    dis=next((m for m in head.modifiers if m.type=='DISPLACE'),None)
    for o in bpy.data.objects:
        if o.type in {'CURVE','CURVES','FONT'}:o.hide_viewport=True
    sub.levels=args.level
    sub.show_viewport=True
    bake=len(head.data.vertices)
    def evaluated():
        bpy.context.view_layer.update()
        return head.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    results={}
    from loads import exercises,hard_loads
    tests=exercises()
    tests.update({'strain_'+str(i):a for i,a in enumerate(hard_loads())})
    for key in args.poses:
        tic=time.time()
        if key in poses.poses:controls.set_pose(key,extra={})
        else:controls.set_pose('rest',extra=tests[key])
        stats={}
        if dis and key=='rest':
            dis.show_viewport=False
            p0=positions(evaluated())
            dis.show_viewport=True
        mesh=evaluated()
        pos=positions(mesh)
        assert len(mesh.loops)==4*len(mesh.polygons)
        F=read(mesh.loops,'vertex_index',np.int32).reshape(-1,4)
        stats.update(n=len(pos),quads=len(F))
        if key=='rest':
            base=positions(head.data)
            shift=np.linalg.norm(pos[:bake]-base,axis=1)
            stats['retained_max_delta']=float(shift.max())
            if dis:
                displacement=np.linalg.norm(pos-p0,axis=1)
                x,d,z=pos.T
                cheek=(d>-39)&(abs(x)>21)&(abs(x)<41)&(z<-17)&(z>-52)
                check=np.percentile(displacement[cheek],[5,25,50,75,95,99,100])
                stats['skin_um']=(check*1000.).round(2).tolist()
                stats['peak_um']=float(displacement.max()*1000.)
                stats['vault_um']=float(displacement[z>66].max()*1000.)
                assert check[4]>.0006 and displacement.max()<.37
                del displacement,p0
        stats.update(check_angles(pos,F))
        if args.deep:stats.update(overlaps(pos,F))
        stats['seconds']=round(time.time()-tic,2)
        print('HD',key,stats,flush=True)
        results[key]=stats
        del pos,F
    name=args.out or Path(bpy.data.filepath).stem
    (out/('geometry_'+name+'_'+str(args.level)+'.json')).write_text(json.dumps(results,indent=1))
    if args.strict:assert not any(st['fold'] or st.get('pairs',0) for st in results.values())
if __name__=='__main__':main()
