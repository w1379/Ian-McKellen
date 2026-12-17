"""Evaluate the actual hair and moving garment in coat space, without rendering.
Diagnostic only, in millimetres. A hair inside a closed tailoring panel is counted
using the nearest triangle's interpolated side at the exposed collar.
"""
from pathlib import Path
import bpy,sys,argparse,json,numpy as np
from mathutils.bvhtree import BVHTree
F=Path(__file__).resolve().parents[1]
d=bpy.data.objects
s=bpy.context.scene
def get(seq,n,key,dtype='f'):
    q=np.empty((len(seq),n),dtype)
    seq.foreach_get(key,q.ravel())
    return q
def local(o,owner):
    align=np.array(owner.matrix_world.inverted()@o.matrix_world)
    x=get(o.data.vertices,3,'co') if o.type=='MESH' else get(o.data.attributes['position'].data,3,'vector')
    return (x@align[:3,:3].T+align[:3,3])*1000.
def tree(p,tri):
    ids,labels=np.unique(tri,return_inverse=True)
    return BVHTree.FromPolygons(p[ids].tolist(),labels.reshape((-1,3)).tolist(),all_triangles=True)
def measure(geom,pick):
    co,n,face,dist=geom.find_nearest(pick)
    return dist if np.dot(pick-co,n)>0 else -dist
def test(a):
    out={}
    for o in s.objects:
        if o.type=='CURVES' and not o.name.startswith('Nape.'):o.hide_viewport=True
    for i in a.frames:
        s.frame_set(i);dg=bpy.context.evaluated_depsgraph_get()
        root=d['Dress   /   Move'].evaluated_get(dg)
        points=[];polys=[];skip=0
        for name in ('03  ·  Melton stand','04  ·  Mantle','05  ·  Raised facing'):
            o=d[name].evaluated_get(dg)
            p=local(o,root)
            o.data.calc_loop_triangles()
            f=get(o.data.loop_triangles,3,'vertices','i')
            f=f[p[f,2].max(1)>-188.]
            points.append(p);polys.append(f+skip);skip+=len(p)
        cloth=tree(np.vstack(points),np.vstack(polys))
        out[i]={}
        for side in ('R','L'):
            ob=d['Nape.'+side].evaluated_get(dg)
            x=local(ob,root).reshape((len(ob.data.curves),-1,3))
            assert x.shape[1]==44
            tip=x[:,-1]
            dist=np.array([measure(cloth,q)for q in tip])
            P=x[::7,26:-1:3].reshape(-1,3)
            P=P[P[:,2]<-110.]
            other=np.array([measure(cloth,q)for q in P])
            lower=np.where(dist<-.27)[0]
            segment=np.linalg.norm(np.diff(x,axis=1),axis=2)
            record={'tip_mm':np.round(np.percentile(dist,[0,.1,2,33,50,92]),3).tolist(),
                'deep_tips':len(lower),'inner_mm':round(float(other.min()),3),'deep_inner':int((other<-.27).sum()),
                'x_side':np.round(np.percentile(abs(tip[:,0]),[50,99,100]),2).tolist(),
                'z':np.round(np.percentile(tip[:,2],[0,5,50,95]),2).tolist(),
                'segment_mm':np.round(np.percentile(segment,[.1,50,99.9,100]),3).tolist()}
            if len(lower):
                record['box']=[np.round(op(tip[lower],axis=0),2).tolist()for op in (np.min,np.max)]
                record['worst']=np.round(tip[dist.argmin()],2).tolist()
            out[i][side]=record
            print('Hair',i,side,record['tip_mm'],'penetration',len(lower),record['deep_inner'],record['inner_mm'],record.get('worst'),flush=True)
    (F/'work'/'acting'/(a.name+'.json')).write_text(json.dumps(out,indent=1),'utf8')
if __name__=='__main__':
    ps=argparse.ArgumentParser()
    ps.add_argument('--name',default='Curls')
    ps.add_argument('--frames',type=int,nargs='+',default=[1,226,554,742,1090,1412])
    test(ps.parse_args(sys.argv[sys.argv.index('--')+1:]))
