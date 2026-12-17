"""Quick QA on the exact meshes including aperture edges. Blender Python."""
import sys
from pathlib import Path
import numpy as np
import bmesh,bpy
from mathutils.bvhtree import BVHTree
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import studio
def verify(m,shift=None,tag='rest',store=True):
    V=m['verts'].astype(float)
    if shift is not None:V+=shift
    F=m['quads'];T=m['tris']
    faces=F.tolist()+T.tolist()
    B=BVHTree.FromPolygons(V.tolist(),faces,all_triangles=False)
    pairs=B.overlap(B)
    pairs=[(i,j) for i,j in pairs if i<j and not set(faces[i]).intersection(faces[j])]
    q=V[F]
    n0=np.cross(q[:,3]-q[:,0],q[:,1]-q[:,0])
    n1=np.cross(q[:,1]-q[:,2],q[:,3]-q[:,2])
    fold=(n0*n1).sum(1)<0
    print(tag,'folded quads',fold.sum(),'crossings',len(pairs))
    if len(pairs):
        i,j=np.array(pairs).T
        idx=np.array([faces[k][0] for k in i])
        idx2=np.array([faces[k][0] for k in j])
        uv=m['uv'][idx]
        ft=m['feat'][idx]
        ft2=m['feat'][idx2]
        if store:
            np.savez(studio.WORK/f'cross_{tag}.npz',pairs=pairs,indices=idx,fold=np.where(fold)[0])
        for a in np.unique(ft[:,0]):
            sel=ft[:,0]==a
            print(a,int(sel.sum()),'xyz',np.round(V[idx[sel]].min(0),2),np.round(V[idx[sel]].max(0),2),'rings',np.round([ft[sel,1].min(),ft[sel,1].max(),ft2[sel,1].min(),ft2[sel,1].max()],2))
        if len(pairs)<35:print(np.c_[V[idx],ft,ft2].round(2))
    else:
        if store:np.savez(studio.WORK/f'cross_{tag}.npz',pairs=[],indices=[],fold=np.where(fold)[0])
    return len(pairs)
if __name__=='__main__':
    m=np.load(studio.WORK/'face.npz')
    verify(m)
    verify(m,m['blink'],'blink')
    if '--intermediate' in sys.argv:
        for f in (.15,.36,.5,.68,.83,.91,.96):verify(m,m['blink']*f,f'lid{round(100*f)}',False)
