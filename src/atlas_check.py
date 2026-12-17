"""Check signed UV Jacobians at all four corners and report texture stretch."""
from anatomy import *
from atlas import unwrap
from cartography import corner_uv
def slant(q):
    d=np.roll(q,-1,axis=1)-q
    return d[:,:,0]*np.roll(d[:,:,1],-1,axis=1)-d[:,:,1]*np.roll(d[:,:,0],-1,axis=1)
def check(m):
    v=m['verts']
    F=m['quads']
    c=corner_uv(m)*196.
    q=c[:F.size].reshape(-1,4,2)
    t=c[F.size:].reshape(-1,3,2)
    B=slant(q)
    wrong=np.flatnonzero(B.min(1)<=0)
    print('UV quads',len(q),'zero or flipped',len(wrong),'triangles',len(t),'zero or flipped',int((slant(t).min(1)<=0).sum()),'bounds',c.min(0).round(5),c.max(0).round(5))
    if len(wrong):
        for a in np.array_split(wrong,min(10,len(wrong))):
            j=a[len(a)//2]
            print(j,v[F[j,0]].round(2),m['feat'][F[j,0]].round(2),m['uv'][F[j,0]],B[j].round(5))
    # Actual UV singular values in the head patch, 1 = 1 chart mm per mm.
    U=np.stack([q[:,2]-q[:,0],q[:,3]-q[:,1]],axis=1)
    X=np.stack([v[F[:,2]]-v[F[:,0]],v[F[:,3]]-v[F[:,1]]],axis=1)
    bands=np.linalg.svd(np.linalg.pinv(U)@X,compute_uv=False)
    r=bands[:,0]/np.maximum(.00001,bands[:,1])
    x,d,z=v[F[:,0]].T
    f,k,t0=m['feat'][F[:,0]].T
    for name,mask in [('lid',(abs(f)==1)&(k>=0)),('lip',(abs(f)==2)&(k>=0)),('nose',(abs(x)<20)&(d>10)&(z>-50)&(z<-20)),('neck',(z<-121)&(z>-164)&(abs(x)<43)),('cheeks',(abs(x)>20)&(abs(x)<50)&(z>-58)&(z<-15))]:
        print(name,'aspect q50,95,99.9',np.percentile(r[mask&(d>-46)],[50,95,99.9]).round(2))
    return len(wrong)+int((slant(t).min(1)<=0).sum())
if __name__=='__main__':
    import sys
    m=dict(np.load(WORK/'face.npz'))
    m['atlas']=unwrap(m)[0].astype('float32')
    fail=check(m)
    if not fail and '--refresh' in sys.argv:
        m['loop_uv']=corner_uv(m)
        save(m)
    sys.exit(int(bool(fail)))
