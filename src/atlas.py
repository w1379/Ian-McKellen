"""Surface coordinates, rest-space measurements and scan conversion for the skin maps."""
from anatomy import *
from numba import njit
from scipy.sparse import coo_matrix,diags
def unwrap(m):
    x,d,z=m['verts'].T
    u,v=m['uv'].T.copy()
    f,k,t=m['feat'].T
    # flatten the mouth rim away from the oral opening and pack its inside
    # with a monotonic contraction. Eyes carry separate conjunctival returns.
    q=abs(f)==2
    a=abs(t)
    w=clip(-k/10,0,1)
    v[q]+=(np.sign(f)*1.66*ramp(k,8,0)*np.maximum(0,1.-(a/29.2)**2)**.52)[q]
    v[q]=mix(v[q],-72+(v[q]+72)*.12,w[q])
    u[q]*=(1.-.23*w[q])
    q=abs(f)==1
    w=clip(-k/6,0,1)
    v[q]=mix(v[q],-1.2+(v[q]+1.2)*.43,w[q])
    u[q]=mix(u[q],np.sign(u[q])*31.6+(u[q]-np.sign(u[q])*31.6)*.67,w[q])
    from cartography import aperture,pack,cap_chart
    u,v=aperture(u,v,m['feat'])
    # soften local extremes of texel aspect ratio with a few passes of a
    # positive, distance-weighted harmonic map. Lock seam and hidden boundaries.
    F=m['quads']
    i,j=F.ravel(),np.roll(F,-1,axis=1).ravel()
    L=np.linalg.norm(m['verts'][i]-m['verts'][j],axis=1)
    A=coo_matrix((1/np.maximum(.092,L)**1.05,(i,j)),shape=(len(x),len(x))).tocsr()
    A=A+A.T
    A=diags(1./np.maximum(.01,A.sum(1).A1))@A
    Y=np.c_[u,v]
    hold=.75*ramp(abs(u),75,63)*ramp(v,61,43)*ramp(v,-117,-109)
    hold*=np.where(q,ramp(k,-6,-4),np.where(abs(f)==2,ramp(k,-10,-8),1))
    UV=Y.copy()
    for _ in range(42):
        UV+=(A@UV-UV+.005*(Y-UV))*hold[:,None]
    u,v=UV.T.copy()
    u=u*(1+.33*ga(u,0,28)*ga(v,-31,25))
    v+=ga(u,0,22)*(1.72*ga(v,-18,8)-2.3*ga(v,-47,8))
    uv=pack(u,v)
    mask=(m['uv'][:,1]>103.005)|(m['uv'][:,1]<-161.005)
    uv[mask]=cap_chart(m['verts'],m['uv'])[mask]
    # Lower-lip and orbital masks.
    verm=np.where(f==2,3.74+.5*ga(a,6.5,2.5)-.72*ga(a,0,3.5),5.5+.52*ga(a,8.14,3.51))
    verm*=.61+.39*np.maximum(1-(a/29.6)**2,0)**.36
    lip=np.where(abs(f)==2,ramp(k,verm+1.25,verm-.7)*ramp(a,30,23),0)
    eyelid=np.where(abs(f)==1,1.-ramp(k,.46,3.25),0)
    mucosa=np.where(abs(f)==1,1-ramp(k,-1.39,.15),0)
    return uv,lip,eyelid,mucosa
@njit(cache=True)
def rasterize(P,F,attrib,n):
    # Vertex attribute rasterizer, winding independent and texel centred
    AT=np.zeros((n,n,attrib.shape[1]+1),np.float32)
    for ii in range(len(F)):
        for t in range(2):
            i,j,k=F[ii,0],F[ii,1+t],F[ii,2+t]
            ax,ay=P[i,0],P[i,1]
            bx,by=P[j,0],P[j,1]
            cx,cy=P[k,0],P[k,1]
            lx=max(0,int(min(ax,bx,cx)));hx=min(n,int(max(ax,bx,cx))+1)
            ly=max(0,int(min(ay,by,cy)));hy=min(n,int(max(ay,by,cy))+1)
            if hx-lx>n//9 or hy-ly>n//9:continue
            den=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
            if abs(den)<.00001:continue
            for y in range(ly,hy):
                for x in range(lx,hx):
                    a=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/den
                    b=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/den
                    c=1-a-b
                    if min(a,b,c)>=-1.e-5:
                        for s in range(attrib.shape[1]):
                            AT[y,x,s]=a*attrib[i,s]+b*attrib[j,s]+c*attrib[k,s]
                        AT[y,x,-1]=1.
    return AT
def surface(m,n):
    uv,lip,lid,wet=unwrap(m)
    N=normals(m)
    P=uv.copy()
    P[:,1]=1-P[:,1]
    P=P*n-.5
    # Concavity for the small local change in perfusion; not a baked shadow.
    from sculpt import neighbours,relax
    v=m['verts']
    sm=relax(v.copy(),neighbours(m),.69,15)
    concavity=((sm-v)*N).sum(axis=1)
    collar=m['uv'][:,1]
    F=m['quads']
    # Both cap islands are solid-colour skin and need no rasterisation.
    valid=(collar>=-161.)&(collar<=103.)
    F=F[valid[F].all(axis=1)]
    atlas=rasterize(P.astype('float32'),F,np.c_[v,N[:,1],lip,lid,wet,concavity].astype(np.float32),n)
    return atlas
if __name__=='__main__':
    import cv2
    m=np.load(WORK/'face.npz')
    y=surface(m,1200)
    cv2.imwrite(str(WORK/'atlas.jpg'),clip(np.stack([y[:,:,4]*.6+y[:,:,8]*.25, (y[:,:,1]+20)*.014+.13,y[:,:,3]*.56+y[:,:,5]*.4],axis=-1)*255.,0,255).astype('uint8'))
    print('area',y[:,:,8].mean())
