"""Reconcile hand-carved forms and consistent differential shading from two portraits.
No head template, external geometry, photograph or texture is loaded by Blender here.
The unknowns of the regularised solve are scalar *corrections* along skin normals.
"""
from anatomy import *
from measure import field,allowed
from scipy.sparse import csr_matrix,coo_matrix,identity,diags
from scipy.sparse.linalg import cg
from threadpoolctl import threadpool_limits
from sculpt import neighbours,relax
import cv2
def get(m,A):
    V=m['verts'].astype('float64')
    x,d,z=V.T
    a=abs(x)
    f,k,t=m['feat'].T
    N=normals(dict(verts=V,quads=m['quads']))
    # Taper near tissue folds which are not visible from the observations.
    vv=unit(np.array([-.084,.99,.083])[None,:]-V/1448.)
    facing=(N*vv).sum(-1)
    conf=allowed(x,d,z,m['tag'])
    conf*=ramp(facing,.19,.66)*ramp(d,-26,-13)
    conf*=np.where(abs(f)==1,ramp(k,5.2,8.1),np.where(abs(f)==2,ramp(k,4.,8.7),1.))
    conf*=1-.85*ga(a,10.6,10.9)*ga(z,-39.03,10.9)
    conf*=1-.86*bell(a,z,32.08,18.16,21.36,6.3,.01)
    conf*=1-.77*bell(a,z,9.7,-57.,13.,10.5)
    # Include a halo around active vertices so neighbours are smooth up to mask.
    subset=np.flatnonzero((d>-47)&(z<63)&(z>-123))
    conf=conf[subset]
    sub=A[subset][:,subset].tocsr()
    sub=sub+diags(1-sub.sum(1).A1)
    x,d,z,a=x[subset],d[subset],z[subset],a[subset]
    fields=field(m,'pairs.npz','slopes')[subset]
    N=N[subset];V=V[subset]
    N=unit(relax(N,sub,.43,2))
    return dict(P=V,N=N,a=a,fields=fields,conf=conf,sub=sub,subset=subset)
def probe(m):
    data=get(m,neighbours(m))
    S=data['sub'];P=data['P'];N=data['N']
    x,d,z=P.T;a=abs(x)
    R=relax(np.c_[P,N],S,.81,58)
    planes=unit(R[:,3:])
    bump=((P-R[:,:3])*planes).sum(-1)
    h2=((P-relax(P,S,.76,6))*planes).sum(-1)
    X=np.c_[N-planes,h2,bump]
    Y=data['fields'][:,:2]
    valid=(data['conf']>.31)
    for label,region in {'face':np.ones(len(x),bool),'eye':(z<-6)&(z>-24)&(a>17),'fh':(z>21),'nose':(z<-8)&(z>-37)&(a<20),'cheek':(z<-26)&(z>-87)&(a>20),'chin':(z<-83)&(a<25)}.items():
        q=valid&region
        print(label,'vertices',q.sum(),'RMS',[round(float(r),4) for r in Y[q].std(axis=0)],'scale',X[q].std(axis=0).round(3))
        for y in Y[q].T:
            x0=X[q]
            w=np.ones(len(y))
            for it in range(6):
                coef=np.linalg.lstsq(x0*w[:,None],y*w,rcond=None)[0]
                pred=x0@coef
                err=y-pred
                w=(.071**2+err**2)**-.25
            print('   direction, curvature',coef.round(3),'corr',np.round(np.corrcoef(y,pred)[0,1],3))
if __name__=='__main__':
    m=np.load(WORK/'face.npz')
    with threadpool_limits(limits=1):probe(m)


def derivative(V,N,S):
    i,j=S.nonzero()
    r=V[j]-V[i];a=N[i]
    r-=a*(a*r).sum(axis=1)[:,None]
    r/=np.maximum(.033,(r*r).sum(axis=1))[:,None]**.5
    H=np.zeros((len(V),3,3),float)
    for u in range(3):
        for v in range(u+1):
            H[:,u,v]=H[:,v,u]=np.bincount(i,weights=r[:,u]*r[:,v],minlength=len(V))
    H+=np.eye(3)*.152+N[:,:,None]*N[:,None,:]
    jac=np.einsum('nij,nj->ni',np.linalg.inv(H)[i],r)
    length=np.linalg.norm(V[j]-V[i],axis=1)
    jac/=np.maximum(.23,length)[:,None]
    operators=[]
    for k in range(3):
        D=coo_matrix((jac[:,k],(i,j)),shape=S.shape).tocsr()
        operators.append(D-diags(D.sum(1).A1))
    return operators
def run(m,A,level=1):
    import time
    t=time.time()
    data=get(m,A)
    S=data['sub'];V=data['P'];N=data['N']
    x,d,z=V.T;a=abs(x)
    first,second,agree=data['fields'].T
    confidence=data['conf']
    # Compare projected-illumination derivatives against smooth reference
    # normals. This retains the profile and low-frequency volume of every area.
    low=relax(np.c_[V,N],S,.77,52)
    n0=unit(low[:,3:])
    height=((V-low[:,:3])*n0).sum(-1)
    middle=relax(V,S,.81,5)
    small=((V-middle)*n0).sum(-1)
    normalOffset=N-n0
    reg=(1.-confidence)
    I=identity(len(V),format='csr')
    Q=I-S
    U=I-(I-.74*Q)**3
    G=derivative(V,N,S)
    # Regularisation bounds skin stretch and collapses at opening boundaries.
    lhs=diags((.096+reg*.19)**2)
    for op in G:lhs+=.121**2*(op.T@op)
    lhs+=.38**2*(Q.T@Q)
    rhs=np.zeros(len(V))
    decay=1-.19*ga(a,11.8,11)*ga(z,-33.42,15)
    for L,signal,c in [
      (np.array([-.107,.127,.266]),first,confidence*(.58+.42*agree)),
      (np.array([.179,.109,.221]),second,confidence*agree*.81)]:
        def soften(x,v):return np.tanh(x/v)*v
        shade=(normalOffset@L)+.214*small+.047*height
        # Offset shallow detail where the fine grooves survive in both views.
        measured=soften(signal,.36)*decay
        err=soften(measured-shade,.31)
        D=-sum(q*g for q,g in zip(L,G))+.364*U
        W=diags(c)
        lhs+=D.T@W@D
        rhs+=D.T@(err*c)
    pre=diags(1./np.asarray(lhs.diagonal()))
    sol,info=cg(lhs.tocsr(),rhs,M=pre,rtol=.00025,maxiter=105)
    h=.88*np.tanh(sol/.88)*smooth(confidence/.89)
    h*=1-.61*ga(a,15,18)*ga(z,-32,13.)
    # Resist contraction and retain the proportions in isolated measurements.
    h=h-.52*relax(h,S,.83,65)
    h*=confidence**.47
    # Normals are regularised before displacement so neighbouring points do
    # not cross on the inward wall of a tightly folded cheek or eye bag.
    travel=unit(relax(N,S,.81,22))
    variation=(N*(N-S@N)).sum(-1)
    stable=1.-.82*ramp(relax(variation[:,None],S,.73,5)[:,0],.019,.13)
    stable*=1.-.46*ga(a,10,22)*ga(z,-101,12)-.18*ga(a,14,17)*ga(z,17,21)
    delta=travel*(stable*h)[:,None]*level
    arr=np.zeros_like(m['verts'])
    arr[data['subset']]=relax(delta,S,.21,1)
    print('Inferred differential',time.time()-t,'cg',info,'mm',np.percentile(h[confidence>.5],[.5,1,10,50,90,99,99.5]).round(3))
    return arr
def refine(m,A,level=1.):
    with threadpool_limits(limits=1):
        return run(m,A,level)
