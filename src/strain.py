"""Reserve room for tissue compression by fairing high twist on either diagonal.
The polar vault is covered, but also has to survive subdivision and sculpt mode.
"""
from anatomy import *
from sculpt import relax

def vault(m):
    _,z=m['uv'].T
    p=m['verts']
    span=np.flatnonzero(z==103.)
    more=np.flatnonzero(z>103.005)
    angle=np.arange(len(span))*(2*pi/len(span))-pi
    # At this latitude the sides converge to a mildly elliptical paraboloid.
    def ring(idx,t,rad,amount=1.,corr=None):
        r=rad if corr is None else rad*corr
        pt=v3(10.34*r*sin(t),-94.66+9.85*r*cos(t)+1.34*r*r,103.56-.82*r*r)
        p[idx]=mix(p[idx],pt,amount)
    for h,amount,rad in ((101.,.13,2.05),(101.8,.39,1.701),(102.5,.76,1.333),(103.,1.,1.)):
        ring(np.flatnonzero(abs(z-h)<.002),angle,rad,amount)
    rad=.748
    while len(angle)>0:
        n=len(angle)
        corr=np.ones(n)
        # Group the rim in fours. Each odd pair enters a diamond on the
        # inside row. Soften near-collinearity in the middle of each run.
        if n>12:corr[np.arange(2,n//4*4,4)]=1.+min(.027,1.43/n)
        ring(more[:n],angle,rad,corr=corr)
        more=more[n:]
        if n<=12:break
        ar=np.arange(0,(n//4)*4,4)
        angle=angle[np.sort(np.r_[ar,ar+2,np.arange(4*(n//4),n)])]
        rad*=.607
    assert len(more)==1
    p[more]=[0.,-94.66,103.56]

def angle_score(P,Q):
    """Cosine of the largest normal change across either diagonal."""
    a,b,c,d=P[Q].transpose(1,0,2)
    n0=unit(np.cross(a-d,b-a))
    n1=unit(np.cross(b-a,c-b))
    n2=unit(np.cross(c-b,d-c))
    n3=unit(np.cross(d-c,a-d))
    return np.minimum(np.einsum('ij,ij->i',n0,n2),np.einsum('ij,ij->i',n1,n3))

def fair(m,A):
    vault(m)
    P=m['verts']
    f,k,t=m['feat'].T
    x,d,z=P.T
    # These small areas carry the full upward pull of both zygomaticus
    # major and the levator labii, or the force of the lower orbicularis.
    heavy=bell(abs(x),z,30.18,-57.47,10.8,10.43,.63)*ramp(d,-22.,-9.)
    orbit=(abs(f)==1)*ramp(k,3.8,6.5)*ramp(k,17.9,14.3)
    outer=bell(abs(x),z,34.26,-9.3,17.44,10.37)*orbit
    hood=(f==1)*ramp(k,2.66,4.78)*ramp(k,9.78,6.73)
    # Blend at submillimetre scale, preserving the shoulder of each crease.
    roll=(f==-2)*ramp(k,.21,.87)*ramp(k,5.8,3.41)*ga(abs(t),21.17,2.74)
    w=.43*heavy+.47*outer+.22*hood+.64*roll
    soft=relax(P,A,.65,3)
    P+=w[:,None]*(soft-P)
    Q=m['quads']
    free=np.where(abs(f)==1,ramp(k,2.68,4.66),1.)
    tolerance=(.45+.24*heavy+.24*orbit+.085*outer+.1*hood+.34*roll)*free
    tolerance=tolerance[Q].max(axis=1)
    for i in range(8):
        score=angle_score(P,Q)
        mask=score<tolerance
        if not np.any(mask):break
        hot=np.zeros(len(P))
        np.maximum.at(hot,Q[mask].ravel(),np.repeat(clip(.38+1.22*(tolerance[mask]-score[mask]),.38,.92),4))
        hot=np.maximum(hot,.9*(A@hot))
        P[:]=relax(P,A,.77*hot,2)
    print('Twist reserve',i,'min',np.min(score).round(4),'active',int(mask.sum()))
    m['verts']=P
