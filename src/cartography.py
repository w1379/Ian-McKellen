"""Additional chart controls for the non-planar palpebral, oral and neck regions."""
from anatomy import *

def aperture(U,V,feat):
    # Polar coordinates continue the full paired loops into each cavity. The
    # residual hole reserves space for filtering beyond the innermost edge.
    f,k,t=feat.T
    for zone in (-1,1,2):
        lip=zone==2
        seg=np.flatnonzero((abs(f)==(2 if lip else 1)) & (True if lip else (U*zone>0)))
        rings=np.unique(k[seg])
        idx=seg.reshape(len(rings),-1)
        assert np.max(abs(k[idx]-rings[:,None]))<1.e-5
        theta=np.arange(idx.shape[1])[None,:]*(2*pi/idx.shape[1])
        l=rings[:,None]
        angle=-cos(theta)
        height=sin(theta)
        b=np.maximum(l,0.)
        if lip:
            scale=clip(-l/10.,0.,1.)**.71
            x=(28.42+.717*b-4.84*scale)*angle-.58
            y=(3.07+.91*b-2.11*scale)*height-71.7-.029*x
            w=ramp(b,9.73,2.45)
        else:
            scale=clip(-l/6,0.,1.)**.86
            x=(13.45+.66*b-3.68*scale)*angle+31.64
            y=(4.56+.92*b-3.1*scale)*height-1.11-.038*(x-31.7)
            x*=zone
            w=ramp(b,8.36,2.21)
        U[idx]=mix(U[idx],x,w)
        V[idx]=mix(V[idx],y,w)
    return U,V

def pack(u,v):
    # Increase vertical texture space over the submental plane and throat.
    # Columns tend in gradually with the reduction in the neck circumference.
    b=ramp(-v,91,146)
    u0=np.minimum(abs(u),75.)
    a=u0*(1-.522*b)
    a+=np.maximum(0,abs(u)-75.)*(23.+75*.522*b)/173.
    a=np.sign(u)*a
    # A monotonic cubic gives a continuous texture footprint at the chin.
    from scipy.interpolate import PchipInterpolator
    g=PchipInterpolator([-161,-133,-116,-98,-75,-38,3,23,34,54,78,103],
                        [-95.8,-67.4,-50.46,-36.,-16.96,13.48,49.67,67.94,77.1,85.13,88.17,89.86])
    b=g(clip(v,-161.,103.))
    return np.c_[a*.997,b]/196.+.5

def cap_chart(verts,unrolled):
    # The poles are separate planar islands. Supply per-corner coordinates at
    # the split edges with corner_uv() below. Main seam runs along the occiput.
    v=unrolled[:,1]
    x=np.zeros((len(v),2),float)
    for s,aperture,steps in [(1,103.,[.79]),(-1,-161.,[.98,.951,.913,.872,.825,.75])]:
        rim=np.flatnonzero(v==aperture)
        pending=np.flatnonzero((v-aperture)*s>0.)
        a=np.arange(len(rim))/len(rim)*2*pi-pi
        radial=np.stack([np.sin(a),-s*np.cos(a)],axis=1)
        centre=np.array([-s*6.25,94.])
        radius=3.27
        x[rim]=centre+radius*radial
        for q in steps:
            x[pending[:len(rim)]]=centre+radius*q*radial
            pending=pending[len(rim):]
        radius*=steps[-1]
        # Preserve order through the same paired valence reduction as mesh().
        while len(radial)>12:
            L=len(radial);ar=np.arange(0,(L//4)*4,4)
            chosen=np.sort(np.r_[ar,ar+2,np.arange(4*(L//4),L)])
            radial=radial[chosen]
            radius*=.636
            x[pending[:len(radial)]]=centre+radius*radial
            pending=pending[len(radial):]
        assert len(pending)==1
        x[pending]=centre
    return x/196.+.5
def corner_uv(m):
    # Returns a UV per face corner in Blender mesh order. Also used by UV QA.
    F=m['quads']
    triangles=m['tris']
    uv=m['atlas']
    cap=cap_chart(m['verts'],m['uv'])
    collar=m['uv'][:,1]
    q=uv[F].copy()
    wrap=(np.ptp(q[:,:,0],axis=1)>.6)[:,None]&(q[:,:,0]<.4)
    q[:,:,0][wrap]+=.9985
    idx=((collar[F]>103.005)|(collar[F]<-161.005)).any(axis=1)
    q[idx]=cap[F[idx]]
    return np.vstack([q.reshape(-1,2),cap[triangles].reshape(-1,2)])
