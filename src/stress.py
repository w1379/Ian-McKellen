"""Preflight coupled movements before adding eye contact and subdivision.
Fast head-local test of all four corners in several operating regimes.
No images, external geometry, key frames or timeline evaluation are involved.
"""
from anatomy import *
from poses import pose,poses,resolve,channels,bindings
import numba
from numba import njit
import json

@njit(cache=True)
def norm_sine(a,b,c):
    ux=a[0]-b[0];uy=a[1]-b[1];uz=a[2]-b[2]
    vx=b[0]-c[0];vy=b[1]-c[1];vz=b[2]-c[2]
    x=uy*vz-uz*vy;y=uz*vx-ux*vz;z=ux*vy-uy*vx
    r=1./np.sqrt(1.e-20+x*x+y*y+z*z)
    return x*r,y*r,z*r
@njit(cache=True)
def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
@njit(cache=True)
def score(V,Q):
    out=np.empty(len(Q),np.float32)
    for i in range(len(Q)):
        a,b,c,d=V[Q[i,0]],V[Q[i,1]],V[Q[i,2]],V[Q[i,3]]
        out[i]=min(dot(norm_sine(d,a,b),norm_sine(b,c,d)),dot(norm_sine(a,b,c),norm_sine(c,d,a)))
    return out

from loads import exercises,hard_loads

def atlas():
    m=dict(np.load(WORK/'face.npz'))
    bank=dict(np.load(WORK/'forms.npz'))
    return m,bank

def apply(V,bank,cfg,raw=False):
    P=V.copy()
    for k,w in (cfg if raw else resolve(cfg)).items():
        if w:P[bank[k+'/i']]+=bank[k+'/v']*w
    return P

def report(m,bank,cases,brief=False):
    p=m['verts']
    v=p.astype(np.float32)
    f=m['feat']
    q=m['quads']
    q=q[(v[q[:,0],1]>-81)&(v[q[:,0],2]<51)&(v[q[:,0],2]>-135)]
    detail={}
    for key,value in cases.items():
        P=apply(v,bank,value)
        x=score(P,q)
        bad=x<=.0
        if np.any(bad) or not brief:
            j=q[np.argmin(x),0]
            sel=q[bad,0]
            print(f'{key:10} {x.min():.2f} {(x<.17).sum():3}/{len(sel):3}',v[j].round(1),f[j].round(1))
            detail[key]=dict(count=int(bad.sum()),small=int((x<.17).sum()),min=float(x.min()),bad=np.c_[v[sel],f[sel]].round(3).tolist())
    print('Cases',len(cases),'bad',sum(bool(d['count']) for d in detail.values()),'twist',sum(d['count'] for d in detail.values()))
    return detail
if __name__=='__main__':
    m,bank=atlas()
    if '--keys' in sys.argv:
        raw={n:{n:1.} for n,e,v in bindings()}
        for n,val in channels.items():
            if val[0]<0. and n in raw:raw[n+'-']={n:val[0]}
        for n,u in raw.items():
            x=score(apply(m['verts'],bank,u,True),m['quads'])
            if x.min()<=0:print('Raw',n,x.min(),(x<=0).sum())
        print('Raw keys',len(raw))
    which=exercises()
    if "--all" in sys.argv: which.update({"extreme_"+str(i):p for i,p in enumerate(hard_loads())})
    if '--all' in sys.argv:which={**{'library_'+n:v for n,v in poses.items()},**which}
    detail=report(m,bank,which,'--brief' in sys.argv)
    (WORK/'strain.json').write_text(json.dumps(detail))
