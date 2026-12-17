"""Occipital curls crossing the lower rim of the helmet.
Clumps are specified in a local cylindrical frame behind the jaw. The undercuts
stay inside the metal while tips fall and curl away from the nuchal surface.
"""
from anatomy import *
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d,maximum_filter,gaussian_filter
from fibres import bank,radii
class Occiput:
    def __init__(self,surf):
        self.p=surf.P
        self.n=surf.N
        self.uv=surf.m['uv']
        q=surf.m['quads']
        pick=(abs(self.uv[q[:,0],0])>82)&(self.uv[q[:,0],1]<-42)&(self.uv[q[:,0],1]>-110)
        f=q[pick]
        self.t=np.vstack([f[:,[0,1,2]],f[:,[0,2,3]]])
        a=self.uv[self.t]
        self.tree=cKDTree(a.mean(1))
        # Radius of the neck at one degree and one mm pitch.
        x,d,z=self.p.T
        mask=(z<-29)&(d<-55)
        x=x[mask];d=d[mask];z=z[mask]
        theta=np.arctan2(x,-d-92.)
        rad=np.hypot(x,d+92.)
        rim=np.zeros((200,360))
        np.maximum.at(rim,((-z).astype(int).clip(0,199),np.rint(np.rad2deg(theta)).astype(int)%360),rad)
        self.rim=gaussian_filter(maximum_filter(rim,(5,7),mode='wrap'),(2,2),mode='wrap')
    def attach(self,u,v):
        q=np.c_[u,v]
        tri=self.t[self.tree.query(q,k=10)[1]]
        p=self.uv[tri]
        o=p[:,:,0];x=p[:,:,1]-o;y=p[:,:,2]-o;w=q[:,None,:]-o
        det=x[:,:,0]*y[:,:,1]-x[:,:,1]*y[:,:,0]
        det=np.where(abs(det)>1.e-7,det,.0000001)
        a=(w[:,:,0]*y[:,:,1]-w[:,:,1]*y[:,:,0])/det
        b=(x[:,:,0]*w[:,:,1]-x[:,:,1]*w[:,:,0])/det
        weights=v3(1.-a-b,a,b)
        idx=(np.arange(len(q)),np.argmax(weights.min(2),axis=1))
        t=tri[idx];w=clip(weights[idx],0,1);w/=w.sum(1,keepdims=True)
        return (self.p[t]*w[:,:,None]).sum(1),unit((self.n[t]*w[:,:,None]).sum(1)),t,w
    def clearance(self,phi,z):
        x=np.rad2deg(phi);y=-z
        i=np.floor(x).astype(int);j=np.floor(y).astype(int).clip(0,197)
        a=x-i;b=clip(y-j,0,1)
        r=self.rim
        return mix(mix(r[j,i%360],r[j,(i+1)%360],a),mix(r[j+1,i%360],r[j+1,(i+1)%360],a),b)
def bundle(o,side,seed):
    rng=np.random.default_rng(seed)
    strands=171
    # Root arc, length of vertical fall, extension away from skin, forward
    # sweep, coil radius, coil frequency, phase and return towards the ear.
    design=[
      (103,76,16.,-6.,7.4,1.4,1.7,-4.),
      (114,73,22.,2.,9.8,1.34,-1.6,11.),
      (120,72,21.,13.,8.7,1.09,.33,21.),
      (126,88,19.,-1.,7.8,1.28,-1.34,18.),
      (132,82,28.,-2.,10.42,1.42,.9,18.),
      (137,69,20.,14.,9.89,1.48,-.4,11.),
      (144,83,32.,4.,11.76,1.19,.11,27.),
      (151,79,18.,12.,11.92,1.28,-.67,32.),
      (158,88,27.,1.,8.62,1.43,2.7,15.),
      (164,79,26.,2.,12.2,1.34,-.77,26.),
      (171,75,27.,12.,11.37,1.4,1.37,21.),
      (180,93,26.,14.,12.19,1.17,2.61,22.),
      (189,78,24.,11.,9.87,1.68,-1.46,17.),
      (198,94,25.,7.,12.18,1.12,-2.58,27.),
      (207,92,28.,8.,11.33,1.33,1.68,13.),
      (217,84,27.,11.,12.7,1.22,.1,8.),
      (227,97,27.,4.,10.89,1.41,-.58,6.),
      (236,88,24.,1.,9.16,1.31,2.47,-2.),
      (244,87,29.,-1.,10.9,1.26,-2.28,1.)]
    mass=np.repeat(np.array(design),3,axis=0)
    g=len(mass)
    n=g*strands
    u,fall,inflate,pull,radius,turns,phase,flow=mass.T.copy()
    # Secondary bands in every curl represent clumps with different degrees
    # of freedom. Tips open when the clump turns against gravity.
    layer=np.tile([-1.,.21,1.],len(design))
    u+=rng.normal(0,2.26,g)
    fall+=rng.normal(0,4.36,g)+1.25*side-.91-4.*ramp(u,188.,239.)
    inflate+=rng.normal(0,1.95,g)+5.67*layer-3.11
    flow+=rng.normal(0,4.15,g)-11.44*ramp(u,159,236)
    pull+=rng.normal(0,3.87,g)
    radius+=rng.normal(.32,1.42,g)-3.11*ramp(u,140.,212.)
    turns+=rng.normal(.017,.124,g)-.221*ramp(u,167.,231.)
    phase+=rng.normal(0,.68,g)+.68*side+.44*ramp(u,167.,231.)
    v=rng.uniform(65,77,g)+layer*5.6
    hue=clip(rng.normal(.608,.149,g)+.067*layer-.086*ramp(u,173.,238.),.26,.848)
    def expand(x):return np.repeat(x,strands)[:,None]
    def random(width=1):return rng.normal(0,width,(n,1))
    def uniform(m=0,M=1):return rng.uniform(m,M,(n,1))
    u=clip(expand(u)+random(3.91),98.1,247.48)*side
    v=-clip(expand(v)+random(3.37),54.6,89.5)
    q,N,tri,w=o.attach(u[:,0],v[:,0])
    t=np.linspace(0.,1.,44)[None]
    phi0=np.arctan2(q[:,0:1],-q[:,1:2]-92.)
    R0=np.hypot(q[:,0:1],q[:,1:2]+92.)
    fly=uniform()<.023
    breadth=clip(random(.051)+1.,.76,1.19)*(1+.44*fly)
    length=np.clip(expand(fall)+random(2.18)+fly*random(10.1),54.,103.)
    twist=2*pi*(expand(turns)+random(.009))
    angle=expand(phase)+random(.067)+twist*(.58*t+.42*t*t)
    spiral=expand(radius)*breadth*ramp(t,.07,.78)
    # Loose helix in a tilted plane. Only the distal section turns against gravity.
    z=q[:,2:3]-length*t+sin(angle-.29)*spiral*.84+5.5*ramp(t,.73,1.)
    z-=2.4*ga(t,.74,.18)
    z+=random(1.12)*ramp(t,.26,.88)
    axial=expand(pull)*ramp(t,.04,.69)+expand(flow)*ramp(t,.38,1.)+spiral*(.76*sin(angle+.52))
    axial+=random(1.18)*ramp(t,.1,.43)+random(1.46)*ramp(t,.61,.98)
    alpha=phi0+side*axial/76.
    alpha=side*np.minimum(side*alpha,2.03+.056*ramp(t,.71,1.)+.033*random())
    alpha=mix(phi0,alpha,ramp(t,.01,.22))
    half=expand(inflate)+random(1.19)
    extent=half*ramp(t,-.17,.566)
    shoulder=spiral*(.85*cos(angle)+.41*sin(angle-.72))
    R=R0+(extent+shoulder)*ramp(t,-.023,.23)
    R+=1.72*sin(t*7.41+expand(phase))*ramp(t,.02,.51)
    # Frizz in two orthogonal directions, shared frequency inside a clump but
    # individual variation at wavelengths comparable to a few millimetres.
    amp=uniform(.091,.44)*(1+1.97*fly)
    wave=uniform(17.7,41.4)
    for j in range(2):
        noise=gaussian_filter1d(rng.normal(0,1,(n,t.size)),1.35,axis=1)
        noise=(.44*sin(t*wave+uniform(-pi,pi))+.75*noise)*amp*ramp(t,0,.24)
        if j==0:R+=noise
        else:alpha+=noise/71.
    # Keep a reserve beneath the neck roll. This boundary ceases below the rim.
    limit=65.+3.8*(np.cos(alpha)+.6)+32.*ramp(z,-77.,-101.)
    R-=np.maximum(R-limit,0)*ramp(t,.02,.21)
    R=gaussian_filter1d(R,1.13,axis=1,mode='nearest')
    clearance=o.clearance(alpha,z)
    R=np.maximum(R,clearance+(.5+uniform(0,2.7))*ramp(t,.03,.28))
    R=mix(R0-.09,R,ramp(t,-.015,.114))
    def guide(x):
        return np.repeat(x.reshape(g,strands,-1).mean(1),strands,axis=0)
    # Individual locks gather and separate as the wave turns. A family of
    # finer groups interrupts the silhouettes and produces tapered tips.
    group=np.repeat(rng.uniform(0,2*pi,g*9),strands//9)[:,None]
    clump=ramp(t,.023,.42)*(.567+.108*sin(t*9.64+expand(phase)))*(1.-fly*.92)
    alpha=mix(alpha,guide(alpha),clump)
    R=mix(R,guide(R),clump)
    z=mix(z,guide(z),clump)
    q1=ramp(t,.14,.79)*uniform(.57,1.32)
    alpha+=q1*.018*cos(angle+group)
    R+=q1*1.84*sin(angle+group+.17)
    z+=q1*1.21*sin(angle+group+1.23)
    R=np.maximum(R,mix(R0-.09,o.clearance(alpha,z)+.59,ramp(t,0.,.2)))
    V=v3(R*sin(alpha),-92.-R*cos(alpha),z)
    V[:,0]=q-N*.12
    where=q[:,None,:]+N[:,None,:]*ramp(t[...,None],-.015,.063)*.97
    V[:,1]=.31*where[:,1]+.69*V[:,1]
    # Vary taper and grey at follicle level.
    rad=clip(rng.normal(.039,.0082,n),.017,.062)*np.where(fly[:,0],.83,1.)
    widths=radii(rad,t,.91,.09,3.25)
    shade=clip(expand(hue)+random(.087)-.31*(uniform()<.11),.079,.995)
    return bank('Nape.'+('L' if side==1 else 'R'),V,q,tri,w,widths,shade[:,0],N,.075)
def under_rim(surf):
    o=Occiput(surf)
    return [bundle(o,side,421301+side*511) for side in (-1,1)]
