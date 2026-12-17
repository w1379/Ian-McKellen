"""Layered modelling passes on the neutral head.
The signed offsets are evaluated on the physical mesh, including the underside
of folds. A material override does not remove any of the forms modelled here.
"""
from anatomy import *
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix,diags
import itertools
def neighbours(m):
    f=m['quads']
    t=m['tris']
    a,b=np.vstack([np.c_[j.ravel(),np.roll(j,-1,axis=1).ravel()] for j in (f,t)]).T
    n=len(m['verts'])
    A=coo_matrix((np.ones(len(a)),(a,b)),shape=(n,n)).tocsr()
    A=A+A.T; A.data[:]=1
    return diags(1./np.maximum(1,A.sum(1).A1))@A
def relax(U,A,w,n=8):
    if not np.isscalar(w):w=w.reshape(-1,1)
    for _ in range(n):
        U=U+(A@U-U)*w
    return U
def polish(m,A):
    V=m['verts']
    x,d,z=V.T
    k=m['feat'][:,1]
    form=m['feat'][:,0]
    a=abs(x)
    w=np.where(abs(form)==0,1.,ramp(k,1,7))
    w*=.27+.72*ramp(a,23,65)
    w*=1-.51*bell(a,z,10,-35,14,16)
    w+=.22*(1-w)*np.isin(abs(form),[1,2])*ramp(k,.1,1.7)
    w*=.84
    V0=V.copy()
    m['verts']=relax(V,A,w,15)
    m['blink']=relax(V0+m['blink'],A,w,15)-m['verts']
    m['verts']=relax(m['verts'],A,.35,2)
    m['blink']=relax(m['blink'],A,.35,2)
# Curve brush in anterior coordinates. Positive bank is to the left of the directed stroke.
class Brush:
    def __init__(self,m):
        self.m=m
        self.full=m['verts']
        self.ix=np.flatnonzero((self.full[:,1]>-47)&(self.full[:,2]<65))
        self.x,self.d,self.z=self.full[self.ix].T
        self.mod=np.zeros((len(self.ix),3))
        self.stream=np.zeros(len(self.ix))
        self.guard=np.ones(len(self.ix))
        t,k,_=m['feat'][self.ix].T
        self.k=k
        self.zones=t
        self.guard*=np.where(abs(t)==1,ramp(k,2.65,5.65),np.where(abs(t)==2,ramp(k,.9,3.44),1))
        self.guard*=ramp(self.d,-47,-24)*ramp(self.z,65,50)*ramp(self.z,-139,-112)
        self.guard*=1-.98*ga(abs(self.x),8,11)*ga(self.z,-42,10)*ramp(self.d,5,13)
        self.rand=np.random.default_rng(164326)
        self.noise=self.rand.random(350)*67
        self.i=0
        self.N=normals(m)[self.ix]
    def bank(self,x,z,side,curve,h,w,off=0,tip=(.2,.23),irreg=.06,sharp=0):
        pts=np.array(curve)
        chords=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        L=chords[-1]
        cs=CubicSpline(chords,pts,bc_type='natural')
        t=np.linspace(0,L,max(7,int(L/.18)+1))
        path=cs(t)
        pp=np.atleast_1d(h)
        ww=np.atleast_1d(w)
        o=np.atleast_1d(off)
        pad=max(1,ww.max()*2.65+max(abs(o)))
        low=path.min(axis=0)-pad; high=path.max(axis=0)+pad
        ids=np.flatnonzero((x>low[0])&(x<high[0])&(z>low[1])&(z<high[1])&(self.guard>0))
        if not len(ids):return
        q=np.c_[x[ids],z[ids]]
        ids0=cKDTree(path).query(q,k=1)[1]
        p=t[ids0]
        vv=cs(p,1)
        p=p+(vv*(q-path[ids0])).sum(axis=1)/np.maximum(1.e-8,(vv**2).sum(axis=1))
        r=clip(p/L,0,1)
        F=cs(r*L)
        tangent=unit(cs(r*L,1))
        b=(q[:,1]-F[:,1])*tangent[:,0]-(q[:,0]-F[:,0])*tangent[:,1]
        # path waviness decreases at the two ends
        ph=self.noise[self.i%len(self.noise)]
        self.i+=1
        def vari(u):
            return u[0] if len(u)==1 else np.interp(r,np.linspace(0,1,len(u)),u)
        wd=vari(ww)
        b=b-vari(o)+irreg*(.77*sin(p*1.09+ph)+.34*sin(p*2.26-ph)+.52*sin(p*.52+ph*.5))
        d=abs(b/np.maximum(.01,wd))
        falloff=ramp(p,-.65,tip[0]*L)*ramp(p,L+.65,L*(1-tip[1]))
        amp=vari(pp)*falloff*(1+min(irreg,.15)*(.52*sin(.86*p+ph)+.68*sin(.42*p-2*ph)))
        value=amp*((1-sharp)*exp(-d*d)+sharp*exp(-1.1*d))
        self.stream[ids]+=value
    def line(self,curve,h,w,off=0,side=0,tip=(.18,.24),irreg=.077,sharp=.1):
        for s in ([-1,1] if not side else [side]):
            self.bank(s*self.x,self.z,s,curve,h,w,off,tip,irreg,sharp)
    def stamp(self,x,z,w,h,amount,lean=0,side=0):
        xloc=abs(self.x) if not side else self.x*side
        self.stream+=amount*bell(xloc,self.z,x,z,w,h,lean)
    def flush(self,normal=.3,soft=1):
        # The blend preserves the orientation of deep cheeks and high orbital rims.
        d=self.stream*self.guard*ramp(self.N[:,1],-.6,.08)
        self.mod[:,1]+=d*(1-normal)
        self.mod+=self.N*d[:,None]*normal
        self.stream[:]=0.
    def finish(self,A):
        self.flush()
        delta=np.zeros_like(self.full)
        delta[self.ix]=self.mod
        x,d,z=self.full.T
        a=abs(x)
        # Gravity pulls the lower wall out of a uniform ring. Broaden the transition
        # to the infraorbital fat and the buccal pad, retaining the true lower rim.
        atten=1-.23*bell(a,z,34,-18,21,9)-.17*bell(a,z,49,-26,13,22)
        atten-=.31*bell(a,z,9,-101,25,14)+.12*bell(a,z,9,21,17,16)
        atten-=.16*bell(a,z,42,-51,17,26)+.17*bell(a,z,32,-58,5.67,14,-1.25)
        delta[:,1]*=atten
        self.m['sculpt']=relax(delta,A,.62,3)
        self.m['verts']+=self.m['sculpt']
def volumes(B):
    x,d,z=B.x,B.d,B.z
    a=abs(x); s=np.sign(x)
    # Tempora and orbital margins. Fat pads under an angular corrugator.
    P,L=B.stamp,B.line
    P(56,12,10,24,-1.55,.23)
    P(49,-18,8.7,12,1.36,.45)
    P(44,-29,17,16,1.39,-.29)
    P(49,-48,9.6,16,-2.89,.48)
    P(57,-53,8.5,15,-1.58,.28)
    P(18,-17,6.2,9.9,-.55)
    P(21,-24,8.2,9.6,.58)
    P(35,-24,13,9,-.67,-.24)
    P(32,-45,9,22,1.87,-.84,side=-1)
    P(32,-45,9,22,1.32,-.84,side=1)
    P(37.5,-63,6.8,17,1.55,-.74)
    P(43,-78,8.3,16,2.8,-.4)
    P(39,-92,9,14,3.08,.38)
    P(26,-98,8,12,-2.03,-.27)
    P(30,-104,11,8,1.72,.16)
    P(13,-105,10,6.9,1.16,-.05)
    P(1.8,-101,3.1,5.2,-.4)
    P(17,-80,11,9,1.24,.32)
    P(9,-85,8.6,7.4,-.78,-.23)
    P(0,-92,11.7,7,.89,.11)
    P(50,-88,7,12,-2.65,.51)
    P(27,-71,5.5,5.3,-1.35,-.25)
    P(27,-60,5.6,5.2,-.67)
    P(0,-61,14,11,.57)
    L([(17,-44),(24,-54),(27,-59),(30,-65),(29,-73),(25,-82)],.92,4.78,-1.5,tip=(.36,.34),irreg=.04)
    # glabellar block and coiling brow bulges
    P(10,18,6.6,8.6,2.83,.16)
    P(16,16,7.4,6.3,1.57,.27)
    P(9,16,5.7,10,.71,.05,side=-1)
    P(3.2,23,4.1,10,-.7,.18)
    P(23,24,9.3,8.79,1.27,.06)
    P(34,19,10.74,5.7,1.67,.19)
    P(26.4,9.39,12.3,5.7,-1.07,.16)
    P(17,4.65,7.47,6.7,-1.46,.6)
    P(44,11.4,7.6,5.6,1.41,-.63)
    P(34,6.3,10.85,4.3,1.23,-.14)
    P(41,3.4,6.74,6.53,1.34,-.37)
    P(31,29.74,17.78,3.75,-.67,.27)
    P(28,36,19.41,5.6,.59,.11)
    P(17,42,21.86,4.25,.51,.05)
    # the angular arch over each eye
    L([(5.5,12),(11,14.46),(18,15.2),(26,17.95),(34,21.2),(40,22.06),(46,19),(51,13)],1.22,3.43,-.54,irreg=.12)
    B.flush(.3)
    # subtle bilateral shifts of mass. Arc on the overhanging hood.
    eye=np.where(abs(B.zones)==1,ramp(B.k,.41,4),1)
    B.mod[:,2]+=(-1.1*bell(x,z,36,7,12,4)-.67*bell(x,z,-40,5,9,4)+
       1.07*bell(x,z,-34,19,11,7)+1.11*bell(x,z,14,15,8,10))*eye
    B.mod[:,2]-=1.32*bell(a,z,38,-82,9,15)
    B.mod[:,2]+=.74*bell(x,z,-30,-72,15,11)-.48*bell(x,z,30,-72,14,13)
    B.mod[:,0]-=.93*bell(a,z,0,-69,39,22)+.36*bell(x,z,2,-86,16,17)
    # suborbital fat compartments, not concentric sockets.
    for s,curve in [(-1,[(19,-6.5),(23,-11),(28,-13.81),(34,-15.5),(39,-16.56),(46,-17.4),(52,-20)]),
                    (1,[(19,-8),(22,-11),(26,-14.48),(31,-16.59),(37,-18.15),(44,-19.76),(50,-19.65)])]:
        L(curve,[.2,2.48,3.09,2.14,.6], [2.8,4.17,5.56,3.63,2.2],side=s,irreg=.08)
        L(curve,[.18,.72,1.33,1.09,.2],[1,1.83,2.93,2.81,1.71],off=[-1,-.3,-.24,0],side=s,irreg=.11)
    P(28,-10,10.6,3.69,.93,-.3)
    P(44,-10,7,4.7,.94,.39)
    P(16,-9,4.4,5.3,-1.1,.14)
    P(39,-18,4.71,2.98,.71,.18,side=-1)
    P(24,-14,4.1,3.62,.89,-.4,side=1)
    P(52,-10,4.79,8.8,-.98,-.52)
    B.flush(.25)


def primary(B):
    L=B.line
    # malar fold and palpebromalar groove. Draw along gravity, never as a row of tori.
    for s,path0,path1,path2 in [
     (-1,[(12.77,-4.92),(16.12,-8.1),(18.61,-13.68),(22.94,-17.39),(30.71,-19.47),(37.47,-20.83),(44,-20.64),(49.19,-22.43),(53,-26)],
         [(17.38,-8.69),(20.1,-8.47),(23.74,-9.28),(30.49,-11.95),(37.14,-12.6),(42.04,-11.49),(47.53,-7.9)],
         [(19.85,-10.2),(23.86,-11.44),(29.24,-14.37),(38.65,-14.86),(46.82,-16.49),(51.6,-20.48),(55.69,-27.66),(56.1,-34.04)]),
     (1,[(12.6,-5),(16.55,-8.51),(19.88,-13.41),(23.87,-17.45),(30.2,-21),(37.05,-22.67),(43.42,-23.19),(46.13,-22.51),(48.53,-24.66)],
         [(18.75,-9.95),(22.83,-8.97),(28.1,-9.51),(33.57,-10.27),(38.52,-10.05),(42.87,-6.91),(45.93,-3.88)],
         [(20.81,-13.49),(23.37,-10.87),(26.07,-11.5),(30.27,-13.84),(37.55,-16.45),(42.68,-18.11),(45.41,-19.97),(48,-26)])]:
        L(path0,[.1,-1.21,-1.91,-1.44,-.73,-.21],[1.3,.89,1,1.22,1.56],side=s,tip=(.139,.25),irreg=.095)
        L(path0,[.1,-.58,-.66,-.28,-.16],[.45,.46,.51,.45],side=s,tip=(.19,.27),irreg=.087,sharp=.12)
        L(path0,[.13,.58,.77,.51,.25],[1.53,1.55,2.18,1.86,1.45],off=1.89,side=s,irreg=.1)
        L(path0,[.1,-.29,-.69,-.15,.07],3.56,off=-1.26,side=s,irreg=.03)
        L(path1,[-.3,-.7,-1.03,-.73,-.2],[.68,.73,.78,.68,.59],side=s,irreg=.13)
        L(path1,[.07,.73,.84,.56,.18],1.14,off=1.18,side=s,irreg=.13)
        L(path1,-.28,.39,side=s,irreg=.13)
        L(path2,[-.4,-1.13,-.87,-.66,-.19],[.67,.56,.91,.67,.58],side=s,irreg=.1,sharp=.2)
        L(path2,[.25,.94,.45,.49,.08],[.85,1.2,1.05,1.41,1.07],off=1.26,side=s,irreg=.128)
    B.flush(.22)
    # Run from nostril to the mouth, then split at the marionette fold.
    for s,path in [
      (-1,[(13,-19),(17.8,-23.9),(20.73,-29.41),(21.43,-34.14),(23.29,-40.71),(27.04,-48.67),(30.64,-54.19),(33.17,-58.93),(36.34,-63.03),(36.64,-66.32),(35.14,-70.26),(34.71,-79.47),(35.56,-87.51),(37.27,-93.47),(41,-98.34)]),
      (1,[(13,-19.51),(17.57,-23.74),(20.73,-28.59),(22.42,-34.58),(23.74,-39.49),(26.64,-45.74),(30.07,-52.63),(33.42,-61.46),(34.71,-66.34),(34.74,-71.56),(33.74,-76.61),(34.78,-84),(36.13,-90.89),(39.11,-95.81),(41.04,-97.41)])]:
        L(path,[-.55,-1.39,-1.86,-1.2,-1.71,-1.83,-1.21,-1.15,-.24],
          [1.77,1.62,2.46,1.66,1.6,1.75,2.04,2.2],side=s,tip=(.1,.16),irreg=.112)
        L(path,[-.37,-.89,-.66,-.91,-1.17,-.74,-.29],[.61,.76,.57,.73,.6,.83],side=s,irreg=.097,sharp=.26,tip=(.12,.16))
        L(path,[.4,1.86,2.16,1.74,1.18,1.05,.5],[2.82,3.95,4.82,3.61,4.33,3.56,2.78],off=[1.71,3.43,3.72,2.33,2.78,3.97,4.14],side=s,tip=(.17,.27))
        L(path,[.2,.78,.61,.76,.35,.15],[1.3,1.4,1.47,1.63,1.85],off=[1,1.46,1.52,1.32,2.07],side=s,irreg=.105)
        L(path,[.3,.4,1.22,1.39,.58],[2.1,2.73,3.12,3.47,4.29],off=-3.49,side=s)
    # angular cheek drapery
    L([(41,-12),(47,-17),(51,-24),(51.62,-33),(49.9,-44),(47.1,-55),(44.7,-68),(43.84,-80)],[-.29,-1.21,-1.54,-1.71,-1,-.34],[1.4,1.21,1.69,2.01,1.46],side=1)
    L([(42.74,-15),(50,-20.5),(54,-28),(54.95,-36.68),(53.27,-45.48),(48.25,-57)],[-.48,-.85,-1.1,-.34],[1.5,1.2,1.06,.92],side=1)
    L([(40,-18),(49,-22.62),(52.37,-30.47),(55.14,-38.27),(55.08,-49.79),(53.6,-58.45),(50.08,-67.32)],[-.17,-1.24,-1.53,-1.13,-.36],[.8,1.28,1.05,1.83,2.28],side=-1)
    L([(38,-19),(46,-21.27),(49.39,-27.18),(51.19,-34),(52.13,-44.16),(50.09,-52.83)],[-.31,-1.14,-1.21,-.65,-.17],1.12,side=-1)
    L([(27,-50.97),(33.43,-54.82),(40.64,-60.53),(42.63,-65.8),(43.83,-69.64)],[-.34,-.91,-.67,-.27],.76,side=-1)
    L([(32,-58.9),(38.82,-64.94),(39.66,-71),(38.95,-76)],[-.16,-.74,-.66,-.38],.9,side=1)
    B.flush(.46)
    # The two vertical corrugator furrows, asymmetric V's in frontalis
    for s,path in [(-1,[(3.88,8.5),(5.6,13.75),(5.81,18.13),(6.11,24.07),(6.18,29.2),(7.46,31.36),(11,34.17),(15,35.08)]),
                   (1,[(8,9.66),(5.49,13.68),(5.12,17.53),(4.89,22.48),(4.96,26.76),(6.45,29.17),(9.69,32.85)])]:
        L(path,[-.81,-1.52,-2.26,-1.55,-.67,-.13],[.83,1.07,1.12,1.04,.94,.69],side=s,tip=(.17,.29))
        L(path,-.86,.46,side=s,sharp=.22,irreg=.07)
        L(path,[.26,.9,1.16,.53,.14],1.69,-1.88,side=s)
        L(path,.64,1.45,1.68,side=s)
    L([(-49,28),(-38,32),(-28.5,34),(-18,34.94),(-10,34.75),(-5.3,33.44),(0,31.71),(4.67,32.38),(12.71,35.21),(25,36.63),(35.4,37.17),(48.77,36.22)],[-.4,-1.12,-1.31,-1.32,-.87,-.27],[.62,.88,.87,.91,.67],side=1,irreg=.162)
    L([(-50,37),(-42,39.04),(-29,42.2),(-15,43.85),(-8,42.49),(-3,40.67),(.29,40.42),(6.46,42.48),(14,44.08),(31,45.07),(49,41.14)],[-.2,-.92,-1.13,-.86,-.33],.93,side=1,irreg=.119)
    L([(-49,34),(-33,38),(-11,39),(0,36.6),(14,39.76),(32,41.48),(49,39.61)],.84,2.94,side=1)
    L([(-12,3.4),(-6,3.2),(-1.4,4.12),(3.71,3.76),(9,3.17)],-.55,.73,side=1,irreg=.069)
    B.flush(.23)
def resolve(m,A):
    F=m['quads']
    p=m['verts'].copy()
    for it in range(20):
        q=p[F]
        r=np.cross(q[:,3]-q[:,0],q[:,1]-q[:,0])
        s=np.cross(q[:,1]-q[:,2],q[:,3]-q[:,2])
        mask=np.einsum('ij,ij->i',unit(r),unit(s))<.035
        if not np.any(mask):break
        hot=np.zeros(len(p));hot[F[mask].ravel()]=1
        hot=np.maximum(hot,A@hot)
        p=relax(p,A,.65*hot,3)
    print('Prevented twisted quads in',it+1,'passes;',mask.sum(),'under threshold.')
    m['verts']=p
def lid_closure(m):
    # Redistribute the inner tarsal grid once the hood opens out. Releasing
    # compression through these rings keeps a finite strip width in the fold.
    P=m['verts']+m['blink']
    f,k,t=m['feat'].T
    for s in (-1,1):
        zone=np.where((f==1)&(P[:,0]*s>0)&(k>=.62)&(k<=7.24))[0]
        levels=np.unique(k[zone])
        ring=np.stack([zone[k[zone]==q] for q in levels])
        assert np.max(abs(np.diff(t[ring],axis=0)))<.001
        knots=np.array([.63,1.18,1.8,3.7,4.8,5.6,6.4,7.2])
        sel=np.argmin(abs(knots[:,None]-levels[None,:]),axis=1)
        relaxed=CubicSpline(levels[sel],P[ring[sel]],axis=0,bc_type='natural')(levels)
        weight=ramp(levels,1.25,2.19)*ramp(levels,5.51,4.03)
        weight=weight[:,None]*ramp(t[ring],19.34,24.8)*ramp(t[ring],44.75,40.3)
        P[ring]=mix(P[ring],relaxed,weight[:,:,None])
    m['blink']=P-m['verts']

def generate():
    m=mesh()
    A=neighbours(m)
    polish(m,A)
    from nape import cervical
    cervical(m,A)
    B=Brush(m)
    volumes(B)
    primary(B)
    from furrows import relief,irregularities
    relief(B)
    irregularities(B)
    from refinements import mass
    mass(B)
    B.finish(A)
    from furrows import finish_planes
    finish_planes(m)
    if os.getenv('MEASURE','1')=='1':
        from measure import observed
        delta=observed(m)
        # Retain broad anatomy even in very glancing portions of the projection.
        delta=relax(delta,A,.39,2)
        photometric=float(os.getenv('RELIGHT','.54'))
        if photometric:
            from relight import refine
            paired=refine(m,A,photometric)
            delta=delta*(1-min(1.,photometric)*.48)+paired
        m['verts']+=delta
        m['measured_offset']=delta
    if os.getenv('CACHE_PORTRAIT')=='1':
        save(m,WORK/'first_pass.npz')
    return secondary(m,A)
def secondary(m,A):
    from maturity import apply
    apply(m,A)
    from likeness import shape
    shape(m,A)
    from strain import fair
    fair(m,A)
    resolve(m,A)
    lid_closure(m)
    from atlas import unwrap
    from cartography import corner_uv
    m['atlas']=unwrap(m)[0].astype('float32')
    m['loop_uv']=corner_uv(m).astype('float32')
    return m
if __name__=='__main__':
    t=time.time()
    m=generate()
    print('Sculpt seconds',time.time()-t)
    save(m)
