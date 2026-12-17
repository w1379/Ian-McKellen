"""Procedural facial grooming. All strands originate on the analytic portrait.
They are stored as full 3D curves with barycentric skin attachments.
"""
from anatomy import *
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from threadpoolctl import threadpool_limits
import cv2
class Roots:
    def __init__(self,model):
        self.m=model
        F=model['quads']
        self.P=model['verts'].astype('float64')
        self.N=normals(model).astype('float64')
        x,d,z=self.P.T
        front=(d>-53)&(z>-131)&(z<56)
        f=F[front[F[:,0]]]
        tri=np.vstack([f[:,[0,1,2]],f[:,[0,2,3]]])
        good=(self.N[tri,1].mean(1)>-.11)
        self.T=tri[good]
        self.xy=self.P[:,[0,2]]
        self.tree=cKDTree(self.xy[self.T].mean(axis=1))
        self.raw=cKDTree(self.P)
        # A continuous outer envelope keeps long hairs above jaw and cheek
        # volumes. Never sample this chart for the trajectory of an eyelash.
        self.dens=6.
        points=np.where(front&(self.N[:,1]>.042))[0]
        self.make_envelope(points)
    def make_envelope(self,points):
        from scipy.ndimage import maximum_filter,distance_transform_edt
        depth=np.full((1100,940),-90.,'float32')
        x,d,z=self.P[points].T
        ix=np.rint((x+78)*self.dens).astype(int).clip(0,939)
        iy=np.rint((z+130)*self.dens).astype(int).clip(0,1099)
        np.maximum.at(depth,(iy,ix),d)
        depth=maximum_filter(depth,size=3)
        ind=distance_transform_edt(depth<-80,return_distances=False,return_indices=True)
        depth=depth[tuple(ind)]
        self.envelope=gaussian_filter(depth,1.9)
    def depth(self,x,z):
        return cv2.remap(self.envelope,((x+78)*self.dens).astype('float32'),((z+130)*self.dens).astype('float32'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    def root(self,x,z):
        rows=[]
        for a,b in zip(np.array_split(x,1+len(x)//4096),np.array_split(z,1+len(z)//4096)):
            q=np.c_[a,b]
            ix=self.tree.query(q,18)[1]
            tri=self.T[ix]
            P=self.xy[tri]
            A=P[:,:,0]
            U=P[:,:,1]-A;V=P[:,:,2]-A;W=q[:,None]-A
            denom=U[:,:,0]*V[:,:,1]-U[:,:,1]*V[:,:,0]
            denom=np.where(abs(denom)>1e-10,denom,1.e-10)
            s=(W[:,:,0]*V[:,:,1]-W[:,:,1]*V[:,:,0])/denom
            t=(U[:,:,0]*W[:,:,1]-U[:,:,1]*W[:,:,0])/denom
            bary=v3(1-s-t,s,t)
            score=self.P[tri,1].mean(2)+1.e4*np.minimum(bary.min(axis=2),0)
            ij=np.arange(len(q)),np.argmax(score,axis=1)
            T=tri[ij]
            B=clip(bary[ij],0,1);B/=B.sum(axis=1,keepdims=True)
            Q=(self.P[T]*B[:,:,None]).sum(1)
            N=unit((self.N[T]*B[:,:,None]).sum(1))
            rows.append((Q,N,T,B))
        return tuple(np.concatenate(v,axis=0) for v in zip(*rows))
    def margin(self,side,zone,t,k):
        # Interpolate the contour in original rim angle, including drooping outer corners.
        f,ring,where=self.m['feat'].T
        match=(f==zone)&(self.P[:,0]*side>0)
        valid=np.unique(ring[match])
        r=valid[np.argmin(abs(valid-k))]
        a=np.where(match&(ring==r))[0]
        a=a[np.argsort(where[a])]
        idx=np.interp(t,where[a],np.arange(len(a)))
        i0=clip(np.floor(idx).astype(int),0,len(a)-2)
        delta=idx-i0
        T=np.stack([a[i0],a[i0+1],a[i0]],axis=1)
        B=v3(1.-delta,delta,np.zeros(len(t)))
        return (self.P[T]*B[:,:,None]).sum(1),unit((self.N[T]*B[:,:,None]).sum(1)),T,B

def jitter(r,n,ks=6):
    return r.normal(0.,1.,(n,ks))
def radii(rad,t,base=.82,end=.095,power=1.51):
    return rad[:,None]*(1.-(1.-end)*t**power)*(base+(1-base)*ramp(t,0,.21))
def bank(name,hair,Q,T,B,rad,shade,normal,amount=1.):
    return dict(key=name,curve=hair,base=Q,tri=T,weight=B,radius=rad,shade=shade,
                orient=normal,conform=np.broadcast_to(amount,len(Q)).copy())
def stratified(r,n):
    return (r.permutation(n)+r.random(n))/n
def ribbon(r,t,phase,waves,amp):
    return amp[:,None]*np.sin(phase[:,None]+t*(waves[:,None]*2*pi))*ramp(t,0,.52)


def brow_line(a,side):
    dx=interp(a,[0,11,14,17,20,24,27,31,35,39,42,45,49,53,60],
              [14.6,14.6,14.57,14.47,14.62,15.46,16.6,17.57,18.55,18.79,18.29,16.85,14.43,11.06,6.26])
    return dx+side*(-.74*ga(a,29,8.4)+.64*ga(a,16,5.)+.43*ga(a,41,6))+.13*sin(a*.69+side)
def eyebrow(surf,side,r):
    # White angular shock above the orbicularis, thinning in small gaps.
    n=414 if side==-1 else 472
    t=np.linspace(0,1,15)[None,:]
    a=12.14+36.55*r.beta(1.86,1.65,n)
    tuft=r.integers(0,147,n)
    tuftdata=r.normal(size=(147,4))
    sparse=stratified(r,n)
    secondary=(sparse<.29)
    fly=(sparse>.911)
    a=.69*a+.31*(14.77+32.21*r.random(147)[tuft])
    a+=1.11*sin(a*1.35+side)*.4
    w=1.36+.58*ga(a,40.56,6.2)+.35*ga(a,21.11,4.33)
    bias=r.normal(0.,1.,n)*.898+.51*tuftdata[tuft,0]
    z=brow_line(a,side)+clip(bias,-2.5,2.7)*w
    z+=np.where(secondary,r.normal(0,.69,n),0.)
    Q,N,T,B=surf.root(a*side,z)
    # A few crossing, longer silver tips catch a thin edge of light.
    bend=r.normal(0,1,n)
    amp=clip(r.lognormal(-.16,.54,n),.21,1.99)*(.54+.54*ga(a,40,8))
    growth=clip(r.normal(7.9,2.87,n),2.53,15.11)*(1.+.171*ga(a,23,7))
    growth*=np.where(secondary,.57,np.where(fly,1.57,1.))
    push=(1.12-.6*ga(a,14.,6.28)-.16*ga(a,40,7))
    # Fans on the medial edge meet the outward comb of the descending tips.
    da=push*growth+np.where(fly,r.normal(0,3.58,n),r.normal(0,.77,n))
    da*=.75+.23*ga(a,26.4,13.8)
    da=np.minimum(da,(55.6-a)*1.04)
    fall=1.6*ga(a,17.84,6.71)-.53*ga(a,34.6,7.68)+.95*ga(a,42.61,6.53)*side
    dz=fall+(.97*tuftdata[tuft,2]+r.normal(0,1.72,n))*(.76+.9*fly)-.71*bias*w
    initial=1.42*ga(a,17.4,6.73)+.45*ga(a,31.97,9.91)
    arch=(initial+1.03*bend-.23*bias*w)*(.79+.38*fly)
    p0=r.random(n)*pi*2
    p1=r.random(n)*pi*2
    wind=sin(pi*t)*r.normal(0,.53,n)[:,None]
    wave=ribbon(r,t,p0,r.uniform(.66,1.64,n),amp*.624)
    wave+=ribbon(r,t,p1,r.uniform(1.53,2.95,n),amp*.169)
    angle=r.normal(.06,.49,n)
    X=a[:,None]+da[:,None]*(.88*t+.12*t*t)+wind+wave*sin(angle[:,None])
    Z=z[:,None]+dz[:,None]*t+arch[:,None]*sin(pi*t)
    Z+=.79*(brow_line(X,side)-brow_line(a,side)[:,None])+wave*cos(angle[:,None])
    # Angle away from the skin at the root. A curved envelope combats burial
    # in the glabella while leaving the wiry distal end clear of the face.
    X*=side
    s0=Q[:,1:2]
    tip_height=clip(r.lognormal(.69,.66,n),.42,6.8)
    lift=clip(r.normal(2.21,.78,n),.59,4.15)
    scale=(1-.46*secondary+.33*fly)
    depth=s0+scale[:,None]*(lift[:,None]*sin(pi*t*.91)+tip_height[:,None]*t)+.49*wind
    depth-=da[:,None]*(.28+.38*ramp(a,31,44))[:,None]*t
    depth+=ribbon(r,t,p1,r.uniform(.3,1.31,n),amp*.43)
    skin=surf.depth(X,Z)
    depth=smax(depth,skin+(.15+.38*amp[:,None])*ramp(t,0,.32),.45)
    depth=mix(s0,depth,ramp(t,0,.21))
    X=mix(Q[:,0:1],X,ramp(t,-.12,.16));Z=mix(Q[:,2:3],Z,ramp(t,-.12,.16))
    # Forest of tapered shafts, with a sparse edge of translucent hairs.
    rad=clip(r.normal(.054,.014,n),.019,.081)*np.where(secondary,.58,np.where(fly,1.15,1))
    shade=clip(r.normal(.694,.213,n)-.414*(r.random(n)<.27)+.081*fly,.04,.995)
    hair=v3(X,depth,Z)-N[:,None,:]*.123*(1-ramp(t,.0,.148))[:,:,None]
    R=radii(rad,t,.81,.061,1.67)
    return bank('Brow.'+('L' if side>0 else 'R'),hair,Q,T,B,R,shade,N,.51)
def save(all_,dest):
    n=sum(len(k['tri']) for k in all_)
    count=sum(k['radius'].size for k in all_)
    print('Fibres',n,'control points',count)
    data={}
    for bag in all_:
        z=bag['key']
        for k,v in bag.items():
            if k=='key':continue
            data[z+'/'+k]=np.asarray(v,dtype='int32' if k=='tri' else 'float32')
    np.savez(WORK/(dest+'.npz'),**data)
def generate(sets,dest):
    model=np.load(WORK/'face.npz')
    surf=Roots(model)
    data=[]
    if 'brow' in sets:
        for s in (-1,1):data.append(eyebrow(surf,s,np.random.default_rng(1783489+387*s)))
    if 'brow' in sets:
        for s in (-1,1):data.append(shocks(surf,s,np.random.default_rng(96731+8*s)))
    if 'brow' in sets:
        from whiskers import roots,highlights
        for s in (-1,1):data.extend([roots(surf,s),highlights(surf,s)])
    if 'lash' in sets:
        for side in (-1,1):
            for zone in (-1,1):
                data.append(lashes(surf,side,zone,np.random.default_rng(192006+423*side+zone)))
    if 'beard' in sets:
        from whiskers import make
        data.extend(make(surf))
    if 'fleecy' in sets:
        for quadrant in ['Moustache','Chin','Flank','Patch']:
            data.append(beard(surf,quadrant))
    if 'fuzz' in sets:data.extend(down(surf))
    if 'nape' in sets:
        from locks import under_rim
        data.extend(under_rim(surf))
    save(data,dest)



def shocks(surf,s,r):
    # The long silver hairs arch *across* the shorter, darker brow.
    lines=[
    [(16,13.71),(18,13.4),(21,13.3),(25.93,16.27),(31.8,16.46)],
    [(17.94,13.4),(21.4,12.35),(24.9,13.22),(29.6,15.91),(32.84,16.74)],
    [(20.9,15.46),(24.74,14.19),(28.63,15.67),(33.86,19.26),(36.57,20.)],
    [(23.68,15.02),(29.65,14.22),(33.44,17.03),(38.12,18.91),(42.41,19.08)],
    [(24.1,16.49),(28.91,18.81),(34.08,19.39),(38.,18.56),(42.5,19.25)],
    [(29.5,16.58),(33.68,20.77),(37.62,21.21),(42.03,19.64),(45.92,18.89)],
    [(32.92,18.03),(35.21,15.61),(40.19,15.75),(44.52,17.04),(47.78,20.12)],
    [(29.01,17.18),(33.65,16.04),(37.04,16.76),(40.24,18.63),(45.84,18.33)],
    [(33.57,17.27),(39.24,14.94),(44.48,16.33),(47.7,18.27),(49.11,20.07)],
    [(34.06,19.14),(40.28,22.67),(45.17,20.53),(48.71,18.23),(50.82,16.4)],
    [(36.31,19.28),(42.5,20.76),(47.17,17.21),(49.06,12.21),(49.81,10.4)],
    [(33.86,18.56),(38.61,15.34),(44.46,14.21),(48.61,15.61),(51.34,16.32)],
    [(38.46,18.12),(43.69,17.03),(47.71,13.19),(49.67,10.39),(52.07,9.41)]]
    if s<0:lines+=[[(34.71,18.2),(39.76,15.11),(44.21,13.03),(48.96,13.07),(52.89,15.5)]]
    else:lines+=[[(28.3,16.86),(31.19,15.19),(36.02,16.15),(40.87,19.37),(47.96,20.98)]]
    t=np.linspace(0.,1.,18)[None,:]
    pts=np.array(lines,float)
    pts[:,:,1]+=s*.83-1.21+1.18*r.normal(size=(len(pts),1))
    b=np.repeat(np.arange(len(lines)),r.integers(3,11,len(lines)))
    n=len(b)
    xy=CubicSpline(np.linspace(0,1,5),pts[b],axis=1)(t.ravel())
    X,Z=xy.transpose(2,0,1)
    X+=r.normal(0,.94,n)[:,None]+t*r.normal(0,1.92,n)[:,None]
    Z+=r.normal(0,.63,n)[:,None]+t*r.normal(0,1.11,n)[:,None]
    Z+=ribbon(r,t,r.random(n)*pi*2,r.uniform(1,2.23,n),r.uniform(.17,.82,n))
    X*=s
    Q,N,T,B=surf.root(X[:,0],Z[:,0])
    face=surf.depth(X,Z)
    stay=Q[:,1:2]+r.uniform(1.95,5.64,n)[:,None]*sin(pi*t*.72)
    stay+=ribbon(r,t,r.random(n)*pi*2,r.uniform(.41,1.33,n),r.uniform(.51,1.31,n))
    stay-=.26*(abs(X)-abs(Q[:,0:1]))
    D=smax(stay,face+r.uniform(.8,3.41,n)[:,None],.64)
    D=mix(Q[:,1:2],D,ramp(t,0,.17))
    hair=v3(X,D,Z)-N[:,None,:]*.116*(1-ramp(t,.0,.119))[:,:,None]
    rad=r.uniform(.042,.075,n)
    return bank('Brow.Crests.'+('L' if s>0 else 'R'),hair,Q,T,B,radii(rad,t,.89,.068,2.06),r.uniform(.757,.997,n),N,.69)
def lashes(surf,s,zone,r):
    upper=zone>0
    t=np.linspace(0,1,9)[None,:]
    n=139 if upper else 62
    u=stratified(r,n)
    a=21.87+(21.82 if upper else 21.04)*u
    a+=.307*np.sin(a*1.77+s)+.144*np.sin(a*2.46-s)
    k=.4 if upper else .9
    Q,N,T,B=surf.margin(s,zone,a,k)
    # A double row of irregular tufts with pigmentation at the grey line.
    rand=r.random(n)
    h=ga(a,35.76,8.14)
    length=(3.87+3.49*h if upper else 1.49+1.51*h)*clip(r.normal(1,.24,n),.51,1.51)
    length*=.77+.23*ga(a,31,13.)
    band=.16*sin(a*1.31+1.74*s)+.119*sin(a*2.56)+.116*sin(a*4.86-.37*s)
    turn=clip((a-29.9)*.062+.14+band+r.normal(0,.11,n),-.5,.85)
    lift=clip(r.normal(-.31 if upper else -.54,.153 if upper else .25,n)+.16*sin(a*.94+.69*s)+.084*cos(a*3.18),-.77,.42)
    curl=clip(r.normal(.56 if upper else .27,.137,n),.04,.92)
    X=Q[:,0:1]+s*(turn*length)[:,None]*t+.091*s*sin(t*pi)*r.normal(size=(n,1))
    Z=Q[:,2:3]+length[:,None]*(lift[:,None]*t-curl[:,None]*t*(1.-t**1.4)*(.55 if upper else .8))
    Z+=(rand[:,None]-.5)*(.14+.34*ramp(t,.05,.46))
    Z+=.083*sin(pi*t)*r.normal(size=(n,1))
    D=Q[:,1:2]+(length*sqrt(clip(1.-.71*turn**2,.39,1)))[:,None]*t*(1.09-.22*t)
    D+=.065*sin(pi*t)*r.normal(size=(n,1))-.152*(1-ramp(t,0,.19))
    hair=v3(X,D,Z)
    rad=clip(r.normal(.045 if upper else .03,.0077,n),.016,.059)
    shade=clip(r.normal(.47 if upper else .565,.25,n)+(r.random(n)<.14)*.32,.08,.99)
    name='Lash.'+('Upper' if upper else 'Lower')+('.L' if s>0 else '.R')
    return bank(name,hair,Q,T,B,radii(rad,t,.91,.032,1.52),shade,N,.11)



def beard(surf,part):
    # From philtrum to commissures and mentum. A guide sets each clump's
    # initial tangent; the individual roots diverge into wiry, slack coils.
    pars={'Moustache':(2148,776233,21),'Chin':(2488,835483,17),
          'Flank':(1621,144209,15),'Patch':(894,197400,17)}
    n,seed,segments=pars[part]
    r=np.random.default_rng(seed);t=np.linspace(0,1,segments)[None,:]
    nclump=n//6
    cluster=np.arange(n)%nclump
    side=np.where(r.random(nclump)<.5,-1.,1.)[cluster]
    film=r.normal(0,1,nclump)[cluster]
    bristle=stratified(r,n)<.25
    fly=r.random(n)<.086
    thickness=np.where(bristle,.64,np.where(fly,1.07,1.))
    def mixed():
        return .92*r.random(nclump)[cluster]+.08*r.random(n)
    def normal():
        return .71*r.normal(0,1,nclump)[cluster]+.71*r.normal(0,1,n)
    def roughly(base):
        return base+1.07*r.normal(size=n)
    if part=='Moustache':
        a=roughly(28.7*mixed())
        x=a*side-.42
        a=abs(x)
        top=-48.31-1.37*ga(a,1.74,4.9)-.96*ga(a,5,12)-16.27*ramp(a,12.74,31.05)
        floor=-64.04-1.46*ga(a,0,4.6)-4.65*ramp(a,16.87,28.47)
        z=mix(top,floor,clip(mixed()+.069*normal(),.01,1.))
        # Keep a slight parting in the philtrum.
        x+=.52*np.tanh(x*1.31)*ramp(z,-61,-49.16)
        dx=side*(.344+.21*ga(a,6.8,4.14)-.31*ga(a,24.54,4.4))
        dx+=.248*normal()+.17*sin(1.03*x)+.083*ga(x,-11,5.3)
        allow=z-stomion(x)-1.13-.97*ga(a,4.64,6.21)+2.16*ramp(a,17,27)
        length=clip(allow*(.88+.178*normal()),2.08,15.13)
        length*=.94+.19*ga(a,7,5.5)+.046*film
        length=clip(length,1.82,np.maximum(2.,allow+1.13+.74*normal()))
        arc=2.43+.147*length+1.19*ga(a,4.5,4)+.74*ga(a,21.63,4.84)
        bright=.692-.214*ramp(z,-58,-49)+.136*ga(a,16,10.2)
        breadth=.065
        coil=1.32

    elif part=='Chin':
        a=clip(36.97*mixed()+r.normal(0,1.72,n),-.96,38.44)
        x=a*side-.23
        z1=-93.2-2.16*ga(a,11,10.81)+4.36*ramp(a,23,35)+3.12*ga(a,4,4.91)
        z2=-118.52+14.24*ramp(a,13.92,44.68)+9.35*ramp(a,31.18,39.14)
        z=mix(z1,np.minimum(z1-3.07,z2),clip(mixed()+.118*normal(),0,1.))
        dx=side*(.19-.33*ramp(a,16.,37.))+.39*normal()+.17*cos(x*.92)
        length=clip(r.normal(6.39,2.36,n)+.88*film,1.81,11.92)*(1.-.56*ramp(a,20.,36.7))
        arc=r.normal(2.59,.49,n)+1.57*ga(a,10,11.56)
        bright=.754+.066*ga(z,-94.13,7.)
        breadth=.059
        coil=1.34
    elif part=='Patch':
        a=15.65*mixed()+r.normal(0,.87,n)
        x=a*side-.68
        z=-80.34-.86*ga(a,0.,5.1)+.65*ga(a,12,3.34)-9.3*mixed()-1.14*normal()
        z=np.minimum(z,-80.6-.37*ramp(a,15,8))
        dx=.24*side+.34*normal()
        length=clip(6.89+1.71*normal(),2.7,9.73)*(.99-.54*ramp(a,8.,15.))
        arc=r.uniform(1.97,3.78,n)
        bright=.739+.057*ga(a,7.,4.)
        breadth=.058
        coil=1.34
    else:
        z=-54.1-44.8*mixed()+r.normal(0,1.22,n)
        medial=24.74+3.88*ga(z,-72.61,6.26)-4.82*ga(z,-56.39,6.23)
        a=medial+(48.97-medial)*mixed()**2.21+r.normal(0,1.41,n)
        a=np.maximum(medial-.7,np.minimum(a,47.9-8.11*ramp(z,-84,-102)))
        x=a*side-.32
        dx=side*(-.28+.43*ga(z,-63.41,12.49))+.52*normal()
        length=clip(4.67+1.33*normal(),1.28,8.9)
        length*=.43+1.37*ga(a,28.38,5.23)*ga(z,-76.9,13.46)
        arc=1.47+1.36*ga(a,28.3,7.43)
        bright=.686+.12*ga(a,26.1,6.74)
        breadth=.0468
        coil=1.09
    Q,N,T,B=surf.root(x,z)
    # Keep some short, dark roots beneath the bleached hair.
    length*=np.where(bristle,r.uniform(.28,.75,n),np.where(fly,1.28,1.))
    frac=clip(length/8.,.19,1.28)
    phase=6.2832*r.random(nclump)[cluster]+.86*normal()
    phase2=6.2832*r.random(n)
    curl=clip(.54+.31*normal(),.17,1.41)*frac*coil
    waves=clip(.48+.081*length+.21*normal(),.43,1.83)
    bulk=arc*clip(r.normal(1.,.28,n),.48,1.91)*frac**.64
    angle=np.arctan(dx)
    # Curly follicles with unequal amplitudes on each axis.
    xwave=ribbon(r,t,phase,waves,curl)
    dwave=ribbon(r,t,phase+1.49,waves*1.1,curl)
    znoise=ribbon(r,t,phase2,waves*.74,curl*.72)
    bend=ribbon(r,t,phase2,waves*1.8,curl*.32)
    xwave+=bend+ribbon(r,t,phase2*.82,waves*2.1,curl*.19)
    dwave+=ribbon(r,t,phase2+1.2,waves*1.6,curl*.27)
    # Smooth curl away from skin, then pull back under the lip or chin.
    x0,d0,z0=Q.T
    tip=normal()*.19
    outward=clip(N[:,0]*1.07,-.72,.72)
    spread=sin(pi*t*.76)
    X=x0[:,None]+(length*sin(angle))[:,None]*t
    X+=xwave*cos(angle[:,None])+(.74*bulk*outward)[:,None]*spread+(tip*length)[:,None]*t*t
    Z=z0[:,None]-(length*cos(angle))[:,None]*t**1.14
    Z+=xwave*sin(angle[:,None])+.74*znoise+.61*bulk[:,None]*N[:,2:3]*spread
    if part=='Moustache':
        # The longest hairs roll under, leaving small spaces along the lip.
        Z+=r.uniform(.15,1.04,n)[:,None]*ramp(t,.75,1.)
    D=d0[:,None]+bulk[:,None]*sin(pi*t*.796)+dwave
    D+=t*(frac*clip(1.3+.89*normal(),.12,2.87))[:,None]
    D-=.44*outward[:,None]*(X-x0[:,None])
    if part in ('Moustache','Patch','Flank'):
        env=surf.depth(X,Z)
        # Do not project the long, oblique whiskers onto the underside of the nose.
        extra=env+(.23+.62*frac[:,None])*ramp(t,.0,.54)
        extra=np.minimum(extra,d0[:,None]+6.*ramp(t,0,.45))
        D=mix(D,smax(D,extra,.32),ramp(t,.0,.27))
    if part=='Chin':
        D-=1.81*frac[:,None]*ramp(t,.61,1.)*ramp(a,22,11)[:,None]
    hair=v3(X,D,Z)
    # Match the first segment to the normal beneath the tuft.
    hair-=N[:,None,:]*(.13-.42*ramp(t,0,.22))[:,:,None]
    rad=clip(r.normal(breadth,breadth*.223,n),.018,.084)*thickness
    shade=clip(bright+.171*normal()+.099*film-.56*(r.random(n)<.182)-.13*bristle,.018,.999)
    power=1.41 if part=='Flank' else 2.26
    R=radii(rad,t,.84,.089,power)
    cut=r.random(n)<.23
    R[cut]=rad[cut,None]*(.94-.56*t**5)
    return bank('Beard.'+part,hair,Q,T,B,R,shade,N,.47)


def down(surf):
    result=[]
    r=np.random.default_rng(297643)
    m=surf.m
    T=surf.T;V=surf.P;sN=surf.N
    tri=V[T]
    area=.5*np.linalg.norm(np.cross(tri[:,2]-tri[:,0],tri[:,1]-tri[:,0]),axis=1)
    x,d,z=tri.mean(1).T
    a=abs(x)
    f,k,u=m['feat'][T[:,1]].T
    outside=(m['tag'][T].max(1)==0)&(d>-39)&(z>-121)&(z<43)
    outside&=~(((abs(f)==1)&(k<4.85))|((abs(f)==2)&(k<7.26)))
    outside&=~((z<-39.5)&(z>-48.7)&(a<22))
    outside&=sN[T,1].mean(axis=1)>.225
    beardzone=ga(a,1.,32)*ga(z,-59,9.1)+ga(a,11,34.5)*ga(z,-98,16.1)+ga(a,36,7.68)*ga(z,-70,22.1)
    cheek=ga(a,43,14)*ga(z,-41,23)
    side=ga(a,52,9.44)*ga(z,-20,27)
    aa,zz=a,z
    for terminal,count in [(False,16450),(True,3627)]:
        a,z=aa,zz
        density=clip(.5*cheek+side+.26+.19*ga(a,0,16)*ga(z,-18,14),.01,1.1)
        if terminal:
            density=clip(beardzone+.58*ga(a,42,9.61)*ga(z,-54,26.71),0,1.)
            density*=ramp(z,-26,-44)
        else:density*=1-.74*clip(beardzone,0,1.)
        prob=density*area*outside
        ix=r.choice(len(T),count,p=prob/prob.sum())
        tris=T[ix]
        wt=-np.log(clip(r.random((count,3)),1e-6,1))
        wt=wt/wt.sum(1,keepdims=True)
        Q=(V[tris]*wt[:,:,None]).sum(1)
        N=unit((sN[tris]*wt[:,:,None]).sum(1))
        signed=np.sign(Q[:,0])
        a=np.abs(Q[:,0]);z=Q[:,2]
        vec=v3(signed*(.62-.92*ramp(a,15,53))+.43*r.normal(size=count),
               .12*r.normal(size=count),-.76+r.normal(0,.37,count)+.65*ga(z,4,9))
        tang=unit(vec-(vec*N).sum(1)[:,None]*N)
        ortho=np.cross(tang,N)
        if terminal:
            L=clip(r.lognormal(.23,.54,count),.34,3.37)
            R=clip(r.normal(.027,.007,count),.013,.05)
            hue=clip(r.normal(.55,.29,count),.09,.93)
        else:
            L=clip(r.lognormal(-.29,.58,count),.27,3.24)*(.83+.67*ramp(a,36,61))
            R=clip(r.normal(.012,.004,count),.006,.02)
            hue=clip(r.normal(.61,.21,count),.21,1.)
        t=np.linspace(0.,1.,6)[None,:]
        h=clip(r.normal(.53 if terminal else .39,.21,count),.16,.89)[:,None]*(1.46*t-.63*t*t)
        h+=r.normal(.0,.16,count)[:,None]*t**2
        curl=r.normal(0,.13,count)[:,None]*sin(pi*t)
        cur=Q[:,None,:]+(N[:,None,:]*(L[:,None]*h-.039)[:,:,None]+
              tang[:,None,:]*(L[:,None]*t)[:,:,None]+ortho[:,None,:]*(L[:,None]*curl)[:,:,None])
        rr=radii(R,t,.82,.05,1.28)
        result.append(bank('Beard.Shadow' if terminal else 'Fuzz.Cheek',cur,Q,tris,wt,rr,hue,N,.31))
    return result
if __name__=='__main__':
    with threadpool_limits(limits=1):
        generate(sys.argv[1:] or ['brow','lash','beard','fuzz'],'groom')
