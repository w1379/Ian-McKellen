"""Cut of an upper-body portrait costume. Distances in millimetres.
Positive X points towards the actor's left, front lies at negative Y.
Grids are ordered in courses, then wales. The cross product dv x du is out.
"""
import numpy as np
from numpy import cos, sin, pi, exp, sqrt

def vec(x,y,z):
    return np.stack(np.broadcast_arrays(x,y,z), -1)

def unit(a):
    return a / np.maximum(np.linalg.norm(a,axis=-1,keepdims=True), 1.e-9)

def dot(a,b):
    return np.sum(a*b,axis=-1)

def smooth(x,a,b):
    t=np.clip((x-a)/(b-a),0.,1.)
    return t*t*(3.-2.*t)

def ga(x,o,w):
    return exp(-((x-o)/w)**2)

def blend(x,y,t):
    return (1.-t)*x+t*y

def end_interp(path, p):
    """Cubic cardinal spline. The end tangents follow the cut of the cloth."""
    source=np.asarray(path,float)
    r=np.asarray(p,float)
    k=np.clip(np.floor(r).astype(int),0,len(source)-2)
    t=(r-k).reshape((*r.shape,)+(1,)*(source.ndim-1))
    a,b=source[k],source[k+1]
    slope=np.empty_like(source)
    slope[1:-1]=(source[2:]-source[:-2])*.5
    slope[0]=source[1]-source[0]
    slope[-1]=source[-1]-source[-2]
    return (a+t*(slope[k]+t*(3.*(b-a)-2.*slope[k]-slope[k+1]+
                               t*(2.*(a-b)+slope[k]+slope[k+1]))))

def diff(P,axis,loop=False):
    if loop:
        return np.roll(P,-1,axis)-np.roll(P,1,axis)
    return np.gradient(P,axis=axis)

def gauze(p,u,v):
    """Smooth a normal field before rolling thick cloth over a tight return."""
    q=p
    for axis,sigma in ((1,u),(0,v)):
        n=int(np.ceil(2.9*sigma))
        if n:
            offsets=np.arange(-n,n+1,dtype=float)/sigma
            weights=np.exp(-.5*offsets**2)
            a=np.moveaxis(q,axis,0)
            padded=np.concatenate((2.*a[:1]-a[n:0:-1],a,2.*a[-1:]-a[-2:-n-2:-1]),axis=0)
            q=np.moveaxis(sum(w*padded[i:i+len(a)] for i,w in enumerate(weights/weights.sum())),0,axis)
    return q

def normal(P,loop=False,around=False):
    return unit(np.cross(diff(P,0,around),diff(P,1,loop)))

def dist(P,axis=0):
    step=np.diff(P,axis=axis,prepend=np.take(P,[0],axis=axis))
    return np.cumsum(np.linalg.norm(step,axis=-1),axis=axis)

def sample(P,y,x,loop=False):
    """Bilinear sample on the garment's actual grid, including the rear seam."""
    y=np.clip(y,0,len(P)-1.)
    x=np.asarray(x)%P.shape[1] if loop else np.clip(x,0,P.shape[1]-1.)
    i=np.minimum(y.astype(int),len(P)-2)
    j=x.astype(int)
    b=(j+1)%P.shape[1] if loop else np.minimum(j+1,P.shape[1]-1)
    u=(x-j)[...,None]
    return blend(blend(P[i,j],P[i,b],u),blend(P[i+1,j],P[i+1,b],u),(y-i)[...,None])

def pattern(P):
    """Approximate the grain by the width and average fall of the cloth."""
    width=dist(P,1)
    depth=dist(P,0)
    a=width-width[:,width.shape[1]//2:width.shape[1]//2+1]
    b=.33*depth+.67*np.mean(depth,axis=1,keepdims=True)
    return np.stack((a,b),-1)

def clock(n):
    return np.arange(n)*2.*pi/n-pi

# Body cross sections from the neck seam, over the clavicles to below the chest.
# Half breadth, centre, half depth, front/side/rear heights and squareness.
_JACKET=np.array([
    (69.,103.,75.,-184.,-180.,-181.,.018),
    (76.,104.,77.,-189.,-171.8,-176.,.022),
    (91.,107.,83.,-207.,-167.1,-177.,.031),
    (120.,110.,91.,-226.,-170.,-191.,.067),
    (153.,111.,102.,-251.,-179.,-208.,.116),
    (182.,108.,112.,-274.,-188.,-226.,.138),
    (197.,107.,119.,-297.,-199.,-245.,.153),
    (193.,107.,122.,-318.,-227.,-270.,.155),
    (185.,108.,124.,-338.,-262.,-298.,.151),
    (175.,108.,123.,-357.,-304.,-327.,.182),
    (169.,108.,120.,-384.,-354.,-359.,.21),
    (159.,108.,117.,-424.,-415.,-414.,.22),
    (153.,108.,113.,-475.,-475.,-474.,.211),
    (157.,106.,113.,-537.,-537.,-537.,.191),
    (161.,104.,116.,-604.,-604.,-604.,.183),
    (166.,105.,117.,-666.,-666.,-666.,.175),
])
def chest(station,theta):
    width,centre,dep,f,s,b,square=np.moveaxis(end_interp(_JACKET,station),-1,0)
    a=sin(theta)
    c=cos(theta)
    x=width*a*(1.+.39*square*c*c)
    y=centre-dep*c*(1.+square*a*a)
    z=blend(s,np.where(c>0.,f,b),c**2)
    z+=a*4.35*ga(z,-200.,137.)+1.36*a*c
    y+=2.56*a*ga(z,-284.,117.)
    ax=abs(x)
    side=np.tanh(x*.042)
    # Lower the head of the jacket under the stand. The gathered mantle turns
    # back through this space before climbing the shoulder roll.
    z-=ga(station,1.35,1.7)*((8.9+4.14*side)*smooth(ax,29.,67.)+2.62*smooth(c,-.34,-.85))
    # The top closure of the doublet lies below the separate melton light trap.
    z=blend(-197.4,z,smooth(station,0.,1.16))
    # The chest is supported by soft canvas over the ribs. Give the cloth a
    # little ease at centre front, and let the two halves fall independently.
    sternum=ga(x,-.7,21.)*ga(z,-289.,87.)
    fullness=ga(ax,82.+.09*(z+280.),67.)*ga(z,-289.+5.*side,61.)
    collarbone=ga(z,-222.+.303*ax+side*4.1,14.7)*ga(ax,82.,53.)
    body=9.14*fullness-4.77*sternum+3.53*collarbone
    body+=ga(z,-227.,61.)*(6.82+1.47*side)*smooth(c,.15,.97)
    body-=5.3*ga(ax,127.,27.)*ga(z,-237.,27.)
    body-=5.86*ga(x,15.,21.)*ga(z,-198.,27.)
    # Folds of tension toward the armholes, and the softer transverse folds
    # immediately below the breast. Compression follows the seam diagonals.
    def crease(axis,level,span,h,run=1.):
        return run*h*(.66*ga(axis,level+span*1.18,span*1.3)-ga(axis,level,span)
                      +.38*ga(axis,level-span*1.42,span*1.23))
    q=z-.61*ax+.0012*(ax-143.)**2-5.2*side
    body+=crease(q,-335.,5.76,3.13,ga(ax,169.,39.))
    body+=crease(q,-358.,8.31,4.24,ga(ax,143.,51.))
    body+=crease(z-.009*(ax-75.)**2-5.31*side,-333.,7.11,3.04,ga(ax,124.,44.))
    body+=crease(z-.0038*(ax-35.)**2+6.8*side,-369.,8.34,4.12,ga(ax,119.,61.))
    body+=crease(z+.24*ax+7.6*side,-323.,10.,3.23,ga(ax,153.,58.))
    body+=crease(z+.35*ax*side,-412.,11.,3.4,ga(ax,114.,44.))
    body+=crease(z-.37*ax*side,-485.,6.81,3.19,ga(ax,117.,63.))
    body+=.41*sin(z*.088+sin(x*.046)+.01*x)*ga(z,-373.,142.)
    body+=.26*cos(z*.206-.04*x+cos(.027*x-.032*z))*ga(ax,103.,91.)
    # Soft compression and a small recess beneath the off-centre fastening.
    seam=x-placket(station)
    body+=.88*ga(seam,3.9,5.1)-.86*ga(seam,-.4,3.3)+.51*ga(seam,-9.3,6.0)
    body*=smooth(station,.26,1.82)
    rear=ga(ax,98.,74.)*ga(z,-263.,100.)*6.37
    growth=blend(rear,body,smooth(c,-.3,.54))
    return vec(x+growth*a,y-growth*c,z)

def placket(station):
    return -28.7-.51*station+1.37*cos(station*.82)+1.51*sin(station*.37)

def jacket(n=304,m=181):
    return chest(np.linspace(0,len(_JACKET)-1,m)[:,None],clock(n)[None,:])

def angle_x(x,station):
    data=end_interp(_JACKET,station)
    w=data[...,0];e=.39*data[...,6]
    target=np.clip(x/w,-.999,.999)
    t=np.arcsin(target)
    for _ in range(4):
        a,c=sin(t),cos(t)
        t-=(a*(1.+e*c*c)-target)/np.maximum(c*(1.+e*c*c-2.*e*a*a),.02)
    return t


_ARM=np.array([
    (176.,110.,-181.,8.,9.),(182.,110.,-183.,15.,21.),
    (193.,109.,-190.,24.,36.),(205.,108.,-201.,32.,51.),
    (212.,106.,-218.,37.,57.),(211.,105.,-247.,45.,68.),
    (211.,102.,-278.,49.,71.),(211.,99.,-311.,51.,69.),
    (212.,95.,-353.,50.,65.),(214.,93.,-395.,48.,61.),
    (216.,89.,-445.,46.,57.),(216.,85.,-495.,45.,53.),
    (212.,79.,-535.,45.,49.),(208.,72.,-562.,46.,48.),
    (204.,59.,-597.,46.,48.),(196.,39.,-634.,46.,48.),
    (188.,14.,-669.,44.,46.)
])
def sleeve(side,n=128,m=105):
    t=clock(n)[None,:]
    stroke=np.linspace(0,len(_ARM)-1,m)[:,None]
    xc,yc,z,rx,ry=np.moveaxis(end_interp(_ARM,stroke),-1,0)
    tc=t*side
    a=sin(tc);c=cos(tc)
    z=z+side*6.8+2.56*c*smooth(stroke,6.,12.)
    z+=-a*10.*ga(stroke,4.7,2.31)*smooth(stroke,1.63,4.82)+a*5.7*ga(stroke,12.,2.8)
    # Diagonal bias creases and mild pulling at the front of the upper arm.
    f=z+17.*a+11.*c+side*8.
    g=z-32.*a+9.*sin(tc*2.)+side*4.
    h=ga(z,-315.,94.)*(1.8*a+3.7*c)
    h+=ga(z,-331.,82.)*(1.5*cos(2.*tc)-1.3*sin(3.*tc))
    for q,o,w,wave in ((f,-267.,5.2,2.4),(f,-315.,6.,4.1),(g,-287.,7.,3.2),
                           (g,-375.,9.,3.3),(g,-468.,6.,3.),(g,-491.,5.,3.9),
                           (g,-513.,7.,4.65),(f,-527.,5.2,3.6),(g,-543.,7.,3.5)):
        h+=wave*(.61*ga(q,o+w*1.32,w*1.13)-ga(q,o,w)+
                 .34*ga(q,o-w*1.4,w*1.25))*smooth(c,-.9,.76)
    h+=.36*sin(.182*z+2.*cos(tc*3.5)+a*1.31)
    h*=smooth(stroke,1.,4.6)
    return vec(xc*side+(rx+h)*sin(t),yc-(ry+h)*c+4.5*side,z)

# Collar section. Each profile point gives lateral and sagittal radii, Y offset
# and relative depth below the stand. The roll is built into the section.
_COLLAR=np.array([
    (5.8,5.8,105.,-193.),(40.,44.,105.,-193.),(59.,65.,104.,-190.),
    (68.,75.,103.,-180.),(68.,75.,102.,-173.),
    (66.,73.,100.,-4.),(66.,73.,100.,-1.56),
    (66.51,73.51,100.,-.66),(67.31,74.31,100.,-.21),
    (68.3,75.3,100.,0.),(69.99,76.99,100.,-.14),
    (70.94,77.94,100.,-.56),(71.74,78.74,100.,-1.44),
    (72.29,79.29,100.,-2.42),(72.52,79.52,100.,-3.45),
    (72.69,79.69,100.,-4.57),(72.52,79.52,100.,-5.25),
    (72.88,79.88,100.,-6.2),
    (73.2,80.2,100.,-9.),(74.7,81.1,101.,-13.),
    (77.3,82.6,103.,-181.),(79.4,83.6,104.,-186.),
    (80.,83.79,104.,-189.4),(81.,84.,104.,-192.1),
    (81.15,84.,104.,-193.9),(80.53,83.4,104.,-195.3),
    (79.78,82.2,104.,-196.2),(76.1,78.8,104.,-196.2),
    (70.4,74.,104.,-196.1),(52.,56.,105.,-196.),(5.8,5.8,105.,-196.)])

def neckline(t):
    c=cos(t)
    return -150.-15.91*smooth(c,.94,.526)+1.5*ga(c,-1.,.32)+.66*sin(t)*sin(4.*t-.5)

def collar(n=256):
    t=clock(n)[None]
    w,d,y,h=_COLLAR.T[:,:,None]
    a=sin(t);c=cos(t)
    top=neckline(t)
    z=np.where(h<-99.,h,top+h)
    # At the back the stand becomes shorter but never crushes the neck roll.
    s=smooth(c,.97,.66)
    z[20:27]+=np.array([1.1,4.,6.,7.,7.21,7.34,7.45])[:,None]*s
    z[19]=blend(z[19],z[18]-.55*(z[18]-z[20]),s[0])
    # The inner part is a very dark, closed light baffle.
    h=.32*sin(5.*t+.36*z)+.13*cos(15.*t+z*.28)+.25*sin(12.*t)
    h+=.58*sin(4.*t-.38*z)*ga(z,-178.,9.)+.49*ga(t,-.45,.11)
    h[:5]*=.04
    h[27:]*=.03
    h+=2.67*smooth(c,.14,-.71)
    h[[0,-1]]=0.
    return vec((w+h)*a,y-(d+h)*c,z)

# Half a mantle at the tailoring table. The leftmost column becomes a
# selvedge; the rightmost lies on the centre back. The first four rows
# double back from the stitch line into a standing collar behind the hair.
_MANTLE=np.array([
[(41,34,-181),(52,40,-178),(61,54,-175),(67,69,-174),(71,90,-173),
 (72,111,-172),(69,131,-172),(61,152,-172),(48,169,-171),(26,181,-171),(0,184,-171)],
[(40,26,-171),(56,36,-169),(69,49,-169),(80,66,-168),(91,89,-167),
 (93,113,-166),(89,141,-164),(80,164,-163),(58,181,-163),(31,194,-164),(0,196,-164)],
[(41,19,-166),(59,29,-163),(78,43,-160),(97,64,-151),(106,90,-142),
 (110,115,-140),(107,147,-137),(95,174,-137),(72,196,-137),(41,207,-136),(0,211,-137)],
[(43,14,-165),(63,24,-161),(84,39,-156),(103,59,-144),(114,89,-130),
 (118,118,-123),(114,151,-122),(101,181,-123),(77,205,-126),(40,217,-122),(0,220,-121)],
[(46,10,-168),(67,21,-164),(90,36,-156),(111,57,-144),(123,84,-128),
 (128,119,-120),(123,155,-121),(107,190,-124),(80,212,-129),(43,225,-126),(0,228,-125)],
[(53,6,-177),(79,15,-168),(104,30,-162),(128,52,-151),(140,80,-140),
 (144,117,-134),(136,161,-139),(119,201,-144),(87,222,-147),(47,235,-146),(0,238,-144)],
[(63,0,-191),(91,7,-181),(122,20,-171),(151,44,-159),(173,73,-152),
 (178,112,-151),(168,161,-154),(139,208,-164),(101,232,-171),(53,246,-173),(0,249,-172)],
[(76,-9,-217),(111,-3,-205),(149,9,-191),(188,31,-178),(215,66,-169),
 (224,111,-165),(208,164,-173),(175,213,-189),(121,243,-202),(63,257,-207),(0,260,-209)],
[(89,-22,-257),(134,-14,-238),(178,-4,-223),(220,17,-206),(247,58,-190),
 (254,109,-185),(243,165,-191),(207,214,-210),(149,249,-233),(77,267,-244),(0,269,-247)],
[(99,-31,-296),(145,-24,-282),(194,-12,-267),(241,5,-248),(265,49,-232),
 (273,105,-225),(264,164,-231),(223,219,-251),(162,254,-266),(84,269,-281),(0,273,-286)],
[(104,-38,-337),(153,-28,-327),(206,-15,-319),(250,0,-306),(273,44,-301),
 (281,99,-295),(273,162,-298),(237,218,-305),(172,255,-315),(88,272,-326),(0,274,-330)],
[(111,-41,-395),(160,-30,-392),(212,-21,-388),(256,-5,-382),(278,39,-380),
 (290,96,-376),(282,160,-375),(244,220,-381),(179,257,-388),(94,276,-391),(0,276,-394)],
[(119,-43,-477),(167,-32,-472),(219,-27,-469),(263,-16,-468),(287,29,-466),
 (299,91,-465),(290,160,-463),(252,221,-466),(182,258,-471),(96,276,-476),(0,281,-479)],
[(124,-45,-564),(174,-43,-559),(219,-43,-557),(268,-31,-555),(290,19,-554),
 (302,88,-552),(295,159,-550),(254,222,-552),(189,262,-556),(103,280,-564),(0,287,-567)],
[(130,-65,-669),(177,-64,-669),(224,-60,-669),(274,-45,-669),(295,-1,-669),
 (306,82,-669),(297,154,-669),(262,219,-669),(200,265,-669),(108,282,-669),(0,287,-669)]
],float)


# Drape lines run from separate gathering points. Each carries the two spans
# above and below the shoulder and a leaning return into the next valley.
# Pin, shoulder, hem coordinate, scale at shoulder/hem, crest width, lean.
_FALLS=[
    (.21,.22,.17,1.85,3.45,.123,1.),
    (.76,.83,1.04,7.40,14.68,.344,1.),
    (1.39,1.80,1.72,3.48,6.74,.195,1.),
    (2.54,2.39,2.53,7.80,12.83,.346,-1.),
    (3.19,3.33,3.51,4.75,10.97,.322,1.),
    (4.28,4.21,4.35,6.93,17.89,.417,1.),
    (5.12,5.26,5.47,4.11,14.57,.473,-1.),
    (5.72,5.95,6.18,6.32,19.07,.285,-1.),
    (6.53,6.92,7.13,6.31,14.78,.358,1.),
    (7.82,7.98,8.21,6.67,20.31,.428,-1.),
    (8.90,8.65,8.83,5.53,10.04,.229,-1.),
    (9.32,9.41,9.57,5.91,15.56,.345,1.),
]

def mantle(n=421,m=183):
    a=np.linspace(0.,20.,n)
    row=np.linspace(0.,14.,m)
    table=np.concatenate((_MANTLE,_MANTLE[:,-2::-1]*(-1.,1.,1.)),axis=1)
    p=end_interp(end_interp(table,row).swapaxes(0,1),a).swapaxes(0,1)
    v=row[:,None]
    side=np.tanh((10.-a[None])*.99)
    t=(10.-np.abs(10.-a))[None]
    # A slight train and a lower right shoulder settle the coat into a stance.
    p[:,:,0]+=side*(4.26*side*ga(t,2.,4.)+13.6*side*ga(t,.06,1.92))*smooth(v,4.,12.)
    p[:,:,1]+=(-8.67*side*ga(t,4.1,3.2)+8.5*side*ga(t,1.3,.85))*smooth(v,6.,12.)
    p[:,:,2]+=side*(3.35*ga(t,4.,3.55)+2.28*ga(t,1.,2.41))*ga(v,6.,3.32)
    p[:,:,2]+=side*2.15*ga(t,6.4,5.4)*ga(v,3.38,1.35)
    p[:,:,2]-=2.55*ga(t,7.4+side*.49,1.)*ga(v,4.,1.2)
    # More room inside the curl on the wearer's left, where a long lock falls.
    p[:,:,0]+=4.81*smooth(side,.1,.95)*ga(t,3.44,1.29)*ga(v,2.18,1.61)
    rolled=p.copy()
    # The left panel pulls off the breast, while the opposite fold turns under.
    # Compress the two shoulder pads unevenly and let the roll rest on them.
    p[:,:,0]+=(15.83+7.6*side)*ga(t,.07,1.97)*smooth(v,4.73,9.71)
    p[:,:,0]+=(5.2-3.*side)*ga(t,.12,1.03)*ga(v,11.88,1.83)
    p[:,:,0]-=side*(5.66-1.92*side)*ga(t,4.93,1.5)*ga(v,8.9,2.92)
    p[:,:,2]-=(14.12-3.92*side)*ga(v,7.41,1.64)*ga(t,4.32,2.61)
    p[:,:,2]-=(8.76-2.25*side)*ga(v,6.1,1.49)*ga(t,2.61,2.26)
    p[:,:,1]+=(9.4+3.4*side)*ga(t,1.1,1.94)*ga(v,7.25,2.66)
    p[:,:,1]+=(14.7+7.33*side)*ga(t,.57,1.966)*ga(v,11.05,2.68)
    p[:,:,1]+=(-5.95*side)*ga(t,0.,.245)*ga(v,7.2,1.6)
    p[:,:,1]+=5.87*ga(t,2.63,.81)*ga(v,6.1,2.06)
    p[:,:,0]-=(1.-side)*1.59*ga(t,4.9,.88)*ga(v,9.81,1.42)
    p=blend(rolled,p,smooth(v,3.29,5.87)[...,None])
    nrm=normal(p)
    tangent=unit(diff(p,1))
    # Distinct lobes and pockets instead of evenly spaced fluting.
    lift=np.zeros(p.shape[:2]);shear=lift.copy()
    high=smooth(v,2.8,8.2)
    low=smooth(v,7.7,13.8)
    for i,(pin,shoulder,hem,depth,drop,width,hand) in enumerate(_FALLS):
        amount=blend(depth,drop,low)
        u=blend(blend(pin,shoulder,high),hem,low)
        u=u+.085*side*sin(.531*v+i*3.94)+.093*sin(.81*v+i*1.849)
        u+=.094*cos(i*11.97+side*1.64)*ga(v,8.2,1.15)
        u+=.26*side*ga(v,8.44,2.88)*ga(t,1.85,1.57)
        k=width*(.84+.19*low+.11*sin(v*.69+side*2.58+i*1.635))
        q=(t-u)/k*hand
        amp=amount*(.93+.15*cos(v*.88+1.69*side+i*1.64))
        amp*=.51+.49*smooth(v,4.3,8.1)
        h=ga(q,-.14,1.13)-.66*ga(q,1.27,.589)+.24*ga(q,2.1,.803)
        h+=.076*ga(q,1.79,.181)*ga(v,7.89,2.5)
        lift+=amp*h
        shear+=.31*amp*ga(q,.82,.863)*side*hand
    lift*=1.+.4*ga(t,1.99,1.49)*smooth(v,4.,8.)
    lift-=3.77*ga(t,2.67+.32*(v-6.7)+.24*side,.234)*ga(v,6.38,1.97)
    lift+=3.57*ga(t,3.25+.24*(v-6.2)+.27*side,.34)*ga(v,6.77,1.78)
    lift+=5.81*ga(t,1.42+.24*(v-5.)+.28*side,.29)*ga(v,6.36,1.29)
    # The side under the fastening compresses into a few quiet diagonal folds.
    across=v+.91*t+.416*side+.23*cos(2.*t-1.)
    lift+=(3.51*ga(across,6.4,.47)-1.89*ga(across,6.93,.32))*ga(t,.87,1.35)
    lift+=(3.89*ga(across,8.65,.72)-2.34*ga(across,8.21,.36))*ga(t,.92,1.25)
    lift+=(2.92*ga(across,11.17,.45)-1.99*ga(across,11.61,.35))*ga(t,2.8,2.1)
    r=t+(.48+.16*side)*(v-8.13)
    lift+=(4.51*ga(r,1.49,.36)-2.03*ga(r,.95,.24))*ga(v,7.38,1.18)
    lift+=3.16*ga(r,.41,.28)*ga(v,7.38,1.47)
    diagonal=t-.4*(v-8.6)-.22*side
    lift+=(4.26*ga(diagonal,.48,.27)-2.86*ga(diagonal,.84,.248))*ga(v,8.6,1.1)
    lift+=(2.29*ga(diagonal,1.13,.25))*ga(v,8.1,1.27)
    # Small off-grain puckers in the roll and where the selvedge turns.
    lift+=.65*sin(13.7*t+.92*v+side+.17*t*t)*ga(v,3.9,2.)
    lift+=.83*sin(8.3*v+.35*cos(11.*t)+side*2.2)*ga(t,0.,.23)*ga(v,6.5,2.5)
    lift+=.187*sin(22.6*t+1.96*v+1.48*side+1.17*sin(3.7*t+2.21*v))
    lift+=.243*cos(4.34*v-4.11*t+3.*side+1.24*sin(4.1*t+v))
    weight=smooth(v,1.12,3.25)*(.48+.52*smooth(t,.28,1.77)*ga(v,3.5,1.65)+.52*smooth(v,4.7,6.6))
    weight*=1.-.79*ga(t,0.,.67)*ga(v,3.07,1.9)
    weight*=.43+.57*smooth(v,3.3,6.15)
    p=p+weight[...,None]*(nrm*lift[...,None]+tangent*shear[...,None])
    p=blend(p,gauze(p,1.21,1.29),(.75*(1.-smooth(v,3.2,5.8)))[...,None])
    return p

def yoke(P,m=64):
    """A separate, overlapping shoulder facing, gathered under its lower edge."""
    n=P.shape[1]
    t=np.linspace(0.,20.,n)[None]
    s=np.tanh((10.-t)*1.26)
    a=10.-abs(10.-t)
    v=np.linspace(0.,1.,m)[:,None]
    hi=.17+.18*ga(a,0.,1.4)
    lo=4.99+.48*ga(a,2.84,1.72)+.66*ga(a,7.44,2.31)+.23*s*ga(a,3.,3.)+.1*sin(t*2.07-.3)
    b=blend(hi,lo,v)
    inward=np.tanh((10.-t)*4.)*.04
    u=t+inward
    row=b*(len(P)-1)/14.
    col=u*(n-1)/20.
    p=sample(P,row,col)
    nrm=unit(sample(gauze(normal(P),4.71,3.34),row,col))
    # Three soft turns, tapering towards their joining seam at the chest.
    bend=(v-.16*ga(a,.6,1.55))+.054*sin(t*2.+v*1.8)
    h=4.27+.38*sin(t*6.2+v*8.47)*ga(v,.84,.31)
    h+=5.66*ga(bend,.65,.21)*smooth(a,.91,2.78)
    h+=3.21*ga(bend,.68+.13*s,.167)*ga(a,1.44,.86)
    h+=3.7*ga(bend,.956,.109)
    h-=1.54*ga(bend,.81,.079)*smooth(a,.74,1.63)
    h+=.41*sin(v*23.8+t*13.9+s*1.8)*ga(a,3.1,1.48)*ga(v,.64,.41)
    h=blend(h,3.79+1.25*ga(v,1.,.066)+.33*ga(v,.824,.047),.88*smooth(v,.735,.939))
    h-=.24*ga(v,.937,.021)
    return gauze(p+nrm*h[...,None],1.72,.74)


def lay_flat(p,arc,iterations=6):
    """Cut a 2-D pattern for the weave in an approximately isometric metric.

    A linearized cone initializes the warp direction. Alternate between
    finding a local fibre orientation and projecting those preferred edge
    vectors onto a flat pattern by solving a Neumann Poisson equation. The
    reflecting extension allows the use of numpy's FFT inside Blender.
    """
    def complex_unit(z):
        return z/np.maximum(abs(z),1.e-13)
    du=np.diff(p,axis=1)
    dv=np.diff(p,axis=0)
    step_u=np.linalg.norm(du,axis=-1)
    step_v=np.linalg.norm(dv,axis=-1)
    g=dot(unit(diff(p,1)),unit(diff(p,0)))
    turn=g+1j*sqrt(np.maximum(1.-g*g,1.e-4))
    m,n=p.shape[:2]
    y,x=np.ogrid[:2*m,:2*n]
    eigen=4.-2.*cos(pi*y/m)-2.*cos(pi*x/n)
    eigen[0,0]=np.inf
    span=dist(p,1)
    rotation=np.exp(1j*(.5-span/span[:,-1:])*2.*arc)
    for _ in range(iterations):
        u=step_u*complex_unit(rotation[:,1:]+rotation[:,:-1])
        a=rotation*turn
        v=step_v*complex_unit(a[1:]+a[:-1])
        b=np.zeros(rotation.shape,dtype=complex)
        b[:,1:]+=u
        b[:,:-1]-=u
        b[1:]+=v
        b[:-1]-=v
        b=np.concatenate((b,b[::-1]),0)
        b=np.concatenate((b,b[:,::-1]),1)
        z=np.fft.ifft2(np.fft.fft2(b)/eigen)[:m,:n]
        rotation=complex_unit(complex_unit(diff(z,1))+complex_unit(diff(z,0))*np.conj(turn))
    return np.stack((z.real,z.imag),-1)
