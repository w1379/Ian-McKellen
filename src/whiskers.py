"""Independent tufts for the short silver beard. Distances in millimetres.
Each group shares a lay direction, residual curl, ageing and effective cut.
The roots and screen-independent helices remain individual.
"""
from anatomy import *
from fibres import bank,radii,ribbon

def grow(surf,part):
    # Physical fibres. A small contingent of guides escapes the established
    # curl; a separate crop of young shafts darkens the base of each island.
    cfg={'Moustache':(374,140513,23),'Chin':(548,98733,19),
         'Patch':(142,891476,17),'Flank':(347,59811,17)}
    ng,seed,nodes=cfg[part]
    r=np.random.default_rng(seed)
    count=clip(r.poisson(3.56,ng),1,8)
    tuft=np.repeat(np.arange(ng),count)
    n=len(tuft)
    t=np.linspace(0.,1.,nodes)[None]
    def un(a=0,b=1):return r.uniform(a,b,ng)[tuft]
    def solo(a=0,b=1):return r.uniform(a,b,n)
    def normal(c=.56):return sqrt(1-c*c)*r.normal(size=ng)[tuft]+c*r.normal(size=n)
    side=np.where(un()<.497,-1.,1.)
    sub=solo()<.188
    wild=(solo()<.086)&~sub
    silver=normal(.78)
    cl=un()
    # A few narrow clumps remain separated by gaps, especially below
    # the lateral lip and on the body of the moustache.
    var=un(.26,1.76)
    wa=var*r.normal(size=n)
    wz=var*r.normal(size=n)
    if part=='Moustache':
        a=28.43*r.beta(1.28,1.28,ng)[tuft]
        a+=.58*sin(.84*a+.47*side)+.87*wa
        x=a*side-.32
        a=abs(x)
        top=-49.03-2.24*ga(a,.64,4.23)-.31*ga(a,9.,4.66)-13.12*ramp(a,11.81,30.71)
        floor=-64.51-1.06*ga(a,.27,4.6)-4.2*ramp(a,17.67,29.11)
        z=mix(top,floor,clip(.911*un()+.089*solo()+.059*wz,.008,1.))
        x+=.78*np.tanh((x+.74)*1.17)*ramp(z,-61.,-49.16)
        a=abs(x)
        side=np.sign(x+.34)
        # The follicles come down almost vertically at centre, then fan over
        # the orbicularis. Two smaller eddies sweep in over the corners.
        turn=side*(.216+.33*ga(a,12.23,5.61)-.28*ga(a,24.44,4.57))
        turn+=.216*normal(.42)+.17*sin(.78*x+.24*side)+.081*cos(1.31*x+.21*z)
        allowance=z-stomion(x)-.69-1.19*ga(a,4.4,4.91)+2.08*ramp(a,17.04,25.67)
        length=clip(allowance*(.84+.126*normal())+.43*normal(),1.69,16.73)
        length*=.92+.13*ga(a,6.68,6.1)+.08*normal(.42)
        length=clip(length,1.76,np.maximum(2.11,allowance+.69+1.21*normal()))
        bulk=2.29+.107*length+1.14*ga(a,5.4,6.3)+.75*ga(a,19,5.14)
        bright=.726-.131*ramp(z,-59,-49)+.119*ga(a,14.28,8.72)-.046*sin(.47*x+side)
        radius=.067
        twist=1.04
        gravity=.47
    elif part=='Chin':
        a=clip(38.24*un()**1.09+wa*1.45,-1.5,38.33)
        x=a*side-.62
        top=-92.2-.83*ga(a,10,7.61)+6.92*ramp(a,23.,36.1)+4.3*ga(a,3.3,6.46)+1.68*sin(.56*x+.71)
        floor=-118.31+15.38*ramp(a,13.4,43.83)+8.1*ramp(a,31.17,39.48)
        z=mix(top,np.minimum(top-3.86,floor),clip(.88*un()+.12*solo()+.079*wz,0.,1.))
        turn=side*(.15-.34*ramp(a,17.,35.41))+.4*normal()+.13*cos(x*.92)+.21*sin(.48*x+.11*z)
        length=clip(6.13+2.12*normal(.41),2.09,12.43)*(1.-.52*ramp(a,21.,36.2))
        bulk=2.11+.57*normal()+1.27*ga(a,10.,13.32)
        bright=.755+.071*ga(z,-96.,7.)-.071*ga(a,1.,6.)
        radius=.064
        twist=1.43
        gravity=1.28
    elif part=='Patch':
        a=clip(r.beta(1.43,1.84,ng)[tuft]*19.68+.86*wa,-1.,19.55)
        x=a*side-.65
        z=-79.77-1.17*ga(a,1.4,5.4)-2.21*ramp(a,12.,19.)-.67*sin(.61*x+side)
        z-=8.86*un()+.58*normal()+.44*wz
        z=np.minimum(z,-79.21-1.34*ga(a,1.78,6.21)-.39*normal(.98))
        turn=.23*side+.35*normal(.53)+.18*cos(.69*x)
        length=clip(6.78+2.48*normal(),1.56,10.74)*(1.-.53*ramp(a,9.4,17.55))
        bulk=un(1.44,3.83)+.47*ga(a,8.,3.66)
        bright=.74+.093*ga(a,6.68,4.91)
        radius=.063
        twist=1.21
        gravity=1.05
    else:
        z=-54.1-48.6*un()+1.79*wz
        medial=24.53+4.88*ga(z,-72.51,7.63)-4.13*ga(z,-55.39,6.91)
        a=medial+(47.67-medial)*un()**2.17+1.56*wa
        a=clip(a,medial-1.32,47.89-7.13*ramp(z,-84.,-103.))
        x=a*side-.32
        turn=side*(-.19+.45*ga(z,-63.13,11.76))+.59*normal(.57)
        length=clip(4.51+1.62*normal(),1.21,9.2)
        length*=.48+1.16*ga(a,28.1,5.7)*ga(z,-77.8,13.7)
        bulk=1.31+1.14*ga(a,27.8,7.3)
        bright=.638+.151*ga(a,26.1,6.74)
        radius=.052
        twist=1.09
        gravity=.86


    Q,N,T,B=surf.root(x,z)
    length*=np.where(sub,solo(.19,.69),np.where(wild,solo(1.02,1.37),1.))
    angle=np.arctan(turn+wild*normal(.99)*.39)
    frac=clip(length/8.1,.17,1.44)
    bulk=clip(bulk,.68,6.4)*clip(1.+normal(.38)*.242,.48,1.92)*frac**.68
    curl=clip(.61+.24*normal(.39),.16,1.36)*frac*twist*(.85+.39*wild)
    waves=clip(.47+.061*length+.194*normal(.38),.35,1.62)
    phase=2.*pi*un()+.41*normal(.95)
    noise=solo(0,2*pi)
    # A helix with slow pitch changes. The last segment often kicks sideways
    # due to a cut. The smaller sleeve of young hairs projects fewer curls.
    theta=phase[:,None]+2*pi*t*waves[:,None]+.43*sin(2.*pi*t+noise[:,None])
    slant=ramp(t,.0,.52)*curl[:,None]
    xwave=slant*cos(theta)
    dwave=slant*sin(theta)
    xwave+=ribbon(r,t,noise,waves*2.12,curl*.137)
    dwave+=ribbon(r,t,noise+.75,waves*1.87,curl*.194)
    kink=clip(normal(.91),-1.83,2.3)[:,None]*frac[:,None]
    xwave+=kink*(.54+wild[:,None]*.31)*ramp(t,.62,1.)
    znoise=.41*slant*sin(theta+noise[:,None]*.29)+ribbon(r,t,noise,waves*.85,curl*.51)
    # The envelope of a tuft is broad at the base and tightens at 70% length.
    gather=.53*sin(pi*t*.81)**2
    x0,d0,z0=Q.T
    outward=clip(N[:,0]*.77,-.7,.7)
    fan=sin(pi*t*.71)
    X=x0[:,None]+(length*sin(angle))[:,None]*t
    X+=xwave*cos(angle[:,None])+(.61*bulk*outward)[:,None]*fan+(normal(.89)*length*.118)[:,None]*t*t
    X-=wa[:,None]*gather
    Z=z0[:,None]-(length*cos(angle))[:,None]*t**1.123
    Z+=xwave*sin(angle[:,None])+.69*znoise+.47*bulk[:,None]*N[:,2:3]*fan
    Z-=wz[:,None]*gather*.7
    if part=='Moustache':
        Z+=clip(.62+.71*normal(),-.68,1.51)[:,None]*ramp(t,.62,1.)
    D=d0[:,None]+bulk[:,None]*sin(pi*t*.792)+dwave
    D+=t*(frac*clip(1.26+.89*normal(),.12,3.24))[:,None]
    D-=.43*outward[:,None]*(X-x0[:,None])
    D-=gravity*frac[:,None]*ramp(t,.64,1.)
    if part in ('Moustache','Patch','Flank'):
        env=surf.depth(X,Z)
        extra=env+(.31+.52*frac[:,None])*ramp(t,0,.46)
        extra=np.minimum(extra,d0[:,None]+5.72*ramp(t,0.,.45))
        D=mix(D,smax(D,extra,.29),ramp(t,.0,.32))
    hair=v3(X,D,Z)
    hair-=N[:,None,:]*(.13-.42*ramp(t,0,.213))[:,:,None]
    # Thick silver whiskers and cut ends give clarity under a shallow focus.
    rad=clip(radius*(1+.25*normal(.76)),.032,.102)*np.where(sub,.69,1.06+.13*wild)
    root=clip(.87+.11*normal(),.67,.96)
    chance=solo()
    shade=clip(bright+.208*silver+.079*normal(.27)-.44*(chance<.173)-.14*sub+.13*wild,.02,.997)
    power=2.1 if part=='Flank' else 2.46
    R=radii(rad,t,root[:,None],.115,power)
    crop=(un()<.27)|sub
    R[crop]=rad[crop,None]*(.95-.45*t**5)
    return bank('Beard.'+part,hair,Q,T,B,R,shade,N,.47)

def make(surf):
    from fibres import beard
    r=np.random.default_rng(757043)
    mass=[]
    for key,ratio in [('Moustache',.314),('Chin',.336),('Flank',.29),('Patch',.421)]:
        mass.append(grow(surf,key))
        extras=beard(surf,key)
        n=len(extras['curve'])
        # A sparse layer of uncombed singles crossing established tufts.
        # Break the straight upper edge of the sublabial patch.
        q=extras['base'];x,d,z=q.T
        a=abs(x)
        prob=ratio*(.84+.26*ga(a,9.,7.6)+.17*sin(.54*x+z*.33))
        if key=='Patch':prob*=ramp(z,-80.34,-84.56)*ramp(a,16.76,11.91)*1.47
        if key=='Moustache':prob*=1.+.38*ga(a,8.65,10.78)+.13*ga(z,-55.,5.)
        ix=np.flatnonzero(r.random(n)<prob)
        pack={k:v[ix].copy() for k,v in extras.items() if k!='key'}
        pack['key']='Beard.Cross.'+key
        pack['shade']=clip(pack['shade']*.89+r.uniform(.05,.228,len(ix)),.08,.992)
        pack['radius']*=r.uniform(.71,1.07,(len(ix),1))
        mass.append(pack)
    return mass


def roots(surf,s):
    """Small dark fibres close to the skin below the long superciliary arches."""
    from fibres import brow_line
    r=np.random.default_rng(79412+s*317)
    n=259 if s<0 else 282
    t=np.linspace(0.,1.,12)[None,:]
    a=14.2+r.beta(1.36,1.63,n)*34.11
    a+=.43*sin(1.4*a-.31*s)
    offset=clip(r.normal(.0,1.7,n),-3.14,3.47)
    z0=brow_line(a,s)-.59+offset+.53*sin(.56*a+.71*s)
    Q,N,T,B=surf.root(a*s,z0)
    length=r.uniform(2.7,8.14,n)*(.62+.31*ga(a,29.,12.))
    pull=1.73*ga(a,17.71,4.51)-.57*ga(a,33.12,7.2)
    angle=.56*pull-.24*offset+r.normal(0.,.34,n)
    X=Q[:,0:1]+s*(length*cos(angle))[:,None]*t
    Z=Q[:,2:3]+(length*sin(angle))[:,None]*t
    Z+=(.58+pull*.64+r.normal(0.,.54,n))[:,None]*sin(t*pi)
    Z+=.71*(brow_line(abs(X),s)-brow_line(a,s)[:,None])
    Z+=ribbon(r,t,r.uniform(-pi,pi,n),r.uniform(.32,1.07,n),r.uniform(.13,.43,n))
    back=surf.depth(X,Z)
    D=Q[:,1:2]-.22*(abs(X)-a[:,None])+r.uniform(.56,1.94,n)[:,None]*sin(t*pi*.76)
    D=mix(Q[:,1:2],smax(D,back+.32,.45),ramp(t,0.,.39))
    hairs=v3(X,D,Z)-N[:,None,:]*.14*(1-ramp(t,0.,.22))[:,:,None]
    rad=r.uniform(.036,.068,n)
    hue=clip(r.normal(.321,.216,n),.026,.91)
    return bank('Brow.Base.'+('L' if s>0 else 'R'),hairs,Q,T,B,radii(rad,t,.89,.061,1.79),hue,N,.54)

def highlights(surf,s):
    """Distinct arcs which stand proud of the general flow of the brow."""
    r=np.random.default_rng(45391+743*s)
    # Templates are paired with short offshoots. Several tips depart from
    # the face altogether before bending down over the upper lid.
    arcs=[
     ((17.7,14.2),(19.6,12.8),(24.4,13.8),(27.8,16.1),(30.7,16.2)),
     ((17.9,14.9),(19.8,14.8),(22.7,14.7),(28.1,17.4),(34.1,16.2)),
     ((20.6,14.1),(21.9,12.3),(26.2,13.7),(30.8,15.2),(32.9,14.7)),
     ((19.2,15.0),(22.4,18.3),(26.4,19.6),(29.9,18.1),(34.4,18.3)),
     ((22.8,16.2),(27.4,18.7),(34.7,19.3),(38.1,18.5),(40.7,20.3)),
     ((24.8,17.1),(29.1,16.9),(34.4,14.6),(39.0,15.9),(43.4,18.8)),
     ((27.7,17.8),(33.1,18.2),(38.0,21.2),(40.9,21.3),(45.8,20.9)),
     ((29.1,16.1),(34.6,15.7),(37.9,18.4),(43.8,20.7),(50.1,18.8)),
     ((31.4,18.3),(36.9,21.6),(41.7,22.3),(45.9,20.8),(48.6,18.9)),
     ((33.9,17.6),(42.6,17.9),(46.9,17.4),(49.7,15.3),(52.3,11.9)),
     ((32.2,17.7),(34.6,20.4),(42.4,20.1),(48.9,16.7),(49.5,12.1)),
     ((30.4,17.1),(36.7,15.2),(41.3,15.8),(48.4,12.1),(50.6,7.7)),
     ((35.7,17.4),(41.7,18.4),(46.2,16.2),(49.8,13.9),(50.7,9.2)),
     ((37.6,18.7),(42.7,17.7),(46.3,14.9),(46.4,10.6),(48.1,7.9)),
     ((38.8,18.2),(43.8,15.9),(48.4,15.1),(51.1,16.5),(52.6,17.8)),
     ((36.7,16.9),(39.6,15.3),(42.2,12.4),(43.5,10.1),(48.2,9.4))]
    if s<0:
        arcs=arcs[:11]+[
        ((29.1,15.1),(33.7,13.4),(39.6,14.6),(45.3,15.1),(50.4,12.9)),
        ((36.2,18.3),(41.6,14.6),(47.4,13.4),(49.1,10.4),(52.1,10.3)),
        ((33.1,18.3),(37.7,19.4),(42.1,15.8),(45.5,14.2),(51.1,15.4)),
        ((38.1,16.4),(43.4,14.2),(45.7,11.4),(48.3,9.9),(51.3,9.1))]
    guides=np.array(arcs,float)
    ix=np.repeat(np.arange(len(guides)),r.integers(2,6,len(guides)))
    n=len(ix);t=np.linspace(0.,1.,21)[None]
    guides[:,:,1]+=r.uniform(-1.,1.,(len(guides),1))+.74*s
    path=CubicSpline(np.linspace(0.,1.,5),guides[ix],axis=1)(t.ravel())
    X,Z=path.transpose(2,0,1)
    X+=r.normal(0,.72,(n,1))+r.normal(0,1.26,(n,1))*t
    Z+=r.normal(0,.42,(n,1))+r.normal(0,.97,(n,1))*t
    Z+=ribbon(r,t,r.random(n)*pi*2,r.uniform(.84,1.91,n),r.uniform(.19,.98,n))
    X+=.38*sin(3.14*t)*r.normal(size=(n,1))
    X*=s
    Q,N,T,B=surf.root(X[:,0],Z[:,0])
    surface=surf.depth(X,Z)
    D=Q[:,1:2]+r.uniform(2.11,6.71,(n,1))*sin(pi*t*.75)
    D-=.27*(abs(X)-abs(Q[:,0:1]))
    D+=ribbon(r,t,r.random(n)*pi*2,r.uniform(.51,1.43,n),r.uniform(.39,1.72,n))
    D=mix(Q[:,1:2],smax(D,surface+r.uniform(.94,3.17,(n,1)),.48),ramp(t,0.,.24))
    hair=v3(X,D,Z)-N[:,None,:]*.152*(1.-ramp(t,0.,.15))[:,:,None]
    rad=r.uniform(.054,.092,n)
    shade=clip(r.normal(.921,.097,n),.64,.998)
    return bank('Brow.Silver.'+('L' if s>0 else 'R'),hair,Q,T,B,radii(rad,t,.88,.066,2.47),shade,N,.57)
