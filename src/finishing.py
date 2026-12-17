"""Final weighted contour corrections after primary and secondary construction."""
from anatomy import *
from sculpt import relax

def orbital(m,A):
    P=m['verts']
    x,d,z=P.T
    f,k,t=m['feat'].T
    s=np.sign(x)
    e=abs(f)==1
    deck=(f==1)*ramp(k,-5.94,-1.56)*ramp(k,11.22,7.7)
    flank=ramp(t,18.77,22.1)*ramp(t,44.79,40.77)
    # Clean the step along the supra-tarsal plate without straightening
    # the broken rim. The fold has a rounded skin edge, rather than a knife.
    medial=ga(t,24.74,2.36)
    centre=ga(t,32.8,8.69)
    end=ga(t,39.67,4.7)
    lateral=ga(t,42.46,3.46)
    arch=.16*ga(t,21.74,2.1)-.49*ga(t,26.56,2.96)-.16*ga(t,32.31,5.28)
    arch+=(.27-.14*s)*ga(t,35.71,3.45)-.11*ga(t,40.78,2.16)
    arch-=.16*ga(t,30.76,2.88)
    lift=ga(k,3.46,1.31)
    barrel=ga(k,4.77,1.67)
    cover=ga(k,5.8,1.61)
    dz=arch+lift*(.73*end+.37*centre+.57*medial-.12*ga(t,28.32,1.66))
    dz+=.15*barrel-.14*cover
    dz+=.12*ga(k,1.59,.86)*ga(t,31.44,6.31)
    dd=.44*ga(k,.74,.53)-.29*ga(k,1.81,.38)+.12*ga(k,2.36,.49)
    dd+=.14*ga(k,3.66,.78)*sin(1.16*t+.45*s)
    dd-=lift*(.77*end+.46*centre+.54*medial)
    dd+=.37*barrel*centre+.68*cover*end
    # The temporal end rolls around towards the outside of the head.
    dx=s*(.37*ga(k,4.78,2.93)*end+.26*ga(k,.67,.71)*ga(t,22.8,3.4))
    # Recess the base of the hood above the fine horizontal lash shelf.
    dd+=(-.39*ga(k,6.08,.89)+.23*ga(k,7.21,.96))*ga(t,31.,7.33)
    dd-=.43*bell(t,k,24.21,6.43,4.31,.91,-.56)
    dd+=.32*bell(t,k,21.86,5.64,3.91,.84,-.76)
    dd-=.44*bell(t,k,41.22,5.49,2.88,.81,.31)
    delta=v3(dx,dd,dz)*(deck*flank)[:,None]
    # The lower tarsus is flatter over the iris. An outer slip runs on
    # obliquely to become the leading edge of the cheek, not a separate ring.
    low=(f==-1)*ramp(k,-2.92,-.47)*ramp(k,8.26,5.41)
    tube=ga(k,1.46,.94)
    plinth=ga(k,3.1,1.16)
    ridge=ga(k,4.47,1.41)
    dd=-.42*tube+.46*plinth+.19*ridge
    dd+=.17*sin(t*1.19+.65*s)*ga(k,2.74,1.34)
    dd+=.25*ga(k,2.3,.61)*ga(t,26,3.7)
    dd+=.33*ga(k,1.48,.89)*ga(t,41,3.4)
    dd+=.44*bell(t,k,37.4,3.46,4.17,.88,-.42)
    dd-=.58*bell(t,k,27.4,4.36,6.26,.71,-.38)
    dd-=.49*bell(t,k,32.74,4.83,5.97,.59,.13)
    dd+=.33*bell(t,k,33.47,5.62,5.38,.86,.07)
    dz=-.18*ga(t,30.04,4.79)+.16*ga(t,35.64,3.85)
    dz+=.14*cos(t*1.21+s)*ga(k,2.87,1.66)
    dz+=.35*ga(k,3.19,1.63)*ga(t,39.33,6.48)
    delta+=v3(0,dd,dz)*(low*flank)[:,None]
    # Dissolve the imprint of small plate angles along the two canthi.
    delta=relax(delta,A,.59,3)
    m['verts']=P+delta
    m['blink']-=delta

def nasal(m,A):
    P=m['verts']
    x,d,z=P.T
    u,v=m['uv'].T;a=abs(u);s=np.sign(x)
    mask=ramp(v,-46.3,-41.1)*ramp(v,-14.,-19.)*ramp(d,0,7.34)
    # Rescue the edge thickness after carving the alar crease.
    outer=ga(a,17.83,4.18)*ga(v,-36.48,6.44)*mask
    centre=ga(a,6.33,6.41)*ga(v,-30.16,6.32)*mask
    field=outer+.64*centre
    smooth=relax(P,A,.69,19)
    phase=(smooth-P)*clip(.92*field,0.,.87)[:,None]
    # A thick tent of nasal skin carries a blunt luminous rim. The lobule
    # broadens into a gently broken plane across its superior face.
    tip=bell(a,v,9.58,-28.1,5.61,5.82,.13)*ramp(d,14.,21.)
    dx=s*(.56*ga(a,11.,4.1)*ga(v,-33.,4.59)+.54*tip)
    dd=.65*tip+.42*bell(a,v,12.19,-26.04,4.18,4.13)
    dd+=.86*bell(a,v,19.67,-36.94,2.26,3.63,-.64)
    dd-=.56*bell(a,v,14.41,-27.51,1.78,3.04,-.98)
    dd+=.81*bell(a,v,15.71,-31.94,3.61,2.86,-.56)
    dz=.51*tip-.31*bell(a,v,10.71,-35.74,3.36,3.13)
    dz+=.29*bell(a,v,17.47,-36.36,3.32,3.17)
    dd-=.62*bell(a,v,7.41,-36.64,3.62,3.12)
    m['verts']=P+phase+relax(v3(dx,dd,dz)*mask[:,None],A,.54,3)

def apply(m,A):
    nasal(m,A)
    orbital(m,A)
    lobule(m,A)
    scroll(m,A)
    vermilion(m,A)
    import canthi
    canthi.apply(m,A)
    canthi.drape(m,A)
    canthi.tissue(m,A)
    import gravity
    gravity.palpebral(m,A)
    gravity.alar(m,A)
    gravity.rim(m,A)
    gravity.temper(m,A)


def vermilion(m,A):
    P=m['verts']
    f,k,t=m['feat'].T
    x,d,z=P.T
    idx=np.flatnonzero(abs(f)==2.)
    levels=np.unique(k[idx])
    I=idx.reshape(len(levels),-1)
    # Interrupt the repeated short flutings, retaining the white roll.
    gate=ramp(k,-.14,.92)*ramp(k,7.63,5.13)*ramp(abs(t),28.,21.)
    gain=(.64+.27*sin(x*.65+k*.96))*gate
    surface=gaussian_filter1d(d[I],1.53,axis=1,mode='wrap')
    dd=np.zeros(len(P))
    dd[I]=(surface-d[I])*gain[I]
    # Deepest vertical cracks turn into two horizontal, broken furrows,
    # crossing the lower vermilion with a change of direction at the centre.
    b=ga(t,1.78,21.36)*ramp(abs(t),26.71,19.74)
    lower=(f==-2)*gate*b; upper=(f==2)*gate*b
    offset=3.68+.27*sin(.27*t+1.04)+.18*sin(.51*t)+.119*sin(t*1.37+.24)
    g=.22+.12*sin(.43*t)+.056*cos(t*1.12)
    dd+=lower*(g*(-ga(k,offset,.344)+.43*ga(k,offset+.68,.58))-.13*ga(k,1.84+.27*sin(.47*t),.46))
    dd+=lower*(.36*bell(t,k,-9.63,2.43,9.51,1.71,-.11)+.19*bell(t,k,8.61,2.58,6.11,2.39))
    dd-=lower*.38*ga(k,5.14,1.19)
    dd+=upper*(-.16*ga(k,2.64+.22*sin(.64*t),.43)+.36*ga(k,1.88,1.34)*ga(t,-2.73,8.49))
    dd+=upper*.18*ga(k,3.6,1.42)*ga(t,11.,6.47)
    # Uneven junction of the central cushions. Both wet returns travel together.
    span=(abs(f)==2)*ramp(k,8.6,1.14)*ramp(k,-9.71,-2.73)*ramp(abs(t),27.96,24.2)
    dz=span*(.26*ga(t,-13.54,3.7)-.19*ga(t,-4.01,1.61)-.18*ga(t,6.04,2.27)
           +.148*ga(t,2.77,2.31)+.045*sin(.93*t+.67)+.024*sin(t*1.48))
    dz+=lower*(.17*ga(k,5.14,1.1)-.22*ga(k,2.54,.87))
    delta=v3(0,dd,dz)
    m['verts']=P+.64*delta+.36*relax(delta,A,.62,2)

def lobule(m,A):
    # Local sections of the lobule run perpendicular to the nasal skeleton.
    # Round off the lateral crus before it returns into the nasal cavity.
    P=m['verts']
    x,d,z=P.T
    u,v=m['uv'].T;a=abs(u);s=np.sign(u)
    region=ramp(v,-47.,-40.4)*ramp(v,-12.,-20.5)*ramp(a,24.,20.2)*ramp(d,1.,6.)
    guide=relax(P,A,.63,39)
    protect=ga(a,11.54,5.79)*ramp(v,-31.7,-36.5)
    goal=region*clip(.47+.47*ga(a,17.41,3.79)-.51*protect,0.,.87)
    drift=(guide-P)*goal[:,None]
    # Keep the dorsal face slightly asymmetric but carry one continuous
    # convex arc across the two domes of the tip.
    shape=ga(v,-30.3,6.34)*ramp(v,-37.9,-34.1)
    peak=ga(u,1.27,5.6)
    dd=(1.02*peak+.31*ga(u,-5.89,4.46)-1.09*ga(u,6.03,3.62)-.49*ga(u,-7.04,3.53))*shape
    dx=s*(.29*ga(a,9.4,4.41)+.38*ga(a,17.7,3.04))*shape*ramp(a,0.,4.)
    dz=-.32*bell(a,v,6.57,-32.17,6.41,5.6)
    # Let skin drape over the nostril at eye level while leaving a deeper
    # recess viewed from below. Round off the highest point at the side.
    wing=bell(a,v,16.9,-32.48,3.29,5.61,-.61)
    cave=bell(a,v,11.95,-34.17,4.59,3.24,.32)
    hook=bell(a,v,18.17,-37.26,3.11,2.1,-.84)
    dd+=.71*wing+.82*ga(a,14.11,2.65)*ga(v,-31.47,5.19)-.79*hook
    dd+=.62*bell(a,v,18.96,-32.1,2.07,4.7,-1.09)
    dz-=1.67*cave+.52*wing
    dz-=.48*bell(a,v,16.81,-35.23,4.19,4.44,-.67)
    dz+=.31*hook+.35*ga(v,-42.1,1.77)*ga(a,15.4,4.29)
    dx+=s*(-.58*hook+.56*wing-.23*cave)
    dd-=.43*bell(a,v,7.32,-39.39,4.67,3.73)
    dd+=.42*bell(a,v,6.96,-33.11,5.27,2.53,.22)
    m['verts']=P+drift+relax(v3(dx,dd,dz)*region[:,None],A,.66,5)


def scroll(m,A):
    P=m['verts']
    u,v=m['uv'].T
    x,d,z=P.T
    s=np.sign(u);a=abs(u)
    # The alar groove forms the back of an arch. The front of the arch
    # enters the rounded lower lateral cartilage, almost vertically.
    mark=13.68-.24*(v+30.1)-.021*(v+30.1)**2
    upper=bell(a,v,16.78,-26.48,3.97,1.98,-1.19)
    line=ga(a,mark,1.67)*ga(v,-30.13,4.42)
    arch=ga(a,19.61-.092*(v+29.04)**2,1.31)*ga(v,-28.45,3.86)
    apex=bell(a,v,17.08,-31.91,2.61,4.22,-1.04)
    cushion=bell(a,v,17.58,-35.49,2.85,4.13,-1.42)
    seam=bell(a,v,20.37,-34.69,1.37,6.51,-1.82)
    dx=s*(-.52*upper-.81*line-.43*arch+.78*apex+.72*cushion-.83*seam)
    dd=-.61*upper-.96*line-.79*arch+.87*apex+.79*cushion-.79*seam
    dz=.19*upper+.19*apex-.73*cushion+.21*seam
    dx+=s*(.42*ga(a,10.78,2.01)*ga(v,-29.51,5.44))
    dd+=.96*bell(a,v,9.41,-29.23,3.32,5.91,.17)
    dd+=.47*bell(a,v,7.82,-24.66,5.38,4.62)
    dd+=.82*bell(a,v,19.43,-37.67,1.99,2.39,.61)
    dd-=.71*bell(a,v,15.81,-42.5,3.97,1.68,.63)
    dz+=.52*ga(a,10.47,3.76)*ga(v,-35.81,1.97)
    dz+=.34*ga(a,12.43,4.21)*ga(v,-43.,2.3)
    dd-=.21*ga(a,12.,4.21)*ga(v,-43.,2.3)
    weight=ramp(v,-49.,-42.)*ramp(v,-16.,-22.)*ramp(a,0.,6.)
    padding=relax(P,A,.71,12)-P
    low=weight*(.52*bell(a,v,14.,-37.5,4.42,3.7)+.74*bell(a,v,11.,-43.35,6.68,2.16))
    broad=bell(a,v,16.69,-33.48,5.61,5.47,-.49)
    delta=relax(v3(dx,dd,dz)*weight[:,None],A,.71,6)
    q=P+padding*low[:,None]+delta*(.73-.39*broad)[:,None]
    rolled=relax(q,A,.71,31)
    meet=bell(a,v,17.76,-35.21,3.81,4.26,-.55)
    roundness=.86*meet+.43*bell(a,v,14.73,-33.61,3.58,3.32)
    q+=clip(roundness,0.,.94)[:,None]*(rolled-q)
    bridge=bell(a,v,16.89,-30.71,3.51,4.06,-1.29)
    dx=s*(.49*bridge-.51*meet)
    dd=.63*bridge-.62*meet+.29*bell(a,v,13.62,-35.81,2.61,3.)
    dz=.31*meet-.93*ga(a,2.4,6.14)*ga(v,-34.4,5.32)
    m['verts']=q+relax(v3(dx,dd,dz)*ramp(v,-44.,-40.1)[:,None],A,.64,3)
