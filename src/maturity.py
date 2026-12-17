"""Small-plane refinement. The hood lives on a rolled, non-projectable sheet.
Use intrinsic ring coordinates there, world coordinates on the bridge, cheeks
and the outer nasal cartilage. Values are physical millimetres.
"""
from anatomy import *
def cartilage(P):
    x,d,z=P.T
    a=abs(x)
    s=np.sign(x)
    # Back of the nostril is carried intact by this low-frequency warp.
    support=ramp(d,9.5,19.8)
    ala=ramp(d,3.1,13.7)
    over=ga(z,-43.7,6.84)*support
    dx=-.49*bell(x,z,-1.4,-35.83,15.38,10.41)*support
    dx+=s*(.63*bell(a,z,7.37,-41.4,6.53,6.29)*support-.61*bell(a,z,19.44,-40.63,4.01,5.87)*ala)
    dx-=.27*bell(x,z,3.88,-45.4,4.36,4.76)*support
    dz=over*(.22*ga(a,0,3.27)-1.81*ga(a,7.64,3.37)-.48*ga(a,11.28,3.73))
    dz+=.39*bell(x,z,10.33,-40.14,4.89,4.62)*support
    dz-=.42*bell(x,z,-12.81,-39.46,4.24,5.33)*support
    dz-=.17*bell(a,z,14.94,-39.4,4.19,4.71)*ala
    dz+=.61*bell(a,z,20.43,-43.28,4.13,3.68)*ala
    hump=.81*bell(a,z,8.14,-40.6,5.46,5.21,.25)+.62*bell(a,z,4.07,-43.04,7.84,4.63,.08)
    hump-=.27*bell(x,z,-3.26,-38.57,2.63,4.15,.35)
    hump+=.47*bell(x,z,-5.89,-37.14,3.64,6.8,-.37)-.29*bell(x,z,1.15,-36.14,2.32,5.37,.45)
    hump+=.24*bell(x,z,2.71,-42.12,2.84,2.92)
    hump+=.41*bell(a,z,11.6,-31.24,4.86,9.48,-.67)
    dd=hump*support
    dd-=.51*bell(a,z,16.13,-34.18,1.73,3.02,-1.42)*ala
    dd+=.67*bell(a,z,18.2,-38.7,2.51,4.52,-1.13)*ala
    dd-=.49*bell(a,z,19.81,-31.64,1.41,4.76,-1.14)*ala
    dd-=.24*bell(a,z,12.71,-36.48,1.26,4.36,1.32)*support
    # Side walls, two slight bends to the dorsal line.
    root=ramp(d,-2.87,8.86)
    dd-=.67*bell(x,z,-7.19,-16.31,4.67,7.51,.61)*root
    dd+=.45*bell(x,z,1.87,-19.72,4.47,6.21,.39)*root
    dd-=.32*bell(x,z,-2.86,-27.67,5.26,3.73,-.37)*root
    dd-=.39*bell(x,z,1.2,1.6,7.96,1.03,-.01)*root
    dd+=.91*bell(x,z,.64,6.17,5.47,2.77,.08)*root
    dd-=.51*bell(x,z,-.67,4.41,6.96,.71,.15)*root
    return v3(dx,dd,dz)
def soffit(P,feat,N,closed=False):
    # Work on strips of the rolled upper and lower tarsus. Allowing tissue to
    # stack over the crease at a glancing angle is critical to this particular lid.
    idx=np.flatnonzero(abs(feat[:,0])==1)
    f,k,t=feat[idx].T
    x,d,z=P[idx].T
    a=abs(x)
    s=np.sign(x)
    mobile=(1.-ramp(k,11.46,15.89))*ramp(k,-5.93,-1.)
    corner=ga(a,44.91,3.69)*ga(z,-2.13,4.57)
    inner=ga(t,18.4,3.41)*ga(z,-1.65,3.72)
    dx=s*(.92*corner-.47*inner)*mobile
    dz=mobile*(-.84*corner-.29*inner)
    dd=mobile*(.57*corner-.31*inner)
    mask=ramp(k,1.41,3.63)*ramp(k,15.96,11.58)
    # Lateral folds cascade down beyond the outer angle, asymmetrically.
    mantle=ga(a,41.5,5.24)*ga(k,4.92,3.95)*(f>0)
    central=ga(t,34.61,6.43)*ga(k,4.12,2.37)*(f>0)
    temple=ga(a,46.71,4.29)*ga(z,-2.6,5.16)
    shade=(1.-.51*closed)
    dd+=mask*(1.38*mantle+.67*central+1.07*temple)*shade
    dz+=mask*(-.63*mantle-.52*central-1.29*temple)*shade
    dx+=s*mask*(.57*mantle+.29*central)
    # The medial hood is asymmetric, and has a distinct downturned spur.
    canthus=ga(t,22.08,3.98)*ga(k,4.24,2.94)*(f>0)
    dd+=mask*(.92*canthus+.69*ga(a,25.17,4.82)*ga(k,5.38,2.38)*(f>0))*shade
    dz+=mask*(-.87*canthus+.37*ga(t,26.92,3.85)*ga(k,4.23,2.91)*(f>0))*shade
    # Narrower double meibomian roll, tuck the skin inward beyond the rim.
    rim=(f<0)*ga(t,32,11.53)*ramp(k,.19,1.07)*ramp(k,5.76,3.1)
    dd+=rim*(-.29*ga(k,2.8,.63)+.24*ga(k,1.21,.69))
    dz+=rim*(.19*ga(k,1.8,1.71))
    # Dense, broken radial fissures above the lashes.
    dusk=ramp(k,2.34,3.98)*ramp(k,12.52,8.3)*(f>0)
    r=np.random.default_rng(312017)
    lines=np.zeros(len(x))
    for side in [-1,1]:
        for j,mid in enumerate(np.array([18.8,21.34,22.99,24.23,25.74,27.59,28.8,30.73,32.41,34.3,36.28,37.7,40.5,42.57,43.29,44.45,46.2])):
            width=r.uniform(.23,.62)
            centre=r.uniform(4.22,6.54)
            span=r.uniform(1.5,3.66)
            q=k-centre
            start=mid+r.uniform(-.63,.63)
            slope=.357*(mid-33)/6.-.09*side+r.normal(0,.31)
            fold=a-(start+slope*q+r.uniform(-.07,.11)*q*q+.23*sin(1.57*q+mid))
            depth=r.uniform(.16,.41)
            if j in [1,2,6,11,15]:depth*=1.43
            field=-ga(fold,0,width)+.41*ga(fold,-width*1.55,width*1.19)
            lines+=(s==side)*depth*field*ga(k,centre,span)
    lines+=.21*ga(a,31,9.57)*ga(k,4.19,.71)*sin(a*2.45+.84*s)
    lift=(.51*ga(a,23.94,2.16)*ga(k,4.49,1.49)-
          .53*ga(a,25.27+.29*(k-5.31),.91)*ga(k,5.72,2.15)+
          .36*ga(a,37.56,3.31)*ga(k,5.58,1.21))
    height=dusk*(.66*lines+.76*lift)*(1.-.55*closed)
    # Measured creases below the medial corner extend toward the tear trough.
    roll=ramp(k,2.64,4.61)*ramp(k,14.93,10.53)*(f<0)
    lower=ga(k,5.8+.27*(a-32)+.29*sin(.68*a+s),.63)
    fold=ga(k,8.15+.28*(a-32)+.21*sin(.84*a),.82)
    lower2=ga(k,6.77-.33*(a-26)-.22*sin(.69*a),.62)
    height+=roll*(ga(a,30,8.5)*(.31*fold-.46*lower)-.38*ga(a,25,5.1)*lower2)
    height+=roll*.11*sin(.97*a+s)*sin(k*1.55+.61*a)
    hnorm=mix(N[idx],np.broadcast_to([0.,1.,0.],N[idx].shape),.38)
    hnorm*=ramp(N[idx,1],-.54,.36)[:,None]
    delta=np.zeros_like(P)
    delta[idx]=v3(dx,dd,dz)+height[:,None]*hnorm
    return delta
def midface(P,feat):
    x,d,z=P.T
    s=np.sign(x)
    a=abs(x)
    f,k,t=feat.T
    cover=np.where(abs(f)==1,ramp(k,1.94,6.14),1.)
    # The medial and lateral fat pads break into two arcs with a sloping
    # malar saddle. Do not draw a continuous channel from nose to temple.
    def b(x0,z0,w,h,l=0):return bell(a,z,x0,z0,w,h,l)
    fade=cover*ramp(d,-39,-22)
    drop=-16.1-1.31*s-.23*(a-32)
    turn=(.5+.5*s)
    dd=(-1.21*ga(z,drop,5.24)+.72*ga(z,drop-4.43,1.39))*ga(a,31.4,12.01)
    dd+=.66*b(29.3,-23.9,10.89,4.13,-.2)-.54*b(35,-18.56,6.87,2.73,-.24)*turn
    dd+=.47*b(25.34,-11.57,5.14,3.18,-.38)-.28*b(40,-14.,4.62,5.41,-.28)
    dd+=.86*b(40,-19.26,3.07,2.73,-.58)*(1.-turn)
    dd+=.91*b(47.35,-4.27,4.54,7.04,-.84)
    dd-=.66*b(40.28,-9.97,4.09,3.17,.69)
    dd+=.58*b(43.13,-8.3,4.04,2.51,.74)
    dd-=.52*b(29.14,-8.08,4.66,1.27,-.14)
    dd+=.56*b(44.7,-6.74,6.01,.79,.4)
    dd-=.59*b(48.21,-10.82,3.71,1.66,-.41)
    dd+=1.04*b(26.21,-35.2,8.24,12.87,-.81)
    dd-=.99*b(21.21,-34.67,1.92,7.93,-1.6)
    dd-=.68*b(18.9,-26.04,1.12,4.47,-1.16)
    dd+=.39*b(18.44,-29.4,2.84,4.31,-.75)
    dd+=.63*b(20.81,-46,6.74,3.93,-.94)
    dd-=.82*b(37.31,-29.67,4.04,9.66,.64)
    dd+=.53*b(41.43,-30.4,3.66,7.04,-.88)
    dd+=.51*b(35.54,-43.51,5.13,9.17,-.78)
    dz=.32*b(31.76,-18.13,5.5,4.68,-.31)-.38*b(26.53,-15.31,6.18,5.74,-.76)
    dz+=.5*b(31.88,-11.25,6.06,4.34,.19)*(1.-turn)
    return v3(0.,dd,dz)*fade[:,None]
def apply(m,A):
    from sculpt import relax
    P=m['verts'].astype(float)
    T=m['feat']
    N=normals(m)
    common=cartilage(P)+midface(P,T)
    for which in (0,1):
        p=P+which*m['blink']
        q=soffit(p,T,N,which)
        delta=relax(common,A,.42,2)+relax(q,A,.47,2)
        if which==0:
            target=P+delta
        else:
            m['blink']=p+delta-target
    x,d,z=P.T
    a=abs(x)
    # Relax pressure peaks on the convex tip while protecting both port rims.
    from scipy.ndimage import gaussian_filter1d
    u,v=m['uv'].T
    ux=abs(u)
    tip=ga(a,0,16.8)*ga(z,-41.1,8.9)*ramp(d,15.1,25.6)
    tip*=ramp(v,-38.71,-34.54)*ramp(a,21.,12.36)
    chin=bell(a,z,7,-97,25,13)*ramp(d,-12,3)*ramp(z,-81,-90)
    cheeks=ramp(d,-33,-16)*bell(a,z,33,-36,14,14)
    smooth=relax(target,A,.81,21)
    weight=.84*tip+.49*chin+.17*cheeks
    target=mix(target,smooth,weight[:,None])
    m['verts']=target
