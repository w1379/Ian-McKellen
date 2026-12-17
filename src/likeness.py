"""Final larger plane refinements from the supplementary portrait study.
All formulae act on local tissue. The current camera never enters this file.
"""
from anatomy import *
def alar(m,A):
    from sculpt import relax
    p=m['verts'];x,d,z=p.T
    u,v=m['uv'].T
    b=abs(u);s=np.sign(x);a=abs(x)
    # Rotate each flared opening about the long axis of its nostril and
    # let the posterior floor descend into the shallow basin over the lip.
    xaxis=18.87-.662*(a-12)+.34*s
    dist=d-xaxis
    rise=z+44.51
    side=ramp(b,3.94,10.49)*ramp(b,20.46,15.64)
    roof=ramp(v,-25.,-34.85)
    root=ramp(v,-51.6,-44.3)
    weight=side*root*roof*ramp(d,6.,10.)*ga(dist,0.,12.26)
    angle=(.441+.034*s)*weight
    dd=dist*(cos(angle)-1.)-rise*sin(angle)
    dz=dist*sin(angle)+rise*(cos(angle)-1.)
    # Convex roll of the alar rim with the floor receding behind it.
    ca=ga(b,12.73,6.84)*ramp(d,4,11)
    dz+=ca*(.47*ga(v,-38.,5.29)+.52*ga(v,-45.,2.43))
    dd+=ca*(.83*ga(v,-36.4,.97)-.61*ga(v,-43.,2.23))
    dd-=.46*ga(b,14.47,3.11)*ga(v,-44.34,1.56)*ramp(d,6,10)
    dd+=.93*ga(b,17.32,2.84)*ga(v,-35.75,3.05)*ramp(d,6,10)
    dx=s*ga(b,16.41,3.49)*ga(v,-36.1,4.09)*ramp(d,6,10)*.72
    dd-=.54*bell(b,v,20.43,-35.31,1.1,3.2,.56)*ramp(d,2.,9)
    dz-=.57*bell(b,v,17.49,-35.44,2.73,3.85,.79)*ramp(d,6.,12)
    # Alar-facial groove disappears gradually at the superior pole and
    # turns in under the nose from the lateral cheek.
    dx+=.24*s*bell(a,z,25.13,-34.08,4.21,7.81,-1.26)*ramp(d,-3.,6.)
    dd+=.54*bell(a,z,23.67,-36.12,3.46,7.16,-1.17)*ramp(d,-3.,6.)
    dd-=.89*bell(a,z,21.16,-39.66,1.16,2.89,1.69)*ramp(d,1.,4.5)
    dd-=.61*bell(a,z,20.64,-35.17,2.17,4.25,-.19)*ramp(d,0.,4.7)
    # A thicker centre to the pendant lobule, leaning subtly to the right.
    dd+=.71*bell(x,z,-2.34,-40.89,5.14,5.42)*ramp(d,23,29)
    dz-=.38*bell(x,z,1.92,-42.6,5.99,5.43)*ramp(d,21.,29.)
    m['verts']=p+relax(v3(dx,dd,dz),A,.51,2)
def shape(m,A):
    alar(m,A)
    superciliary(m,A)
    periocular(m,A)
    from tarsus import contour
    contour(m,A)
    from cartilage import late
    late(m,A)
    from oblique import adjust
    adjust(m,A)
    from finishing import apply
    apply(m,A)
def superciliary(m,A):
    from sculpt import relax
    p=m['verts'];x,d,z=p.T
    f,k,t=m['feat'].T
    e=abs(f)==1
    a=abs(x);s=np.sign(x)
    eye=1.*(f==1)
    # Ease the leading edge of the lateral fold back into the orbit and
    # sharpen the broken crease below the brow. A narrow platform remains
    # over the anterior tarsus near the centre of the eyelid.
    influence=eye*ramp(k,2.17,4.33)*ramp(k,14.94,10.97)
    plane=bell(t,k,38.28,5.97,5.89,3.39,.03)
    outer=bell(t,k,43.82,5.43,3.28,2.89,-.32)
    ridge=bell(t,k,42.1,5.26,1.97,2.81,-.5)
    bulge=bell(t,k,32.1,5.07,5.95,2.19,-.54)
    inner=bell(t,k,23.91,5.6,3.56,2.2,-.04)
    relief=bell(t,k,27.6,8.94,6.65,1.24,-.16)
    hood=(.13*bulge-1.88*plane-.81*outer+.54*ridge+.17*inner-.61*relief)
    hood+=.64*bell(t,k,32.1,7.8,7.71,2.07,.17)
    hood-=.68*bell(t,k,33.24,9.72,7.24,.98,.18)
    hood-=.53*bell(t,k,41.79,6.74,2.47,.91,-.77)
    hood+=.71*bell(t,k,27.86,10.98,6.47,1.26,.17)
    hood-=.42*bell(t,k,23.1,6.31,1.88,1.86,.68)
    hood-=.66*bell(t,k,20.27,4.22,1.38,1.81,.51)
    hood+=.61*bell(t,k,19.13,4.48,1.14,1.74,.39)
    hood+=.36*bell(t,k,28.13,6.39,3.11,1.3,.32)
    hood-=.49*bell(t,k,34.7,5.49,4.88,.79,-.18)
    # Branches can cross on the surface without a straight, repeating fan.
    for side,cx,slant,band,amp in [(-1,21.17,.48,.48,.47),(-1,24.4,.39,.73,.67),
            (-1,25.8,.8,.43,.32),(-1,30.6,.75,.59,.42),(-1,37.6,-.61,.53,.41),
            (1,20.6,.31,.42,.51),(1,23.8,.46,.58,.57),(1,28.13,-.55,.56,.51),
            (1,29.82,-.41,.41,.24),(1,35.43,.48,.51,.41),(1,43.18,-.46,.47,.47)]:
        u=t-cx-slant*(k-4.67)-.27*sin(k*1.62+cx)
        hood+=(s==side)*amp*(.42*ga(u,.92,band*1.18)-ga(u,0,band))*ga(k,5.56,2.74)
    dd=hood*influence
    dz=(.52*plane-.61*outer-.58*ridge-.51*inner-.27*relief)*influence
    dx=-.59*s*outer*influence
    # Short cell-sized breaks to the silhouette are confined to the drape,
    # sparing the paired edge that seals the eye.
    variation=.11*cos(1.17*t-.57*s)+.08*sin(2.77*t-.48*s)+.05*sin(3.64*t+s)
    dz+=variation*ga(k,3.68,.92)*eye
    dd-=.24*ga(k,1.49,.57)*ga(t,32.,8.56)*(f<0)*e
    dz+=.18*ga(k,2.47,1.31)*ga(t,33.9,10.21)*(f<0)*e
    dd+=.37*ga(k,3.34,2.32)*ga(t,23.33,2.41)*(f<0)*e
    edge=np.where(e,ramp(t,44.57,40.42)*ramp(t,18.66,20.88),1.)
    hood=relax(v3(dx,dd,dz)*edge[:,None],A,.52,2)
    # Resolve most of the pressure while the eye is shut.
    m['verts']=p+hood
    m['blink']-=hood*(.86*eye)[:,None]
def periocular(m,A):
    from sculpt import relax,Brush
    p=m['verts'];x,d,z=p.T
    f,k,t=m['feat'].T
    a=abs(x);s=np.sign(x)
    # Attenuate a few broad planes, retaining local asymmetry.
    softened=relax(p,A,.74,11)
    cheek=bell(a,z,32,-17.81,14.47,7.23,-.36)
    bag=bell(a,z,27,-13.46,6.77,5.16,-.28)
    shield=ramp(d,-35.,-22.)*np.where(abs(f)==1,ramp(k,3.91,8.98),1.)
    mask=(.43*cheek+.21*bag+.207*bell(a,z,6.42,14.46,5.11,7.59))*shield
    m['verts']=mix(p,softened,mask[:,None])
    B=Brush(m)
    # Crossing crow's-feet at different depths. The earliest crease is
    # continuous with the skin draped above the outer corner.
    def score(side,pts,depth,width,shoulder=-1):
        B.line(pts,[.21*depth,-depth,-.88*depth,-.5*depth,-.16*depth],width,side=side,irreg=.12,sharp=.18)
        B.line(pts,[.08*depth,.56*depth,.34*depth,.11*depth],width*1.67,off=width*1.7*shoulder,side=side,irreg=.091)
    for side,paths in [
     (-1,[([(43.,4.4),(44.8,1.4),(45.63,-2.38),(46.77,-4.41),(50.54,-4.16),(53.27,-3.22)],.76,.58),
          ([(42.1,-3.36),(46.7,-6.37),(48.82,-7.38),(52.37,-7.14),(56.5,-5.4)],.82,.73),
          ([(39.4,-7.18),(43.49,-8.57),(46.37,-8.06),(49.06,-8.68),(53.7,-11.4)],.61,.53),
          ([(39.55,-10.7),(44.14,-10.92),(48.3,-13.28),(51.35,-16.2),(51.4,-18.9)],.84,.72),
          ([(20.1,-3.71),(25.88,-6.61),(32.34,-7.32),(38.44,-6.55),(41.,-6.68)],.59,.52),
          ([(18.33,-10.07),(22.3,-14.71),(25.19,-17.04),(31.3,-20.24),(36,-22.38)],.81,.74)]),
     (1, [([(40.8,6.41),(42.73,4.16),(43.12,1.35),(44.6,-1.23),(46.51,-4.57),(48.81,-7.6)],.94,.71),
          ([(42.8,9.15),(44.16,6.75),(45.75,2.74),(46.72,.1),(48.77,-2.46),(50.2,-5.43)],.58,.51),
          ([(43.35,-4.73),(46.77,-6.4),(48.76,-8.6),(51.9,-10.27),(54.89,-10.6)],.89,.53),
          ([(41.17,-5.21),(44.16,-7.27),(47.7,-10.27),(48.66,-12.55),(50.88,-16.3)],.86,.71),
          ([(45.2,-8.68),(46.52,-10.47),(46.1,-12.95),(46.61,-15.79),(50.13,-19.69)],.48,.53),
          ([(21.88,-5.94),(25.21,-6.32),(30.41,-8.56),(36.7,-8.54),(41.3,-6.65)],.47,.51),
          ([(21.4,-13.54),(24.1,-17.31),(28.73,-20.76),(36.29,-22.63),(39.54,-23.03)],.64,.76)])]:
        for pts,d,w in paths:score(side,pts,d,w)
    for side in (-1,1):
        score(side,[(9.22,23.37),(10.4,19.66),(12.04,16.71),(13.2,13.07),(16.1,11.49),(19.4,10.65)],.87,.64)
        score(side,[(21.1,2.7),(20.14,3.85),(19.3,6.41),(16.6,8.87),(15.32,10.83)],.53,.52)
        score(side,[(21.61,18.12),(26.19,20.99),(34.94,22.19),(39.58,22.41),(47.1,17.53)],.61,.62,1)
    B.stamp(10.98,14.46,4.82,6.41,.84,-.27)
    B.stamp(14.46,13.88,4.57,4.1,.58,.18,-1)
    B.stamp(5.65,12.8,1.8,3.31,-1.01,-.34,1)
    B.stamp(34.71,-20.74,5.71,3.31,.72,0.,-1)
    B.stamp(27.04,-16.41,6.11,4.18,.72,-.17,-1)
    B.stamp(33.14,-17.67,7.93,3.06,.53,-.21,1)
    B.stamp(26.01,-13.95,4.37,4.78,.52,-.16,1)
    B.stamp(30.32,-10.98,10.02,2.46,.37,-.11)
    B.flush(.53)
    D=np.zeros_like(p);D[B.ix]=B.mod
    D*=np.where(abs(f)==1,ramp(k,4.27,7.13),1.)[:,None]
    m['verts']+=relax(D,A,.44,2)
