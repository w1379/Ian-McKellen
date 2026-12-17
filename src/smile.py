"""The advancing cheek and the two turns of the nasolabial fold.
This is a secondary response to a combination of pulls, not a rest crease.
"""
from anatomy import *
def fan(m,side,setkey):
    P=m['verts'].astype(float)
    x,d,z=P.T
    h=side*x
    u,v=m['uv'].T
    u=u*side
    f,k,t=m['feat'].T
    # The outer face of the nasolabial groove rises high around the wing of
    # the nose, lower by the corner of the mouth and broader on the left.
    crest=PchipInterpolator([-92.,-80.,-72.,-67.,-62.,-56.,-52.,-47.,-42.,-37.,-31.,-25.,-8.],
       [31.21,34.87,35.76,35.08,33.61,31.06,28.75,26.39,24.12,22.28,20.68,19.38,18.58])(clip(v,-92.,-8.))
    shoulder=crest+.29*side+.17*sin(.54*v+.75*side)+.079*cos(.88*v-.71)
    weight=ramp(v,-22.,-42.)*ramp(v,-89.,-65.8)*ramp(u,58.,47.)*ramp(u,13.,22.)*ramp(d,-38.,-12.)
    sidewall=np.where(abs(f)==2,ramp(k,2.43,9.19),1.)
    weight*=sidewall
    r=u-shoulder
    width=1.06+.26*ga(v,-47.,7.)+.35*ga(v,-69.,8.)
    cut=ga(r,-.84,width*1.86)
    rise=ga(r,4.27,4.52+.86*ga(v,-55.,11.))
    swell=ga(r,6.49,9.67)
    inner=ga(r,-4.93,3.53)
    # The upper part of the pad moves forward and partly covers the tighter
    # fibres beneath it as the commissure retracts.
    amount=1.+.16*ga(v,-51.5,9.7)-.24*ga(v,-33.8,5.57)
    dx=side*(-.37*rise-.34*swell-.22*cut+.16*inner)
    dd=amount*(2.69*rise+1.61*swell-1.35*cut+.54*inner)
    dz=.72*swell+.28*rise+.53*inner-.36*cut
    # A second shorter fold from the malar hollow and the oral commissure.
    line=r-5.72+.219*(v+60.4)+.25*sin(.46*v+side)
    spot=ga(v,-67.8,12.7)
    dd-=spot*.78*ga(line,.8,.93)
    dd+=spot*.74*ga(line,2.53,1.56)
    # The same pull shortens the alar sidewall and broadens the ala. A
    # small descent of the central lobe is distinct from movement of its base.
    wing=bell(h,z,18.63,-40.67,7.32,8.21,.18)*ramp(d,-4.,9.)
    pouch=bell(h,z,34.24,-27.6,16.1,12.7,.23)*ramp(d,-36.,-15.)*ramp(h,54.,44.)
    nares=bell(h,z,11.39,-43.47,7.1,4.55,.13)*ramp(d,13.,23.)
    tip=bell(h,z,0.,-39.18,12.33,10.14)*ramp(d,20.,28.)*ramp(h,-11.,11.)
    slip=ramp(z,-12.,-23.)
    field=v3(dx,dd,dz)*weight[:,None]
    field+=v3(side*(.85*wing+.29*pouch+.46*nares),
               .63*wing+1.23*pouch+.88*tip+.21*nares,
               .84*wing+1.02*pouch-1.64*tip-.23*nares)*slip[:,None]
    setkey('Zygoma',field,passes=5)
