"""Lid table, preseptal fat and junction with periorbital tissue.
Distances are millimetres in the head's rest coordinate system. No camera dependency.
"""
from anatomy import *

def contour(m,A):
    from sculpt import relax
    P=m['verts']
    f,k,t=m['feat'].T
    x,d,z=P.T
    side=np.sign(x)
    on=abs(f)==1
    upper=f==1
    left=side>0
    anter=ramp(k,-5.94,-.87)
    fold=ramp(k,12.2,5.2)
    ink=anter*fold*on
    centre=ramp(t,18.37,23.1)*ramp(t,44.81,41.8)
    # The fulcrum of the temporal bundle is not the same on the two sides.
    # The lateral commissure rides rather high on the sitter's left.
    lateral=ga(t,44.36,6.71)*(.61+left*.73)
    medial=ga(t,19.,3.81)*(.17+left*.37)
    slant=(.17+.49*left)*ga(t,31.68,12.3)
    carrier=(lateral+medial+slant)*ink
    deck=ga(t,31.49,4.77)
    down=-.44*deck+.16*ga(t,25.4,2.3)+.11*ga(t,40.83,3.3)
    down+=.13*left*ga(t,34.9,5.61)-.24*(~left)*ga(t,29.06,4.5)
    up=.32+.09*ga(t,34.1,7.3)+left*(.15+.36*ga(t,24.2,2.8)+.22*ga(t,38.7,6.7))
    # The inner canthal angle is tucked behind the skin rising from the nose.
    # It is the nasal fold, rather than a painted stripe, that interrupts the rim.
    inner=ramp(k,-1.35,.72)*ramp(k,9.66,5.32)*on
    lower=(f==-1)
    lift=np.where(upper,down,up)*centre*ink
    drape=upper*on*ramp(k,1.36,3.72)*ramp(k,10.8,6.37)
    # Loose skin slopes more steeply immediately above the temporal attachment.
    ledge=.47*ga(t,35.4,6.16)+.22*ga(t,39.71,3.42)
    lidfold=.47*ga(t,24.54,1.72)+.19*ga(t,40.66,1.81)
    lift+=drape*centre*(ledge*ga(k,3.82,1.52)-lidfold*ga(k,5.11,1.86))
    tip=bell(t,k,21.52,3.83,2.63,1.78,-.18)*upper*inner
    lift-=.67*tip
    # The outer pad sits just above, and slightly anterior to, the lash line.
    dx=side*(.38*ga(t,18.35,3.6)*ink+.57*tip)
    dd=inner*(1.12*ga(t,19.22,2.81)*ga(k,3.41,2.27)+.71*ga(t,22.62,1.76)*ga(k,3.82,1.27))
    dd+=.51*tip
    dd+=upper*(.37*ga(k,.91,.78)-.22*ga(k,1.96,.59))*centre*anter
    dd+=drape*centre*(.32*ga(t,30.71,5.32)*ga(k,5.7,1.72)
                           -.64*ga(t,37.1,5.27)*ga(k,3.9,1.88)
                           +.51*ga(t,39.81,4.11)*ga(k,6.53,1.89))
    # Sclerotarsal roll. An irregular shelf crossing the inferior limbus.
    lip=lower*centre*anter*ramp(k,6.87,4.34)
    dd+=lip*(.42*ga(k,1.21,.85)+.39*ga(k,2.04,.66)-.34*ga(k,3.97,1.11))
    dd+=lip*(.32*sin(t*.56+side)*ga(k,2.46,1.41))
    lift+=lip*(.15*ga(k,1.06,.66)-.11*ga(k,2.93,.92))
    # Calculate the depth offset where the inner face of each plate sits on
    # the spherical part of the globe. Keep the two inside edges coupled.
    move=lift+carrier
    dc=globe(np.hypot(abs(x)+dx*side-32,z+move+.28*side))-globe(np.hypot(abs(x)-32,z+.28*side))
    dc=clip(dc,-.61,.66)*on*ramp(k,5.27,1.32)*ramp(abs(t-32.),11.84,8.31)
    delta=relax(v3(dx,dd+dc,move),A,.48,2)
    # At closure the entire rim glides up together. Most of the folds flatten.
    closed=carrier+(.74*up+.26*down)*ink*centre
    closed_dd=dd*(.42+lower*.18)*ramp(k,-.09,.83)
    post=relax(v3(.62*dx,closed_dd,closed),A,.49,2)
    m['verts']=P+delta
    m['blink']+=post-delta
