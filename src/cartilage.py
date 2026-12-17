"""Lobular volume, scroll and infra-alar groove.
Read the nose as two joined convex surfaces, with the outer crus
turning back into the cheek long before the tip reaches the sill.
"""
from anatomy import *
def late(m,A):
    from sculpt import relax
    P=m['verts']
    u,v=m['uv'].T
    x,d,z=P.T
    a=abs(u);side=np.sign(x)
    upper=ramp(v,-41.7,-34.11)
    field=ramp(d,-1.64,6.2)*ramp(v,-57.,-48.)*ramp(v,-4.,-14.)
    # Increasing curvature on the dorsal plane does not require a new
    # silhouette at the radix. Use the same longitudinal knots on both sides.
    b1=bell(a,v,7.3,-26.7,5.46,7.91,.28)
    cap=bell(a,v,9.6,-30.56,4.73,5.63,.16)
    dome=bell(a,v,2.66,-27.82,6.1,8.63)
    vault=bell(a,v,6.4,-21.59,6.96,6.2,.26)
    tip=ramp(d,11.1,18.)*upper
    dx=side*(.58*cap+.34*dome+.57*b1+.51*vault)*tip*ramp(a,0.,4.4)
    dx+=.34*cap*tip-.34*bell(a,v,3.2,-34.9,7.46,7.34)
    dd=(1.31*b1+1.35*cap+.44*dome+.78*vault)*tip
    dd+=(.51*side+.21)*cap
    dd-=.49*bell(a,v,3.31,-34.67,4.17,5.56)*tip
    dz=.64*bell(a,v,4.,-31.,8.36,6.89)*upper
    dz-=.27*cap+.17*bell(a,v,7.7,-34.62,3.,2.16)
    # Full outer lobe hangs below the junction, more so on his right.
    # An S-shaped, interrupted furrow runs around its peripheral attachment.
    rim=ga(a,16.84,3.33)
    outer=bell(a,v,17.59,-35.42,3.65,5.88,-.62)
    alar=bell(a,v,17.39,-31.6,3.35,4.86,-.75)
    scroll=ga(a,13.48+.19*(v+32),1.91)*ga(v,-33.,4.99)
    dd+=1.61*outer+.46*alar-1.36*scroll
    dd+=.44*bell(a,v,20.06,-37.4,1.71,2.36,.07)
    dx+=side*(1.04*outer+.48*alar-.51*scroll)
    dz-=(1.21-.45*side)*outer+.41*rim*ga(v,-39.11,2.79)
    # The upper alar edge vanishes gradually into the soft sidewall.
    groove=ga(a,20.82-.071*(v+34.73)**2,1.59)*ga(v,-32.1,7.13)
    dd-=1.47*groove
    dx-=side*.91*groove
    dd-=.67*bell(a,v,20.19,-40.26,2.71,1.37,.94)
    dz-=.59*bell(a,v,19.16,-38.93,2.29,2.17,.79)
    dd+=1.04*bell(a,v,24.47,-32.14,4.07,9.64,-1.17)
    dd+=.95*bell(a,v,22.96,-42.71,5.1,7.1,-1.1)
    # Air inlet rolls up under the overhang. Tuck in the posterior wall to
    # break the smooth transition from the nostril into the upper lip.
    aperture=ga(a,11.41+.31*side,4.34)
    inner=ga(a,13.47,5.41)
    dz+=.61*aperture*ga(v,-36.29,1.8)
    dz-=.58*inner*ga(v,-42.53,2.25)
    dd+=.57*aperture*ga(v,-35.17,2.66)
    dd-=1.23*inner*ga(v,-42.61,2.18)
    dd-=.7*rim*ga(v,-42.49,1.17)
    dx+=.21*side*aperture*ga(v,-36.87,3.76)
    # Skin remains mobile and thicker in the rolls than in the grooves.
    delta=v3(dx,dd,dz)*field[:,None]
    m['verts']=P+relax(delta,A,.61,4)
