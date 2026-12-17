"""Coupled action sculpts. All targets act directly on the same skin cage.
Their weights are transparent arithmetic functions of the primary controls.
"""
from anatomy import *
from sculpt import Brush

def drawing(m,side,strokes):
    b=Brush(m)
    for path,w,h,shoulder in strokes:
        b.line(path,[-.46*h,-h,-.93*h,-.67*h,-.29*h],w,side=side,sharp=.23)
        b.line(path,[.13*h,.57*h,.54*h,.15*h],1.48*w,off=w*shoulder*1.53,irreg=.076,side=side)
    b.flush(.43)
    out=np.zeros_like(m['verts'],dtype=float)
    out[b.ix]=b.mod
    return out

def targets(m,side,setkey):
    V=m['verts'].astype(float)
    x,d,z=V.T;h=side*x
    f,k,t=m['feat'].T
    eyelid=abs(f)==1
    lower=(f==-1)&(h>0)
    upper=(f==1)&(h>0)
    mouth=abs(f)==2
    is_eye=eyelid&(h>0)
    def e(a,b,c,d,lean=0):return bell(h,z,a,b,c,d,lean)
    mask=ramp(h,-6.,7.)*ramp(d,-39,-18)*ramp(h,63.,50.)*ramp(z,51.,27.)
    hide=np.where(eyelid,ramp(k,2.6,10.55),1.)
    soft=mask*hide
    # Squeeze. The closure line bows upward, in contrast to relaxed blinking.
    # All inner supports carry exactly the same delta on both joined margins.
    tarsus=is_eye*ramp(k,-5.92,-1.75)*ramp(k,14.8,5.7)
    inside=ga(t,27.4+.54*side,6.35)
    centre=ga(t,32.35,11.11)
    dome=2.59*centre+.85*inside+.64*ga(t,20.9,5.98)
    dome-=.15*cos(.71*t+.4*side)*ga(t,30.84,11.)
    dz=dome*tarsus
    dd=(.35*centre+.17*inside)*tarsus
    dx=-side*.39*ga(t,40.46,6.43)*tarsus
    cheek=lower*ga(t,34.21,9.93)*ramp(t,44.36,39.51)*ramp(t,19.28,23.43)
    full=cheek*ramp(k,.64,3.34)*ramp(k,13.7,8.2)
    dd+=full*(1.23*ga(k,5.39,1.52)-.48*ga(k,3.26,1.04)-.34*ga(k,7.62,.84))
    dz+=full*(.57*ga(k,6.74,2.39)+.94*ga(k,9.76,3.29))
    tissue=upper*ramp(k,1.85,3.86)*ramp(k,12.6,9.8)*ga(t,32.,10.7)*ramp(t,43.7,39.)
    dd+=tissue*(.43*ga(k,4.7,1.69)-.47*ga(k,6.84,1.29))
    dz-=tissue*.53*ga(k,7.98,3.42)
    setkey('Squeeze',v3(dx,dd,dz),passes=5)

    # Compression of the infraorbital bag by the raised cheek. Lateral folds
    # follow a connected fan, not parallel straight lines across the temple.
    malar=e(34.13,-22.86,18.14,12.49,.13)
    infra=e(31.56,-15.98,15.22,7.36,-.24)
    temple=e(47.6,-4.36,11.33,9.72,.07)
    edge=e(47.12,-6.13,9.42,4.52,-.04)
    dz=1.36*malar+1.16*infra+.63*temple
    dx=side*(.45*malar-.68*temple-.31*edge)
    dd=.72*malar+.49*infra+.53*temple
    bulge=v3(dx,dd,dz)*soft[:,None]
    crow=[
       ([(40.91,-3.43),(44.7,-5.06),(47.41,-5.52),(50.8,-4.78),(54.86,-3.01),(57.93,-2.94)],.62,.73,1),
       ([(42.37,-5.36),(45.16,-7.1),(49.15,-7.92),(52.46,-7.39),(56.1,-6.68)],.67,.91,-1),
       ([(40.91,-9.22),(44.31,-10.37),(47.61,-11.),(51.9,-13.8),(55.1,-14.46)],.64,.79,-1),
       ([(21.64,-9.19),(23.7,-11.48),(29.2,-13.82),(34.4,-14.17),(39.13,-12.91),(44.1,-12.97)],.61,.55,-1),
       ([(21.77,-13.46),(24.34,-15.93),(29.48,-18.53),(34.8,-20.91),(38.64,-21.89),(43.11,-21.78)],.76,.88,1),
       ([(23.81,-15.34),(29.17,-19.4),(33.38,-21.91),(37.84,-23.83),(40.96,-23.14)],.48,.51,-1)]
    if side<0:
        crow[2]=([(42.63,-8.93),(46.4,-10.81),(49.96,-11.48),(53.82,-11.84),(56.9,-12.76)],.69,.78,1)
        crow[3]=([(18.77,-8.29),(23.88,-9.55),(31.5,-12.58),(36.37,-13.14),(41.29,-12.68),(45.76,-13.66)],.53,.74,-1)
        crow[4]=([(19.82,-10.75),(23.06,-15.11),(26.75,-17.74),(31.47,-19.67),(36.18,-20.21),(41.66,-22.56)],.82,.95,1)
    marks=drawing(m,side,crow)
    bulge+=marks*np.where(eyelid,ramp(k,3.76,6.31),1.)[:,None]
    setkey('Malar',bulge,passes=3)

    # When the brow comes down over an open eyelid the entire fold rolls
    # forward. Leave a finite layer of tissue on both sides of the sulcus.
    hood=upper*ramp(t,18.46,23.13)*ramp(t,44.44,39.26)*ramp(k,2.16,4.51)
    turn=-.48*ga(k,5.53,2.31)+.38*ga(k,10.06,2.71)
    browpush=2.53*ramp(h,13.7,22.24)*ramp(h,48.6,37.36)*ramp(d,-28.,-11.)*ramp(z,27.,14.)
    browpush*=np.where(eyelid,ramp(k,7.16,12.67)*upper,ramp(z,7.7,13.1))
    dl=.36*ga(k,7.36,2.05)+.93*ga(k,12.13,2.87)
    setkey('HoodRoll',v3(side*.44*ga(k,9.22,3.66)*hood,dl*hood,turn*hood+browpush),passes=5)

    # Eyebrow heads turn obliquely inward. The pressure turns back at the
    # glabellar trough, splaying over the corrugator and the root of the nose.
    knot=e(13.19,14.43,8.12,8.48,.21)
    fold=e(23.66,11.83,10.93,5.56,.36)
    root=e(6.46,5.87,7.61,5.87,.16)
    marks=drawing(m,side,[
        ([(7.63,28.6),(6.18,23.85),(5.71,19.73),(5.87,15.37),(6.73,12.46),(9.84,10.16),(13.53,10.09)],.89,.94,1),
        ([(10.93,22.16),(10.27,18.37),(11.67,14.31),(14.37,12.49),(19.34,11.38)],.58,.75,-1),
        ([(10.74,5.97),(13.65,6.73),(16.66,8.47),(18.9,10.75),(21.48,13.41)],.53,.66,1),
        ([(16.6,7.94),(21.97,8.16),(26.63,10.34),(31.34,12.53),(34.14,12.79)],.82,.95,-1),
        ([(0.45,6.87),(3.4,6.7),(7.8,5.95),(10.78,5.11),(13.62,5.2)],.61,.63,-1)])
    dx=-side*(.76*knot+.47*fold)
    dd=1.02*knot-.32*fold+.66*root
    dz=-.33*fold-.81*knot+.53*root
    setkey('Knot',v3(dx,dd,dz)*soft[:,None]+marks*hide[:,None],passes=3)

    # Oblique scrunch on either side of the nose and shortened sidewall.
    nose=e(11.48,-17.86,7.74,8.51,-.13)
    upper=e(20.53,-28.13,8.79,9.04,-.49)
    marks=drawing(m,side,[
        ([(5.12,-4.12),(8.7,-6.59),(12.7,-10.36),(15.27,-14.87),(16.41,-18.31)],.68,.66,1),
        ([(4.11,-8.27),(7.42,-10.23),(9.61,-12.03),(11.26,-16.15),(12.9,-19.82)],.66,.95,-1),
        ([(11.86,-5.41),(15.56,-5.7),(17.52,-6.93),(19.32,-9.32),(21.94,-11.43)],.7,.61,1),
        ([(14.3,-20.33),(15.32,-23.29),(18.71,-26.79),(21.12,-33.6)],.97,.73,-1)])
    setkey('Scowl',v3(side*.44*upper,.61*nose+1.12*upper,.83*nose+.74*upper)*soft[:,None]+marks*hide[:,None],passes=3)
