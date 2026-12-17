"""Sparse height observations on the procedural mesh, before the final modelling passes.
The entries are scalar observations. The normal, extent and vertex location are
computed here from the live shape. There are no camera projections or photos.
"""
from anatomy import *

def field(m,filename,key):
    with np.load(Path(__file__).with_name(filename),allow_pickle=False) as f:
        if len(m['verts'])!=int(f['count']):
            raise ValueError('Measurement indices require the original vertex order and pitch.')
        bank=f[key]
        values=np.zeros((len(m['verts']),*bank.shape[1:]),bank.dtype)
        values[f['index']]=bank
        return values

def allowed(x,d,z,tag):
    ax=abs(x)
    eye=ramp(((ax-32.5)/16.4)**2+((z+.65)/6.16)**2,.96,2.43)
    brow=1-.98*bell(ax,z,35.74,18.79,15,5.74,.1)
    lip=1-ramp(ax,32,26)*ga(z,-71.44,7.81)
    nasal=1-ramp(ax,24.3,16)*ga(z,-44,8.4)
    return eye*brow*lip*nasal*ramp(ax,64,51)*ramp(z,50,37)*ramp(z,-116,-99)*ramp(d,-42,-23)*(tag==0)
def observed(m):
    P=m['verts'];N=normals(m)
    x,d,z=P.T
    a=abs(x)
    weight=allowed(x,d,z,m['tag'])*ramp(N[:,1],.04,.68)
    h=field(m,'measured.npz','height')*weight
    extent=.84+.64*bell(a,z,42,-22,20,25)+.25*bell(a,z,13,16,16,15)+.25*bell(a,z,10,-86,40,18)
    dis=h*extent
    return N*dis[:,None]
