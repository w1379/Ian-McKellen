"""Mid-frequency skin relief on the same anatomical chart as the pigment.
The field is in millimetres. Blur distributes an impression over several
subdivision vertices before it is used as a real normal displacement.
"""
from anatomy import *
from atlas import rasterize
from sculpt import neighbours,relax
import cv2

def measure(m,n):
    from oblique import observations
    flat=m['atlas'].copy()
    flat[:,1]=1.-flat[:,1]
    flat=flat*n-.5
    x,d,z=m['verts'].T
    f,k,t=m['feat'].T
    eye=abs(f)==1
    lip=abs(f)==2
    a=abs(x)
    # Small movements in the wet medial canthus are measured in hundredths
    # of a millimetre. These and the interior returns have no displacement.
    gate=np.where(eye,ramp(k,4.25,7.35)*(.74+.26*ramp(k,6.2,14.2)),np.where(lip,ramp(k,1.09,3.27)*(.61+.39*ramp(k,3.8,9.7)),1.))
    gate*=ramp(d,-55.,-24.)*ramp(z,53.,37.)*ramp(z,-138.,-105.)*ramp(a,69.,51.)
    A=neighbours(m)
    inner=relax((m['tag']==3).astype(float),A,.63,10)
    inner*=ramp(d,4.,10.)
    gate*=1.-ramp(inner,.05,.41)
    # Reduce normal relief in the tightest folds.
    N=normals(m)
    roll=relax(1.-np.einsum('ij,ij->i',N,A@N),A,.63,3)
    gate*=1.-.78*ramp(roll,.013,.06)
    gate=relax(gate,A,.49,3)
    ids,coords,confidence,ch=observations()
    ext=np.zeros((len(x),4))
    # Preserve independent reddish and yellow-brown changes from the oblique
    # sitting. Exclude the moustache, eyebrow and lid margin.
    region=confidence*gate[ids]*ramp(z[ids],16.,9.)
    region*=1.-bell(a[ids],z[ids],11.,-63.,24.,11.)
    ext[ids]=np.c_[ch[:,2],ch[:,1],ch[:,3],ch[:,4]]*region[:,None]
    ext=relax(ext,A,.34,1)
    extra=np.c_[gate,inner,ext]
    restrict=(d>-59.)&(z>=-140)&(z<=55)
    F=m['quads'];F=F[restrict[F].any(1)]
    return rasterize(flat.astype(np.float32),F,extra.astype(np.float32),n)

def cut(fields,start,nose,tip,cheek,temple,lip,bag,pad_height,hf,incise,pits,mods,X,Y,fine,cloudy,marble,crease):
    region=fields.EXTRA[start:start+len(X)]
    gate,inner,lat,med,yellow,green,valid=np.moveaxis(region,-1,0)
    def noise(j,w,stretch=1.,rotate=0.,slope=0):
        return fields.noise(j,w,X,Y,stretch,rotate,slope)
    # Debossed interior of each warm pore and clusters of slightly elevated skin.
    pads=noise(764,.83,1.26,.75,-.026)
    relief=.0121*noise(782,.38,1.28,-.49)+.0116*pads+.0091*noise(779,1.59,1.61,.41)
    relief+=.0087*marble-.0053*fine
    low=.84*noise(778,.53,1.96,-.51)+.43*noise(753,.82,2.15,1.05)
    grainfield=np.tanh(.71*low+.27*marble+.42*pads)*.0094
    relief+=grainfield
    density=clip(.69+.32*cheek+.16*nose+.28*tip+.32*temple+.26*bag-.22*lip+.11*cloudy,.45,1.41)
    relief=relief*density+pad_height+.029*np.tanh(hf/.073)
    relief+=.026*np.tanh(lat/.096)+.018*np.tanh(med/.117)
    relief+=incise*1.06
    relief-=.036*np.tanh(pits*mods/1.47)*clip(1.+.54*nose+.21*cheek,.86,1.72)
    relief+=(.44+.42*density)*crease
    # The narrow shelf at the outer wet margin is protected separately.
    return .22*np.tanh(relief/.22)*gate

def filter_map(field,mm):
    # The atlas uses ~27 texels/mm at 5376. Retain a band that survives
    # physical tessellation, putting the shorter wavelengths in bump.
    return cv2.GaussianBlur(field,(0,0),max(.69,mm),borderType=cv2.BORDER_REFLECT)
