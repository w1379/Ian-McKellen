"""Optical spread and the timed prints for THE IRON RING.
All radiance filters are applied before the display conversion. Final transforms
are timed for SDR playback with BT.709 primaries. RGB in, RGB out.
"""
import cv2 as cv,numpy as np,json,os,sys,argparse,time
from pathlib import Path
from colour import readexr,transform,bytes_
from functools import lru_cache
from math import sqrt
F=Path(__file__).resolve().parents[1]
D=F/'work'/'screen'
cv.setNumThreads(3)
def optical_index(i):
    return int(np.searchsorted([212,344,666,841,975,1090,1280,1432],i,side='right'))
def c3(a,b,c):return np.array([a,b,c],np.float32)
def luma(x):return cv.transform(x,np.array([[.2126,.7152,.0722]],np.float32))
def blur(x,s):return cv.GaussianBlur(x,(0,0),s)
def full(y,x):return cv.resize(y,(x.shape[1],x.shape[0]),interpolation=cv.INTER_LINEAR)
@lru_cache(6)
def vignette(h,w):
    x=(np.arange(w,dtype='f')+.5-w*.5)/(w*.5)
    y=(np.arange(h,dtype='f')+.5-h*.5)/(w*.5)
    return (np.maximum(0,x*x+y[:,None]**2-.065)**1.24)[:,:,None]
def glass(x,stop,size=1.):
    # Broad point-spread function of an unfiltered spherical taking lens.
    # Veiling glare is a convolution of actual scene radiance. The two
    # skirts include the lights behind the actor even when out of focus.
    a=cv.pyrDown(x)
    b=cv.pyrDown(a)
    c=cv.pyrDown(b)
    d=cv.pyrDown(c)
    e=cv.pyrDown(d)
    q=blur(c,1.93)*.193+full(blur(d,2.49)*.206+full(blur(e,3.72)*.226,d),c)
    q=blur(b,1.266)*.183+full(q,b)
    q=blur(a,.941)*.192+full(q,a)
    bloom=full(q,x)
    y=x+np.float32(stop)*(bloom-x)
    # Emulsion / inner reflection return, weighted to the red quarter.
    hot=np.maximum(a-.679,0.)
    glow=blur(hot,.819*size)*.488+full(blur(cv.pyrDown(hot),1.492*size)*.374,a)+full(blur(np.maximum(c-.837,0.),3.28*size)*.138,a)
    y+=full(glow,x)*c3(.796,.231,.069)*np.float32(stop)
    return y
def grain(h,w,i):
    # A new monochromatic pattern for every exposure. Grain is specified
    # in code values at the master gate, never used as a texture on the actor.
    rng=np.random.default_rng(i*78901+6211)
    n=rng.standard_normal((h,w),dtype=np.float32)
    n=.609*n+.717*blur(n,.513)
    return n[:,:,None]
def silver(x,i,k,noise=True):
    """Preserve the still portrait's midtone density in the Rec.709 print.
    AgX is timed against the original sRGB code values. Cold returns and warm
    transitions come from the physical lighting, not a colour mask on the face.
    """
    stops=(.063,.131,.067,.102,0.,0.,.104,.082)
    h,w=x.shape[:2]
    y=glass(x,.0128,max(.77,w/2560.))
    y*=1.-.111*vignette(h,w)
    y=transform(y,exposure=stops[k],display='sRGB')
    l=luma(y)[:,:,None]
    # Fade in a trace of blue in the distant shadows. Compress the diffuse
    # shoulder and preserve the bright line from the sky on the helmet.
    floor=np.clip(1.-l*3.9,0.,1.)
    toe=floor*floor*(3.-2.*floor)
    y+=(l-y)*.018+toe*c3(.009,.012,.016)
    y-=(l-.26)*np.float32(.016)
    y-=.50*np.maximum(y-.959,0.)
    if noise:
        y+=grain(h,w,i)*np.float32(.671/255.)*(.31+.72*np.sqrt(np.clip(4.*l*(1.-l),0.,1.)))
    return np.clip(y,.0,1.)
def look(x,i,version=2,noise=True):
    x=x[:,:,:3]
    if i>1431:return np.zeros_like(x)
    if version==0:return transform(x)
    k=optical_index(i)
    if version==6:return silver(x,i,k,noise)
    v=[None,
       # stock, stop compensation, veiling light, vignette, saturation,
       # print lift, cool toe, gain, granularity, contrast
       ([.006,.149,.058,.018,-.021,-.032,.059,.077],.019,.117,.986,.001,.42,(1.008,1.006,1.),.734,1.041),
       ([.124,.219,.133,.118,.028,.052,.128,.148],.028,.161,.929,.005,.87,(1.019,1.01,.999),.825,1.084),
       ([.169,.243,.175,.123,.061,.069,.141,.132],.034,.189,1.029,.009,1.21,(1.005,1.012,1.008),1.014,1.115),
       ([.049,.158,.036,.047,.104,.094,.047,.061],.020,.143,.924,.0008,.958,(1.008,1.006,.999),.945,1.131),
       ([.084,.191,.077,.094,.158,.169,.068,.077],.024,.164,.948,.0024,.800,(1.001,1.009,1.004),1.13,1.146)][version]
    stops,spread,vig,sat,lift,cool,gain,gr,contrast=v
    h,w=x.shape[:2]
    y=glass(x,spread,max(.77,w/2560.))
    y*=1.-vig*vignette(h,w)
    y=transform(y,exposure=-.12+stops[k],display='Rec.1886')
    l=luma(y)[:,:,None]
    # Cold stones, neutral whites. Leave the pressure at the canthi and
    # the cheek's red capillaries alone in the middle of the scale.
    m=np.clip(1.-l*1.823,0.,1.)
    offset=lift+c3(-.008,.00052,.0129)*cool*m*m
    y=(y-l)*np.float32(sat)+l
    y=y*np.array(gain,dtype='f')
    y=contrast*(y-.211)+.211
    y+=offset
    if version>=4:
        # Ahead of the crossing the sky is a steel blue. Let this register
        # in the diffuse half-tones and in the outline of the mantle.
        slope=np.clip((l-.035)*4.2,0.,1.)*np.clip((.708-l)*2.13,0.,1.)
        y+=np.float32(1. if version==5 else .52)*slope*c3(-.0114,.0043,.0139)
        # Keep natural low-chroma whites and a gentle toe under the jaw.
        curtain=np.clip((.241-l)*5.1,0.,1.)
        y+=curtain*curtain*c3(.019,.01361,.01013)
    # Gentle toe. No crushed blocks below the promenade, no red fringes
    # on the steel rim. Only the final three percent of the shoulder roll.
    y=.011+.5*((y-.011)+np.sqrt((y-.011)**2+.000202))
    y-=.88*np.maximum(y-.967,0.)
    if noise:
        y+=grain(h,w,i)*np.float32(gr/255.)*(.41+.63*np.sqrt(np.clip(4.*l*(1.-l),0.,1.)))
    return np.clip(y,.0,1.)
def proxy(tag,items,versions,output):
    p=D/output;p.mkdir(parents=True,exist_ok=True)
    for i in items:
        x=readexr(D/tag/('f%04d.exr'%i))
        for j in versions or [5 if 841<=i<=1089 else 6]:
            tic=time.monotonic()
            v=look(x,i,j)
            dest=p/('b%02d_f%04d.png'%(j,i))
            cv.imwrite(str(dest),bytes_(v)[...,::-1],[16,2])
            print(i,j,round(time.monotonic()-tic,3),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--tag',default='Lead',help='Negative directory name, e.g. Lead or AirFinal')
    a.add_argument('--out',default='Inspection')
    a.add_argument('--frames',type=int,nargs='+',default=[1])
    a.add_argument('--versions',type=int,nargs='+',help='Default to the final print for each shot')
    p=a.parse_args()
    proxy(p.tag,p.frames,p.versions,p.out)
