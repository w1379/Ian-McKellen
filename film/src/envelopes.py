"""Shared continuous-time functions for the performance and photography units.
All dramatic marks use elapsed time from frame 1. Sub-frame sampling is inexpensive.
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
F=Path(__file__).resolve().parents[1]
FPS=30
RATE=240
# Two seconds of warm up for splines, gaze and camera inertia.
T=np.arange(-2*RATE,52*RATE+1)/RATE
def ease(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)
def smooth(in_,out_,t=T):
    return ease((t-in_)/(out_-in_))
def on(a,b,c,d,t=T):
    return smooth(a,b,t)*smooth(d,c,t)
def bell(peak,rise,fall=None,t=T):
    """Asymmetrical pulse, widths measured in seconds at one sigma."""
    return np.exp(-.5*((t-peak)/(rise if fall is None else np.where(t<peak,rise,fall)))**2)
def curve(records,t=T):
    a=np.asarray(records,dtype=float)
    x=a[:,0]
    if not np.all(x[1:]>x[:-1]):raise ValueError(str(x))
    y=PchipInterpolator(x,a[:,1:],axis=0)(np.clip(t,x[0],x[-1])).T
    return y if y.shape[0]>1 else y[0]
def marks(*p,t=T):
    return curve(np.asarray(p).reshape(-1,2),t)
def low(q,s):
    return gaussian_filter1d(q,s*RATE,axis=-1,mode='nearest') if s>0. else q
def shift(q,delta):
    """Positive delta delays a curve."""
    return np.interp(T-delta,T,q)
def noise(seed,sigma,t=T):
    rng=np.random.default_rng(seed)
    y=low(rng.normal(size=t.shape),sigma)
    return (y-y.mean())/y.std()
def cross(a,b,c):
    return a+(b-a)*c
def deg(x):return np.deg2rad(x)
def subframes(y,frames):
    return np.interp((np.asarray(frames)-1.)/FPS,T,np.broadcast_to(y,T.shape))
def vector(*q):return np.broadcast_arrays(*q)
def array(*q):return np.stack(vector(*q),axis=-1)
