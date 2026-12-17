"""Head construction. All values are in anatomical millimetres: X, anterior, superior.
No existing topology, template mesh, or fitted face model. Continuous grid and
contour patches are generated from these sectional measurements.
"""
from pathlib import Path
from functools import lru_cache
import os, sys, time
import numpy as np
from numpy import exp,sin,cos,sqrt,pi,clip
from scipy.interpolate import CubicSpline, RectBivariateSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

ROOT=Path(__file__).resolve().parent.parent
WORK=ROOT/'work'
WORK.mkdir(exist_ok=True)
step=float(os.getenv('PITCH','.5'))
def smooth(x):
    v=clip(x,0,1)
    return v*v*(3-2*v)
def ramp(x,a,b):return smooth((x-a)/(b-a))
def ga(x,c,w):return exp(-((x-c)/w)**2)
def bell(x,z,cx,cz,w,h,lean=0):return ga(x,cx,w)*ga(z,cz+(x-cx)*lean,h)
def interp(t,k,v,kind='cubic'):
    return (CubicSpline(k,v,bc_type='natural') if kind=='cubic' else PchipInterpolator(k,v))(np.clip(t,k[0],k[-1]))
def v3(a,b,c):return np.stack(np.broadcast_arrays(a,b,c),axis=-1)
def mix(a,b,t):return a+(b-a)*t
def unit(a):return a/np.maximum(1.e-12,np.linalg.norm(a,axis=-1,keepdims=True))
# The two eye centres, at rest. Optical centre is separated from canthus centre.
def eye_center(side):return (side*(32.02 if side==1 else 31.97),-12.76 if side==1 else -12.52,-.30 if side==1 else .26)
# Reference shell. u is a transverse surface coordinate. Control meridians progressively
# converge around the temple. The front has a rectangular metric to accept orbital loops.
U=np.array([0,5,10,15,20,25,32,40,48,55,61,66,72,80,90,106])
W=np.array([0,5,10,15,20,25,32,40,48,55,60.7,64.7,68.2,70.9,72.6,73.25])
lat=CubicSpline(np.r_[-U[:0:-1],U],np.r_[-W[:0:-1],W])
# z,  anterior depth at each successive meridian. Final meridian goes
# through the pre-auricular arc. Nose tip and lip rolls generated separately.
planes=np.array([
[-118,-4,-4.6,-6,-8.6,-13,-18,-25,-31,-38,-46,-53,-58,-64,-70,-77,-88],
[-115,2.9,2.6,1.9,-.5,-4.4,-10.3,-19,-25,-31,-41,-47,-52,-58,-64,-72,-86],
[-110,6.4,6.3,5.1,3.2,-.9,-6.9,-14.5,-22,-28,-36,-42,-48,-54,-60,-68,-84],
[-105,7.25,7.5,6.6,4.65,.75,-4.5,-12.35,-20,-26,-33,-40,-46,-52,-58,-66,-83],
[-100,7.25,7.2,6.23,4.35,1.05,-3.1,-9.3,-16,-23,-30,-37,-42,-48,-54,-62,-79],
[ -94,5.6,5.65,5.45,3.9,1.6,-1.5,-6.5,-12.1,-19.3,-27.8,-34.8,-40,-46.9,-53,-62,-77],
[ -88,4.35,4.25,3.97,2.9,.96,-1.3,-5.3,-10.5,-18.2,-26.9,-34,-39.8,-46.5,-52.4,-61,-77],
[ -83,6.3,6.31,5.2,3.42,1.15,-1.1,-4.55,-9.42,-17.8,-26.5,-34.1,-40,-46.6,-52.5,-60,-76],
[ -77,9,8.66,7.23,4.9,2.6,-.2,-4.4,-8.5,-17.4,-26.5,-34.1,-40,-46.9,-52.5,-60,-76],
[ -72,10.2,9.95,8.1,5.85,3.5,.45,-4.7,-8.5,-16.3,-25,-33.5,-40,-46,-52,-60,-76],
[ -66,11.8,11.5,9.7,7.2,4.6,1.15,-4.55,-8.1,-14.4,-22.5,-30.9,-37,-43.2,-50,-59,-76],
[ -60,11.95,12.15,10.75,8.4,5.55,1.3,-3.7,-6.8,-12.3,-20,-28,-34.5,-41,-48,-57,-75],
[ -54,12.5,12.4,11.2,8.05,4.54,1,-2.5,-5.3,-10,-17.5,-25.4,-32.1,-39,-47,-56,-74],
[ -48,13,12,10,6.45,3.45,1,-.8,-3.1,-8,-15.8,-23.8,-30.5,-37,-45,-55,-73.5],
[ -41,13,11,8.3,6.1,3.1,2.35,1.3,-.85,-6.2,-13.5,-21.8,-28.2,-34.7,-42.8,-53,-72],
[ -35,14,11,8,5.6,3.2,3.8,2.98,.27,-4.55,-10.7,-19.6,-26.3,-33.2,-41.9,-53,-72.5],
[ -28,13.5,11,7.5,5.3,4.3,4,3,.42,-3.55,-8.7,-17.3,-25.1,-32.5,-41.5,-53,-73],
[ -21,12.25,10.35,7,4.45,2.95,2.2,1.15,-.45,-3.74,-8.95,-17.3,-25.15,-32.1,-41,-52,-73],
[ -16,11.2,9.9,5.7,3.15,1.7,1.55,.68,-1.15,-5,-11,-19,-26.6,-33.5,-42.1,-52,-73],
[ -10,10.6,8.25,3.1,.75,.25,.05,-.47,-3,-7.9,-14,-21.7,-28,-34.9,-43,-53,-73],
[  -5,9.8,7.15,1.65,-2.05,-3,-2.9,-2.3,-5.4,-10.8,-16.9,-23.8,-29.9,-37,-45,-54,-74],
[   0,9.6,7.35,1.6,-2.2,-4,-4,-3.8,-6.3,-11.5,-17.3,-24.5,-30.85,-37.6,-45.2,-55,-75],
[   5,10.4,8.9,3.6,-.55,-2.4,-3.5,-3.55,-5.7,-9.9,-15.88,-23.1,-30.05,-37.8,-45.6,-55,-75.7],
[  10,11.7,11.25,8.1,4.6,2.3,.55,-.35,-2.3,-6.33,-14.3,-22.1,-29.1,-36.6,-45,-55,-76],
[  16,12.3,12.3,10.9,9.4,7.6,5.4,3.2,.45,-5.3,-13.3,-22.8,-30.6,-37.8,-46,-56,-76],
[  22,11.7,11.28,10.05,8.99,7.7,6,3.55,.28,-5.9,-14.9,-23.2,-31.1,-38.3,-46.2,-56,-76],
[  29,10.35,9.9,8.88,7.93,6.83,5.6,3.12,-1.33,-7.9,-16,-24.7,-31.5,-38.8,-46.7,-56,-77],
[  40,9.9,9.38,8.83,8.3,7.1,5,2,-2.3,-8.9,-16.95,-25.3,-32.1,-39.1,-47.3,-57.5,-78.5],
[  52,8.3,7.95,7.14,6.35,5.1,3.2,-.3,-5.3,-12,-20,-27.9,-35.3,-43.2,-51,-61,-81],
[  64,3.4,3.1,2.15,1,-.32,-2.32,-5.4,-10.7,-17.8,-25.8,-34,-41,-48,-55.4,-65,-83.5],
[  76,-6.4,-6.6,-7.6,-8.92,-10.5,-12.8,-16.3,-22,-28.2,-36,-43.4,-50.2,-56.9,-64,-72,-87],
[  88,-24,-24.3,-24.9,-25.86,-27.3,-29,-32.2,-37.2,-43,-49.1,-55,-60,-66,-72,-78.8,-90],
[  96,-44,-44.3,-44.6,-45.4,-46.5,-48,-50.8,-55,-59.8,-64.6,-69,-73.1,-77.5,-81.5,-85.8,-92.5],
[ 101,-68,-68.1,-68.3,-68.8,-69.3,-70.05,-71.3,-73.3,-75.4,-77.9,-80.5,-82.7,-85.3,-87.7,-90.5,-94],
[ 103,-85,-85,-85.18,-85.35,-85.6,-86,-86.6,-87.8,-89,-90.1,-91,-91.8,-92.5,-93.1,-93.8,-95]
])
DF=RectBivariateSpline(planes[:,0],np.r_[-U[:0:-1],U],np.c_[planes[:,:1:-1],planes[:,1:]])
# half width of the corresponding anatomical section
radii=np.array([
[-118,42,-127],[-111,44,-134],[-101,48.9,-140],[-90,52.6,-146],[-77,55.85,-151],[-60,60.1,-161],
[-48,63.2,-171],[-30,67.6,-178],[-18,69.9,-182],[0,70.7,-185],[18,71.7,-186],[32,72.7,-184],
[46,73.95,-178],[59,73.42,-169],[72,68.98,-159],[82,61.69,-149],[90,50,-137],[96,39,-125],[101,22,-112],[103,10,-102]])
R=CubicSpline(radii[:,0],radii[:,1:],bc_type='natural')
def section(u,z):
    r=R(z)
    w=r[...,0]
    a=abs(u)
    s=np.sign(u)
    t=(a-106).clip(0,142)*pi/284
    d=DF.ev(z,np.minimum(a,106))
    # Keep the facial features in anatomical units, compress jaw independently
    f=ramp(a,30,94)*ramp(z,74,50)*ramp(z,-122,-96)
    x=lat(np.minimum(a,106))
    wgt=(1-f)*(1-ramp(z,58,88))*(1-ramp(z,-84,-116))
    target=w/73.25
    x=x*(target+(1-target)*wgt)
    # continuous connection to lateral vault
    x=x*cos(t)
    d=d+(r[...,1]-d)*sin(t)
    # gonial angle and sweep toward the mastoid
    lift=ramp(z,-38,-117)*(11*ramp(a,19,71)+25*ramp(a,56,131)+16*ramp(a,102,175))
    zh=z+lift
    return v3(s*x,d,zh)


# Dorsum, dome, bony sidewalls and the returning underside of the lobule.
# v is surface distance here, NOT vertical height. At the rolled lip of the
# ala it runs back towards the nasopharynx. Nares open into separate recesses.
nu=np.array([0,3,6,9,12,15,18,20,22,24,26])
nd=np.array([
[-55,12.45,12.6,12.25,11.64,10.2,8.43,6.67,5.35,3.93,2.08,.25],
[-51,12.64,13,12.3,11.55,10.2,8.49,6.33,4.81,3.46,1.92,.41],
[-49,13.15,13.28,12.52,11.5,10.1,8.55,6.49,5.18,3.59,2.06,.67],
[-47,14.05,13.97,12.79,11.82,10.3,8.92,6.95,5.68,3.79,2.18,.8],
[-45,15.9,15,13.62,12.47,11.4,9.71,7.68,5.94,4.05,2.23,1.2],
[-43,18.37,17.18,15.62,14.6,13.02,11.26,9.17,6.66,4.28,2.66,1.75],
[-41,21,20.19,18.24,16.76,15.17,13.5,11.2,8.84,5.94,3.14,2.35],
[-39,23.96,23.04,20.95,18.85,17.62,15.65,13.01,10.42,7.93,4.17,2.8],
[-37,26.92,26.05,23.7,21.58,19.64,17.2,14.51,11.98,9.26,4.93,3.14],
[-35,29.99,29.24,26.82,23.8,21.16,18.43,15.56,13.05,9.77,5.14,3.74],
[-33,32.21,31.58,29.53,25.83,22.46,19.48,16.34,13.39,9.83,5.55,4.14],
[-31,33.58,33.12,31.23,27.87,23.63,20.11,16.04,12.86,9.28,5.91,4.22],
[-29,34.07,33.63,31.92,28.41,24.11,19.75,15.18,11.93,8.65,5.51,4.21],
[-27,33.85,33.24,31.3,27.65,23.11,18.36,13.69,10.47,7.31,5.02,4.09],
[-25,32.38,31.61,29.25,25.27,20.77,16.26,11.77,8.95,6.4,4.73,3.91],
[-22,29.43,28.37,25.52,21.53,17.27,13,8.69,6.44,5.01,4.09,3.34],
[-19,26.2,24.83,21.55,17.24,13,9.45,6.64,5.2,4.18,3.31,2.64],
[-16,22.47,21.11,17.47,13.45,9.49,6.12,4.28,3.47,2.63,1.94,1.54],
[-12,18,16.91,13.1,8.82,5.39,3.02,2.06,1.59,1.19,.99,.7],
[ -8,14.65,13.42,10.28,5.43,2.33,.35,-.2,-.51,-.91,-1.16,-1.31],
[ -4,11.77,10.64,8.01,3.95,.49,-1.82,-2.26,-2.76,-3.15,-3.5,-3.71],
[  0,10.04,9.36,6.85,2.94,-.12,-2.28,-3.74,-4.12,-4.47,-4.5,-4.57],
[  5,10.46,9.74,8.11,4.55,1.46,-.4,-1.57,-2.4,-2.9,-3.26,-3.61],
[ 10,11.72,11.6,10.88,9,6.76,4.79,3.22,2.4,1.74,1.08,.41],
[ 15,12.3,12.4,12.1,11.32,10.2,8.86,7.82,7.15,6.25,5.53,4.88]])
nz=np.array([
[-55, -55,-55,-55,-55,-55,-55,-55,-55,-55,-55,-55],
[-51, -51,-51,-51,-51,-51,-51,-51,-51,-51,-51,-51],
[-49, -49,-49,-49,-49,-49,-49,-49,-49,-49,-49,-49],
[-47, -47,-47.2,-47.55,-47.8,-47.95,-47.91,-47.4,-47,-47,-47,-47],
[-45, -45.8,-45.78,-46.24,-46.71,-46.92,-46.78,-46.26,-45.67,-45,-45,-45],
[-43, -45.37,-45.45,-45.14,-45.29,-45.97,-45.86,-45.6,-44.96,-43.75,-43,-43],
[-41, -46.14,-45.99,-44.88,-44.35,-44.76,-45.33,-45.11,-44.1,-42.32,-41.2,-41],
[-39, -47.58,-47.15,-45.67,-44.21,-44.06,-45.01,-44.82,-43.65,-41.81,-39.6,-39],
[-37, -48.13,-47.67,-46.29,-44.32,-43.87,-44.52,-44.36,-43.13,-40.86,-38.24,-37],
[-35, -47.31,-46.86,-45.7,-44.17,-43.4,-43.46,-43.46,-42.02,-39.52,-36.86,-35],
[-33, -45.03,-44.74,-44.12,-43.21,-42.53,-42.4,-41.82,-40.53,-37.89,-35.02,-33],
[-31, -42.16,-42,-41.77,-41.14,-40.68,-40.31,-39.31,-38.11,-35.94,-33.09,-31],
[-29, -38.7,-38.56,-38.6,-38.51,-38.03,-37.62,-36.72,-35.54,-33.55,-30.99,-29],
[-27, -35.61,-35.7,-35.91,-35.69,-35.42,-34.9,-33.81,-32.39,-30.27,-28.47,-27],
[-25, -32.86,-32.99,-33.37,-33.06,-32.73,-31.88,-30.47,-28.91,-27.06,-25.75,-25],
[-22, -28.92,-29.08,-29.26,-28.93,-28.09,-26.99,-25.48,-24.07,-23.08,-22.41,-22],
[-19, -24.87,-24.9,-24.78,-24.18,-23.44,-22.08,-20.66,-19.91,-19.56,-19.22,-19],
[-16, -20.53,-20.52,-20.39,-19.69,-18.68,-17.44,-16.81,-16.42,-16.2,-16.1,-16],
[-12, -14.73,-14.69,-14.57,-13.87,-13.15,-12.54,-12.35,-12.23,-12.11,-12.02,-12],
[ -8, -9.66,-9.6,-9.4,-8.99,-8.44,-8.24,-8.13,-8.07,-8.02,-8,-8],
[ -4, -4.63,-4.58,-4.45,-4.19,-4.08,-4,-4,-4,-4,-4,-4],
[  0, 0,0,0,0,0,0,0,0,0,0,0],[ 5,*([5]*11)],[ 15,*([15]*11)]])
def nose_spline(table):
    return RectBivariateSpline(table[:,0],np.r_[-nu[:0:-1],nu],np.c_[table[:,:1:-1],table[:,1:]])
DS=nose_spline(nd)
ZS=nose_spline(nz)
def nose(u,v):
    a=abs(u)
    s=np.sign(u)
    d=DS.ev(v,a)
    z=ZS.ev(v,a)
    # expressive S contour, slightly left deviated septum
    x=u-.88*ga(v,-21,13)*ga(u,0,14)+.74*ga(v,-36,9)*ga(u,0,14)
    x+=s*(.86*bell(a,v,20,-35,3.7,5.15) - 1.53*bell(a,v,21,-44,4.6,2.48))
    z+=.44*(u/18)*ga(v,-36,9)
    d+=.6*bell(u,v,3,-32,4.1,5.2)-.42*bell(u,v,-6,-27,5.4,6)
    # grooves beside the lobule, cartilage, columella
    d-=.49*ga(a,10.1-.19*(v+30),1.65)*ga(v,-30,6.45)
    d-=.17*ga(u,-.43,1.85)*ga(v,-30,4.8)
    d+=.46*ga(u,-1.3,3.8)*ga(v,-16.7,3.2)
    d-=.22*ga(u,0,4.7)*ga(v,-8,2.2)
    # curved alar crease. Roll around the alar-facial sulcus rather than only a frontal canyon
    al=21.7-.098*(v+33)**2
    g=ga(v,-33,8.66)
    q=(a-al)
    d+=g*(-1.59*ga(q,0,1.57)+.51*ga(q,2.8,2.3))
    x-=s*.82*g*ga(q,0,1.42)
    # the port of each nostril: near-horizontal, narrowing to a teardrop
    tx=(a-11.83-.26*s)/5.84
    ty=(v+39.75+.27*(a-12)-.03*(a-12)**2-.1*s)/(2.25-.36*clip(tx,-1.5,1.5))
    r=sqrt(1.e-5+tx*tx+ty*ty)
    h=1/(1+exp(clip((r-.827)*8,-45,45)))
    roll=ga(r,1.16,.235)
    height=8*h+.83*ga(r,0,1.35)-.32*roll
    z+=height
    d+=height*.12+.69*tx*h
    x+=s*(.58*h+.38*roll*tx)
    # alar highlight and a notch at the scroll junction
    d+=1.42*bell(a,v,17.3,-34.2,4.5,5.72,.1)
    d-=.62*bell(a,v,13.48,-32.9,2.72,5.66,.82)
    d-=.37*bell(a,v,16,-26.79,3.83,2.23,-.63)
    d+=1.46*bell(a,v,6.84,-30.41,4.73,6.22,-.04)
    d+=.39*bell(a,v,9.17,-36.28,2.56,2.94,.49)
    x+=s*(.61*bell(a,v,9,-31,5,6.1)+.4*bell(a,v,19,-33.25,4.1,6.22))
    z+=.81*bell(a,v,13.5,-39.45,5.46,5.21)-.41*bell(a,v,3,-34,4.15,5.11)
    # Additional cartilage over the lateral crura blends the ala into the broad tip.
    z+=.52*bell(a,v,17.8,-35.4,4.6,3.5)
    z-=.82*bell(a,v,11.93,-34.7,4.6,3.54)
    z-=.34*bell(a,v,16.53,-37.5,4.6,4.3)
    d+=1.62*bell(a,v,13.45,-30.7,5.64,6.76)
    d+=.71*bell(a,v,12.14,-23.5,6.64,6.76)
    d+=.43*bell(a,v,5.62,-14,5.46,5.43)
    d-=.35*bell(a,v,4.71,-22,2.47,3.96)
    d-=.47*bell(u,v,-2.4,-23.61,6.35,4.01)
    d-=.39*bell(a,v,3.7,-31.4,1.74,3.79,.56)
    d+=.63*bell(u,v,5.1,-30.8,2.78,4.38,-.24)
    x+=s*.79*bell(a,v,16.2,-30.6,5.66,7.18)
    x-=1.02*bell(u,v,-3.1,-31.3,15.94,8.67)
    # Profile balance inferred from the three oblique outlines.
    d+=.89*bell(u,v,0,-10.7,6.64,7.1)
    d+=1.48*bell(u,v,0,-21.97,7.42,6.73)
    d-=1.12*bell(u,v,0,-30.18,9.46,5.23)
    d-=.39*bell(a,v,17.83,-34.18,3.94,3.88)
    z+=.65*bell(a,v,18.3,-36.92,2.89,3.91)
    z-=.48*bell(a,v,14.6,-36.89,3.91,3.63)
    d+=.78*bell(a,v,7.7,-35.21,4.13,3.21)
    z+=.38*bell(a,v,1.31,-33.05,3.6,5.15)
    x-=.59*bell(a,v,19.62,-34.39,2.7,4.81)*s
    z+=.72*bell(a,v,3.42,-32,6.26,4.36)
    z-=.53*bell(a,v,4.83,-38.1,6.5,3.91)
    # dorsal profile and lateral fall-off
    wt=ramp(a,26,16)*ramp(v,-55,-49)*ramp(v,15,2)
    return v3(x,d,z),wt,r
def field(u,v,region=False):
    u,v=np.broadcast_arrays(u,v)
    a=abs(u)
    p=section(u,v)
    sub=(a<26)&(v>-55)&(v<15)
    tags=np.zeros(u.shape,'int8')
    if np.any(sub):
        q,t,r=nose(u[sub],v[sub])
        p[sub]=mix(p[sub],q,t[...,None])
        tags[sub]=(r<.87).astype('int8')*3
    if np.any(v<-81.):
        from nape import nape
        p=nape(u,v,p)
    return (p,tags) if region else p


def globe(r):
    a=sqrt(np.maximum(0,12.1**2-r*r))
    c=13.05-r*r/(7.95+sqrt(np.maximum(0,7.95**2-.76*r*r)))
    return np.maximum(a,c)+np.maximum(0,.125-abs(a-c))**2/.5
def smax(a,b,w=.6):
    return np.maximum(a,b)+np.maximum(0,w-abs(a-b))**2/(w*4)
# point layers : from conjunctiva, across grey line, over lid and upper hood
eye_k=np.array([-6,-5,-4,-3,-2,-1,0,.18,.4,.63,.9,1.18,1.48,1.8,2.08,2.29,2.44,2.56,2.69,2.88,3.1,3.38,3.7,4.05,4.42,4.8,5.2,5.6,6,6.4,6.8,7.2,7.6,8,8.4,8.8,9.2,9.6,10,10.4,10.8,11.2,11.6,12,12.4,12.8,13.2,13.6,14,14.4,14.8,15.2,15.6,16])
def eyes(theta,side,outer,blink=0):
    ec,ed,eh=eye_center(side)
    k=eye_k[:,None]
    sn=sin(theta)[None,:]
    cs=-cos(theta)[None,:]
    ax=abs(sn)
    top=ramp(sn,-.16,.16)
    hor=(cs*.5+.5)
    rx=(16.78+(46.91-16.78)*hor)
    # Outline traced independently of sphere: peaked slightly nasal to pupil and overhung laterally.
    xx=np.array([16.78,17.5,18.7,20.5,22,24,26,29,32,35,38,41,43,45,46.25,46.91])
    zz1=np.array([-1.85,-1.52,-1.11,.14,1.38,2.41,3.06,3.32,3.31,3.05,2.67,1.89,1.18,.07,-1.19,-2.36])
    zz2=np.array([-1.85,-2.06,-1.99,-1.6,-1.72,-2.55,-3.09,-3.65,-3.98,-3.92,-3.75,-3.31,-2.95,-2.69,-2.57,-2.36])
    # larger, more alert on sitter's right; subtle downward cant of opposite lid
    zu=interp(rx,xx,zz1)-side*(.34*ga(rx,31,9)+.35*ga(rx,41,5))+.2*ga(rx,26.8,2.2)
    zl=interp(rx,xx,zz2)+side*.15*ga(rx,35,8)-.12*ga(rx,23,2.56)
    # Inner fold remains tall while the lateral hood nearly hides the limbus.
    zu+=.24*ga(rx,23.7,3.41)-.66*ga(rx,36.4,6.26)-1.09*ga(rx,42,4.35)
    zu-=.14*ga(rx,29.26,4.4)+.19*ga(rx,26.08,1.82)-.15*ga(rx,31.54,2.83)
    zl+=.59*ga(rx,33.94,10.52)-.12*ga(rx,23.38,3.56)
    zl+=.19*ga(rx,33,7.51)*side
    zl-=.29*ga(rx,30.7,5.12)+.19*ga(rx,36.3,4.27)
    zl+=.11*ga(rx,39.1,1.39)+.103*ga(rx,27.9,1.36)+.045*sin(rx*1.53+.76*side)
    zu+=.074*sin(.73*rx+side*.5)*ga(rx,32,10.)
    half=mix(ax*.94,.5*(zu-zl),ramp(ax,.09,.37))
    mid=(zu+zl)*.5
    zu=mid+half
    zl=mid-half
    join=zl+.19*(zu-zl)-.26*ga(rx,27,6)
    closure=blink*ramp(ax,.045,.26)
    zu=mix(zu,join+.024*ax,closure)
    zl=mix(zl,join-.024*ax,closure)
    rz=np.where(sn>=0,zu,zl)+eh
    # Trim scleral wedge at canthi. The angle exposed in the skin is smaller
    # than the distance between outer folds.
    rx=rx+1.35*ga(rx,16.78,4.02)-1.94*ga(rx,46.9,5.17)
    # The side walls of both canthi lie well in front of the scleral poles.
    # Mucosal return closes the wedge between lid and globe.
    refx=[14,16,18,20,22,24,26,28,32,36,39,42,44,47,51,54]
    refd=[-2.45,-2.77,-3.15,-3.59,-3.91,-3.14,-2.25,-1.62,-1.08,-1.94,-3.16,-5.61,-7.82,-10.32,-12.65,-15.4]
    base_d=interp(rx,refx,refd)
    rr=np.hypot(rx-abs(ec),rz-eh)
    touch=smax(ed+globe(rr),base_d,.85)
    # wraparound arc. Distances grow slightly faster outside the lateral corner
    kk=clip(k,0,16)
    nx=cs*np.power(abs(cs),2.7)
    dz0=np.sign(sn)*np.maximum(0,ax)**.58
    dz0=np.where(ax<1e-5,0,dz0)
    carry=np.where(cs<0,.54,.92)
    midx=rx+nx*carry*kk
    # close the tarsi over a round moving contact, relieved by folds toward brow
    topz=interp(kk,[0,.5,1.35,1.9,2.29,2.56,2.88,3.38,4.05,5.2,6,8,10,12,16],
         [0,.44,1.21,1.67,1.91,1.91,1.58,1.4,1.85,3.22,4.18,6.81,9.23,11.87,16])
    # lid on the outside drops almost to the margin
    hfac=(.93+.12*ga(rx,23,7)-.36*ga(rx,40.25,7.1))*ramp(ax,.03,.46)
    topz=mix(kk,topz,hfac*(1-.88*blink))
    adj=ga(kk,3.54,1.22)*ga(rx,37.4,7.1)*.66*top*(1-blink)
    # hood overlaps the upper tarsus, including at the outside corner
    overhang=(.36+.77*ga(rx,37,9.05)+.21*ga(rx,24.5,2.5))*top*ramp(ax,.07,.42)*(1.-blink)
    topz+=overhang*(1.07*ga(kk,2.44,.6)-.6*ga(kk,3.96,.8))
    lowerz=interp(kk,[0,.18,.4,.63,.9,1.18,1.48,1.8,2.29,2.88,3.38,4.05,4.8,5.6,6.8,8,10,12,16],
       [0,.06,.14,.33,.63,.98,1.31,1.63,2.04,2.46,2.76,3.22,3.99,5.12,6.55,7.92,10,12,16])
    lowerz=mix(kk,lowerz,ramp(ax,.07,.47))
    basz=rz+mix(lowerz,topz,top)*dz0-adj
    # offset the outer corners down, especially the palpebral hood
    basz-=ga(cs,1,.124)*kk*.41
    midx-=1.13*ga(cs,1,.089)*ga(kk,5.2,3.3)*ramp(kk,0,2)
    basz+=.145*ga(kk,3.93,1.2)*top*(sin(1.02*rx-.68*side)+.43*sin(2.62*rx+.41))*ramp(ax,.1,.52)
    # move to the rectangular join in intrinsic coordinates
    # a convex combination of concentric curves. Do not overshoot the square
    # interface (which would fold the last one or two rings).
    b=clip((kk-4.)/12.,0,1.)
    blend=b*b*(1.8-.8*b)
    midx=mix(midx,rx+nx*carry*6.5,ramp(kk,4,10))
    basz=mix(basz,rz+dz0*6.74-1.76*ga(cs,1,.094),ramp(kk,4.35,10.75))
    bx=mix(midx,outer[None,:,0]*side,blend)
    bz=mix(basz,outer[None,:,1],blend)
    p=field(side*bx,bz)
    # Depth profile goes over tarsus, into fold, then up and forward under preseptal fat.
    depth_u=interp(kk,[0,.24,.65,1.18,1.56,1.97,2.29,2.56,2.88,3.38,3.7,4.05,4.8,5.6,6.8,8,10,12,16],
        [.32,.88,1.33,1.59,1.58,1.36,1.04,.94,1.66,2.79,3.22,3.56,3.77,3.76,3.28,2.48,1.34,.53,0])
    depth_l=interp(kk,[0,.18,.4,.85,1.42,1.8,2.44,3.38,4.42,5.6,6.4,7.2,8.4,10,12,16],
        [.19,.51,.88,1.19,1.25,1.21,.93,.63,.92,1.14,1.15,1.04,.74,.51,.24,0])
    # crease shadow, deep inner pocket and overhanging fold.
    cover=ga(rx,36,8.7)
    plump=ga(kk,5.4,2.5)
    depth_u=depth_u+(.83*cover+.14*side)*plump-.66*ga(rx,22,3.7)*ga(kk,2.25,2.6)
    depth_u=mix(depth_u,1.73*(1-exp(-kk*2.8))+.28*ga(kk,5,2)+.34,blink*ramp(kk,0,2.8))
    rise=mix(depth_l,depth_u,top)
    rise*=.38+.62*ramp(ax,.08,.75)
    fade=ramp(kk,1.35,10.16)
    # Move off the orbital bulb as lids run out to the canthus
    d=mix(touch, p[...,1], fade)+rise*(1-ramp(kk,5.75,12.0))
    # rim must reach the globe even with the large distance at the corners
    rr2=np.hypot(bx-abs(ec),bz-eh)
    d=smax(d,ed+globe(rr2)+.13+.34*ramp(kk,0,1.8)-10*ramp(rr2,12,15),.37)
    # small volumes at medial & lateral angles
    d+=.27*ga(bx,19,1.88)*ga(bz,-2,1.11)
    d+=overhang*(1.22*ga(kk,3.54,1.18)+.88*ga(kk,5.6,2.65))
    d+=.24*ga(kk,4.71,2.3)*ga(bx,38,9.75)*top*(.73*sin(bx*.61+.46*side)+.31*cos(bx*1.93))
    d+=.91*ga(kk,4.29,3.07)*ga(bx,43.74,4.94)*ramp(kk,0,2.8)
    d+=.63*ga(kk,4.39,2.12)*ga(bx,26.47,7.93)*(1-top)
    d+=.83*ga(kk,5.3,2.38)*ga(bx,35.77,10.02)*top
    d+=1.04*ga(kk,6.29,2.65)*ga(bx,45.1,4.12)*top
    d+=.34*ga(kk,4.45,2.32)*ga(bx,32.2,12.68)*(1-top)
    d-=.29*ga(kk,3.65,.59)*ga(bx,31.2,9.68)*(1-top)
    d+=.29*ga(kk,2.4,.68)*ga(bx,39,5.2)*(1-top)
    d+=.19*ga(kk,2.51,.45)*ga(bx,23,4.2)*(1-top)
    d+=.13*ga(kk,4.85,1.8)*(sin(.64*bx+.71*kk)+.45*cos(bx*1.62-1.3*kk))*ramp(ax,.2,.6)*(1-top)
    d-=.6*ga(bx,16.82,2.2)*ga(bz,3.9,3.6)
    d-=.91*ga(bx,46.23,3.14)*ga(bz,-3.55-.54*(bx-47),.81)*ramp(kk,0,1.4)
    # sculpt the back of the lid margin and the caruncle
    mu=clip(-k/6,0,1)
    collapse=ramp(mu,.12,1)
    innermed=ga(rx,17.83,2.64)
    outermed=ga(rx,45.77,2.73)
    tx=mix(rx,abs(ec)+.61*(rx-abs(ec)),collapse)
    taper=np.maximum(ramp(rx,24.15,20.87),ramp(rx,39.67,43.13))
    tz=mix(rz,eh+(rz-eh)*.67,collapse)
    td=touch+mix(.32,.26,top)-.3*ramp(mu,0,.26)-.65*mu-4.3*collapse-.72*mu**5
    td=touch-.91*mu-3.67*collapse-.72*mu**5
    td+=.38*innermed*ga(mu,.31,.16)+.24*outermed*ga(mu,.26,.193)
    # A continuous tarsal crease rather than two coincident sheets
    hood=ramp(k,1.18,1.85)*ramp(k,3.85,2.45)*top*ramp(ax,.02,.41)*(1-blink)
    hd=touch+(.38+.62*ramp(ax,.08,.75))*(1.72+.47*(kk-1.62)+.74*ga(kk,3.39,.58))
    d=mix(d,hd,hood)
    d-=(1.-.68*blink)*top*ramp(kk,2.75,4.53)*ga(kk,5.64,2.69)*ga(bx,35.5,9.12)*2.16*ramp(ax,.06,.5)
    d-=ga(kk,5.4,2.34)*ga(bx,42.51,6.31)*top*.54*(1.-blink)
    xyz=np.where((k<0)[...,None],v3(tx*side,td,tz),v3(p[...,0],d,p[...,2]))
    joinwt=ramp(k,10,15.9)
    xyz=mix(xyz,p,joinwt[...,None])
    # intrinsic uv, deliberately unfolded across overhangs
    uvt=np.clip((k+.9)/16.9,0,1)
    uvx=bx
    uvz=mix(rz+mix(kk,6.74,ramp(kk,4.35,10.75))*(dz0-.26*ga(cs,1,.094)),outer[None,:,1],blend)
    uv=np.stack((uvx*side,uvz),-1)
    tags=np.where(k<-.5,1,0)+np.zeros_like(cs,dtype='int8')
    zone=np.broadcast_to(np.where(sn>=0,1,-1),d.shape)
    feature=v3(zone,kk+np.minimum(k,0),rx)
    return xyz,uv,tags,feature


# Vermilion curves and oral return.
lip_k=np.array([-10,-8,-6,-4,-3,-2,-1,-.5,-.24,0,.17,.35,.55,.78,1.05,1.36,1.68,2,2.35,2.7,3.1,3.5,3.92,4.36,4.82,5.3,5.78,6.25,6.75,7.25,7.75,8.25,8.75,9.25,9.75,10.25,10.75,11.25,11.75,12.25,12.75,13.25,13.75,14.25,14.75,15.25,15.75,16.25,16.75,17.25,17.75,18])
def stomion(x):
    a=abs(x)
    return (-71.78+.96*ga(a,19.51,10.81)-.68*ga(a,28.9,3.68)-.19*ga(a,6,3.6)
              -.63*np.tanh(x/18)+.72*ga(x,-26.4,6.26)+.11*sin(.36*x)+.042*sin(.74*x+1.1))
def mouth(theta,outer):
    k=lip_k[:,None];kk=clip(k,0,18)
    sn=sin(theta)[None,:];cs=-cos(theta)[None,:]
    top=ramp(sn,-.12,.12)
    ax=abs(sn)
    x=28.28*cs-.58
    a=abs(x)
    z=stomion(x)
    orient=np.where(sn>0,1,-1)*np.where(ax<.0001,0,ax**.54)
    # match depth at the commissure to the receding dental arcade
    rd=interp(a,[0,5,11,16,20,24,26,28,30],[9.6,9.48,8.35,6.25,3.91,1.36,-.56,-2.71,-3.84])
    space=.102+.126*ga(x,-8.6,6.9)+.053*ga(x,9,7.2)
    xu=x+kk*cs*abs(cs)**3*.67
    zu=z+orient*(kk+space)
    b=clip((kk-3.)/15.,0,1)
    weight=b*b*(1.7-.7*b)
    xu=x+mix(kk,8,ramp(kk,4,12))*cs*abs(cs)**3*.67
    zu=z+orient*(mix(kk,8,ramp(kk,4,12))+space)
    su=mix(xu,outer[None,:,0],weight)
    sv=mix(zu,outer[None,:,1],weight)
    p=field(su,sv)
    # slim upper lip, bow & white roll, asymmetric lower tubercles
    cupid=.53*ga(a,6.45,3.35)-.56*ga(a,0,3.47)
    length=(1+(.28*cupid*top)-.32*ramp(a,15,26))
    lipT=kk/length
    upper=interp(lipT,[0,.3,.7,1.25,1.85,2.4,3.1,3.65,4.26,5.3,8,12,18],
       [0,1.03,1.73,2.42,2.84,3.02,3.26,3.46,3.32,2.94,2.18,1.61,.48])
    lower=interp(lipT,[0,.31,.91,1.58,2.19,2.97,3.65,4.52,5.2,6,7,9,12,18],
       [0,1.26,2.05,2.68,3.09,3.24,3.11,2.72,2.38,1.91,1.26,.25,-.31,0])
    upper+=.79*ga(a,6.38,2.71)*ga(kk,5.36,3.8)+.47*ga(a,0,4.42)*ga(kk,1.07,1.41)
    lower+=.41*ga(a,8,4.5)*ga(kk,3.26,1.95)-.34*ga(a,0,2.96)*ga(kk,2.6,1.6)
    amp=mix(lower,upper,top)*(.33+.67*ramp(ax,.16,.86))
    d=mix(rd+amp,p[...,1],ramp(kk,2.38,12.61))
    d+=.57*ga(kk,8.5,3.8)*ga(a,6.75,1.84)*top
    d-=.68*ga(kk,6.5,4.1)*ga(a,0,4)*top
    d+=.95*ga(kk,4.16,2.83)*ga(a,24.7,4.63)
    d-=.28*ga(kk,1.58,1.5)*ga(a,26.8,1.72)*ramp(kk,0,1.09)
    d-=1.13*ga(kk,1.58,1.67)*ga(a,23.8,4.74)*ramp(kk,0,1.22)
    d-=.91*ga(kk,5.24,1.79)*ga(a,10.2,15.03)*(1.-top)
    d+=.34*ga(kk,3.8,1.65)*sin(su*.48)*ga(a,15,11)
    d-=.28*ga(kk,3.69,1.66)*ga(a,0,1.9)
    d+=.48*ga(kk,4.07,2.62)*ga(a,24.61,3.01)*(1-top)
    d-=.99*ramp(kk,0,2.49)*ga(kk,2.36,4.81)*ga(a,10.4,12.7)*(1-top)
    d+=.46*ramp(kk,0,1.34)*ga(kk,3.38,3.71)*ga(a,14.8,14.7)*top
    d+=.57*ga(kk,7.14,2.87)*ga(a,10.41,13.4)*(1-top)
    d+=.37*ga(kk,3.94,2.1)*ga(x,-4,6.2)*(1-top)
    # Use a controlled circular return in the commissure
    corner=ramp(a,22,27.7)*ramp(kk,4.5,1.18)
    d=mix(d,rd+.08+.9*kk,corner)
    # natural adhesion of the lips internally with deep return
    r=-np.minimum(k,0)
    xi=x*(1.-.013*r)
    zi=stomion(xi)+orient*(space*.97-.067*ga(r,1.59,1.42)+.47*ramp(r,1.2,5)+2.83*ramp(r,3,11))
    di=rd-r*(1.12-.31*ramp(a,19,27))-.12*ramp(a,22,27.7)
    xyz=np.where((k<0)[...,None],v3(xi,di,zi),v3(p[...,0],d,p[...,2]))
    uv=np.stack((su,sv),-1)
    tags=np.where(k<-.1,2,0)+np.zeros_like(x,dtype='int8')
    feature=v3(np.where(sn>=0,2,-2),k,x)
    return xyz,uv,tags,feature


def loopfaces(loop0,loop1,flip=False):
    a=np.stack((loop0,np.roll(loop0,-1,axis=-1),np.roll(loop1,-1,axis=-1),loop1),axis=-1).reshape(-1,4)
    return a[:,::-1] if flip else a
def diag(Q):
    r=np.linalg.norm(Q[:,1]-Q[:,0],axis=-1)
    print('edge length',np.percentile(r,[0,1,25,50,75,99,100]))
def mesh():
    # Cut a simply-connected quadrilateral grid, then sew in full rings.
    # The three extraordinary vertices at each transition lie off the eyelid/lip folds.
    up=np.r_[np.arange(0,72,step),np.arange(72,90,1.),np.arange(90,106,2),np.linspace(106,248,68)]
    up=np.r_[-up[:0:-1],up[:-1]]
    vp=np.r_[np.arange(-161,-144,1.),np.linspace(-144,-118,40,endpoint=False),np.arange(-118,-108,1.),np.arange(-108,48,step),np.arange(48,75,1.),np.arange(75,94,1.5),[94.5,96,97.5,99,100,101,101.8,102.5,103]]
    u,v=np.meshgrid(up,vp)
    p,tags=field(u,v,True)
    ids=np.arange(u.size).reshape(u.shape)
    kept=np.ones_like(u,'bool')
    holes=[(9,57,-18,16,1),(9,57,-18,16,-1),(-40,40,-90,-54,0)]
    for lo,hi,z1,z2,s in holes:
        t=u*(s or 1)
        kept&=~((t>lo)&(t<hi)&(v>z1)&(v<z2))
    n=int(kept.sum())
    ids[~kept]=-1
    ids[kept]=np.arange(n)
    fa=loopfaces(ids[:-1],ids[1:])
    fa=fa[(fa>=0).all(axis=1)]
    verts=[p[kept]]
    uv=[np.c_[u[kept],v[kept]]]
    mat=[tags[kept]]
    feat=[np.zeros_like(verts[0])]
    delta=[np.zeros_like(verts[0])]
    faces=[fa];tri=[]
    for lo,hi,z1,z2,s in holes:
        m=(z1+z2)/2
        xx=np.arange(lo,hi,step)
        yy=np.arange(0,(z2-z1)*.5,step)
        aa=np.r_[np.full_like(yy,lo),xx,np.full_like(yy,hi),np.full_like(yy,hi),hi-(xx-lo),np.full_like(yy,lo)]*(s or 1)
        bb=np.r_[m+yy,np.full_like(xx,z2),z2-yy,m-yy,np.full_like(xx,z1),z1+yy]
        outer=np.c_[aa,bb]
        link=ids[np.searchsorted(vp,bb),np.searchsorted(up,aa)]
        assert link.min()>=0
        theta=np.arange(len(aa))*(2*pi/len(aa))
        if s:
            V,Q,T,F=eyes(theta,s,outer)
            blink=eyes(theta,s,outer,1)[0]-V
        else:
            V,Q,T,F=mouth(theta,outer)
            blink=np.zeros_like(V)
        print('join',s,'mm',abs(p[kept][link]-V[-1]).max())
        start=np.arange(n,n+V[:-1].size//3).reshape(V.shape[0]-1,V.shape[1])
        ix=np.vstack((start,link))
        n+=start.size
        faces.append(loopfaces(ix[:-1],ix[1:],s==-1))
        verts.append(V[:-1].reshape(-1,3))
        uv.append(Q[:-1].reshape(-1,2))
        mat.append(T[:-1].ravel())
        feat.append(F[:-1].reshape(-1,3))
        delta.append(blink[:-1].reshape(-1,3))
    # Occipital vault and underside of jaw. Ends close under the neck connection.
    for row,ctr,fractions in [(-1,(0,-95,103.56),[.73]),(0,(0,-105,-170.38),[.996,.988,.975,.943,.871,.77])]:
        link=ids[row]
        pts=p[row].copy()
        for q in fractions:
            m=ctr+(pts-ctr)*q
            if row==0:
                m[:,2]=-170.38+1.38*np.exp(-((1-q)/.011)**1.07)
            else:m[:,2]+=.24*q*(1-q)
            ix=np.arange(n,n+len(m));n+=len(m)
            faces.append(loopfaces(link,ix,row==0))
            verts.append(m);mat.append(np.zeros(len(m),'int8'))
            uv.append(np.c_[up*q,np.full(len(m),vp[row]+(-1 if row==0 else 1)*(1-q)*20)])
            feat.append(np.zeros_like(m));delta.append(np.zeros_like(m))
            link=ix
        # Reduce hidden cap valence in pairs. A single large extraordinary pole
        # makes limit-surface evaluation prohibitively expensive.
        while len(link)>12:
            L=len(link)
            ar=np.arange(0,(L//4)*4,4)
            select=np.r_[ar,ar+2,np.arange(4*(L//4),L)]
            select.sort()
            m=ctr+(m[select]-ctr)*.57
            ix=np.arange(n,n+len(m));n+=len(m)
            new=[]
            for j,h in enumerate(ar):
                aa,bb,cc,dd,ee=link[np.arange(h,h+5)%L]
                oo,pp,qq=ix[np.arange(j*2,j*2+3)%len(ix)]
                new.extend([[aa,bb,pp,oo],[bb,cc,dd,pp],[dd,ee,qq,pp]])
            for j in range((L//4)*4,L):
                jj=len(ix)-L+j
                new.append([link[j],link[(j+1)%L],ix[(jj+1)%len(ix)],ix[jj]])
            ff=np.array(new)
            faces.append(ff[:,::-1] if row==0 else ff)
            verts.append(m);mat.append(np.zeros(len(m),'int8'))
            uv.append(np.c_[m[:,0],np.full(len(m),vp[row]+(-1 if row==0 else 1)*20)])
            feat.append(np.zeros_like(m));delta.append(np.zeros_like(m))
            link=ix
        ts=np.stack((link,np.roll(link,-1),np.full_like(link,n)),axis=1)
        tri.append(ts[:,::-1] if row==0 else ts)
        verts.append(np.array(ctr)[None]);mat.append([0])
        uv.append([[0,vp[row]+(-1 if row==0 else 1)*20]])
        feat.append([[0,0,0]]);delta.append([[0,0,0]])
        n+=1
    out=dict(verts=np.vstack(verts),quads=np.vstack(faces),tris=np.vstack(tri),uv=np.vstack(uv),tag=np.concatenate(mat),feat=np.vstack(feat),blink=np.vstack(delta))
    assert len(out['verts'])==n
    return out
def normals(m):
    P=m['verts'];F=m['quads']
    a,b,c,d=P[F].transpose(1,0,2)
    w=np.cross(d-b,c-a)
    n=np.zeros_like(P)
    for k in range(4):
        for j in range(3):n[:,j]+=np.bincount(F[:,k],weights=w[:,j],minlength=len(P))
    return unit(n)
def save(data,path=WORK/'face.npz'):
    np.savez(path,**{k:v.astype('float32' if v.dtype.kind=='f' else 'int32') for k,v in data.items()})
if __name__=='__main__':
    m=mesh()
    print({k:v.shape for k,v in m.items()})
    diag(m['verts'][m['quads']])
    save(m)
