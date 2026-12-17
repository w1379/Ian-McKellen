"""Dress the q03 locks after the rain. All lengths inside comb() are mm.
The first turns under the steel and all barycentric bindings stay at rest.
Branches follow the same 19 x 3 guide bundles per side as src/locks.py.
"""
import numpy as np

def smooth(a,b,x):
    t=np.clip((x-a)/(b-a),0.,1.)
    return t*t*(3.-2.*t)
def comb(points,side,amount=1.):
    rng=np.random.default_rng(78346+side*79)
    p=points.astype('f')*1.e3
    n,h,_=p.shape
    if n!=19*3*171 or h!=44:raise ValueError('Requires q03 occipital guides')
    t=np.linspace(0.,1.,h,dtype='f')[None,:]
    def g(size,width=1.,mid=0.):
        return rng.normal(mid,width,(n//size,1)).repeat(size,axis=0).astype('f')
    def uniform(size,a=0.,b=1.):
        return rng.uniform(a,b,(n//size,1)).repeat(size,axis=0).astype('f')
    def envelope(q):
        # Local low-pass along the arc, with extrapolated instead of pinned ends.
        r=q
        for _ in range(7):
            z=r.copy()
            z[:,1:-1]=.235*r[:,:-2]+.53*r[:,1:-1]+.235*r[:,2:]
            r=z
        return r
    def mean(q,n0):
        return q.reshape(-1,n0,h).mean(axis=1).repeat(n0,axis=0)
    x,y,z=p.transpose(2,0,1)
    guide=np.arange(n,dtype=np.int32)[:,None]//513
    layer=np.arange(n,dtype=np.int32)[:,None]//171%3-1
    # Unlock progressively lower down the sides. Nothing in the rolled rim moves.
    outer=np.arctan2(side*x,92.-y)
    outer=np.where(outer<0,outer+np.float32(2.*np.pi),outer)
    radius=np.hypot(x,92.-y)
    release=smooth(.12,.56,t)*smooth(-69.,-99.,z-.105*np.maximum(0.,90.-y))
    release*=smooth(-.5,6.,-z-62.-23.*smooth(123.,50.,np.degrees(outer)))
    behind=smooth(4.5,16.5,guide)
    edge=smooth(12.5,1.,guide)
    middle=np.sin(np.clip((guide-1.)/14.,0.,1.)*np.pi)
    dry=(uniform(1)<.044).astype('f')
    combed=uniform(19,.17,.91)
    weight=(1.-.9*dry)*combed
    phase=uniform(19,-np.pi,np.pi)
    phase2=uniform(171,-np.pi,np.pi)
    slow=uniform(19,3.7,7.2)
    end=smooth(.36,1.,t)
    drag=end*(1.-.23*behind)
    splay=(.74*weight+.21)*smooth(.2,.73,t)
    # A few longer, almost straight runs break the repeated corkscrews.
    fatigue=uniform(171,.18,.65)*(1.-.44*dry)
    for q in [radius,outer,z]:
        strands=mean(q,19)
        guides=envelope(mean(q,171))
        q+=splay*(strands-q)
        along=guides[:,9:10]+(t-9./43.)*(guides[:,-1:]-guides[:,9:10])/(1.-9./43.)
        q+=(along-guides)*fatigue*smooth(.20,.51,t)*(1.-.24*end)
    # Wet tails break into slender groups. Gravity acts in the direction
    # of the back, and a few dry filaments blow across them in counterflow.
    curl=t*slow+phase
    irregular=(.54+.62*combed+.76*dry)
    ra=(1.53+.49*edge)*np.sin(curl)+1.21*np.cos(6.46*t+phase2)
    va=1.85*np.cos(curl)+1.27*np.sin(6.525*t+phase2)
    radius+=ra*irregular-1.74-2.66*edge-.86*middle+.81*layer
    radius+=drag*(g(19,1.93)+g(171,1.226)+dry*g(1,3.31))
    radius+=(.236+.481*dry)*np.sin(t*uniform(1,15.,30.)+uniform(1,-np.pi,np.pi))
    comb_back=2.48+middle*5.1+edge*3.07
    comb_back=comb_back+end*(3.82*edge+5.46*middle+g(171,2.39)+g(19,2.531))
    outer+=(comb_back+va*irregular+drag*dry*g(1,5.9))/np.maximum(47.,radius)
    # Preserve a small, irregular cooling gap above the stiff collar.
    down=g(171,2.17)+g(19,3.31)+g(1,1.63)+dry*g(1,4.75)
    z=z-drag*(down+4.26*edge+4.37*middle+1.3)
    z+=1.43*irregular*np.sin(curl+.42)+.73*np.sin(6.21*t+phase2)
    z+=np.maximum(0.,-z-150.)*.62
    # Longer ribbons are pressed by the gorget. Endpoints lie on different
    # axial planes. Use polar angles so the rear curls do not cut through the
    # head while travelling around the nuchal line.
    # mm   x    y    z    normal bias   direction of the last loose turn
    guide_end=np.array([
        (67,102,-167, 1.6, -2.),(64, 79,-152,-1.2,  6.),(65, 83,-159, .3,-3.),
        (68, 94,-167,-1.7,  8.),(76,115,-159, 2.,  4.),(64,101,-149,-1.,-2.),
        (75,106,-169, 2.8, 0.),(70,117,-160,-2.2, 6.),(68,126,-165,3.1,-5.),
        (66,137,-153, 1.8, 4.),(70,127,-156,-.6,-5.),(51,149,-166,1.3, 5.),
        (44,158,-158, 1.5, 1.),(42,155,-163,-1.,-4.),(40,155,-165,2.1, 3.),
        (33,161,-154,-2.3, 1.),(21,165,-168, 2.,-4.),( 8,172,-153, .7, 2.),
        (-8,166,-161, 1.6,-4.)],np.float32)
    tx,ty,tz,kick,wave=(e[guide].astype('f') for e in guide_end.T)
    ta=np.arctan2(tx,92.-ty)
    ta+=np.where(ta<0,np.float32(2.*np.pi),0.)
    ta+=(g(171,3.5)+g(19,1.84)+side*1.37+layer*1.2)/71.
    tr=np.hypot(tx,92.-ty)+2.05*layer+g(171,2.87)+g(19,1.65)
    tz=tz+g(171,4.97)+g(19,3.18)+g(1,2.493)+dry*g(1,5.11)-.75*layer
    tail_weight=smooth(.206,1.13,t)**1.16
    for q,target,f in [(radius,tr,.805),(outer,ta,.885),(z,tz,.961)]:
        q+=f*tail_weight*(target-mean(q,171)[:,-1:])
    open_end=smooth(.25,.94,t)
    # Opening and reunion of successive wet bundles. Preserve the individual
    # curves at the tips, including a few contrasting dry filaments.
    tail_curve=uniform(171,4.43,7.86)*t+phase2
    radius+=open_end*(kick+1.986*np.sin(tail_curve)-1.146)
    outer+=open_end*(wave+3.6*np.cos(tail_curve+.27))/np.maximum(53.,radius)
    z-=end*(2.194+2.*edge)
    focus=(.622+.33*weight)*open_end*(1.-.879*dry)
    for q,amp in [(radius,1.43),(outer,.023),(z,1.26)]:
        q+=focus*(mean(q,19)-q)+open_end*amp*np.sin(phase+t*6.21)
    # Keep the basal fibres just clear of the measured cylindrical envelope.
    narrow=61.4+3.68*smooth(69.,115.,y)+9.81*smooth(104.,173.,y)+1.44*end
    narrow+=.95*np.sin(phase+3.*t)-.58
    radius+=np.logaddexp(0.,1.31*(narrow-radius))/1.31
    q=np.stack([side*np.sin(outer)*radius,92.-np.cos(outer)*radius,z],axis=-1)
    out=points+(q*.001-points)*(release*amount)[:,:,None]
    return out.astype('f')
