"""Bake a director's score into portable channel samples and shot handles for Blender."""
from envelopes import *
from performance import solve
from kinetics import apply,transform,bridge
from camera_score import SHOTS,evaluate
import numpy as np,json
from scipy.signal import savgol_filter

def sample(store,prop,y,frames):
    if y.ndim==1:
        store[prop]=subframes(y,frames)
    else:
        store[prop]=np.stack([subframes(z,frames) for z in y.T],axis=1)
def coat(q):
    T1=q['step'];w=q['walk'];air=q['air']-.47;g=q['gust']
    def wave(f,ph=0.):
        return np.sin(f*T+ph+.144*noise(int(f*2151),.319))
    wave1=wave(2.38)+.41*wave(4.99,.672)+.28*wave(7.54,.2)
    wave2=wave(3.11,.53)+.36*wave(5.65,.311)+.27*wave(7.13)
    return {
        'Respiration':.79*air-.16*q['laugh'],
        'Arm swing':.94*w*np.cos(T1-.302),
        'Weight':.79*q['shoulder_l']+.18*q['weight']/.012,
        'Gust':.293*w+.48*g+.169*g*wave1+.163*w*np.sin(2.*T1-.98),
        'Undertow':g*.64*wave2+.31*w*np.sin(T1-.93),
        'Ripple':.52*g*wave1+.14*w*np.cos(T1-.54)+.12*g*noise(473,.179)
    }
def locks(q):
    # Each ear has its own sprung mass and sees both the operator's walk
    # and the softer wave already reaching the collar. SI, 240 Hz.
    def damped(z,force,freq,damping):
        omega=2*np.pi*freq
        state=z.copy()
        vel=0.
        for i in range(1,len(z)):
            dv=(omega*omega*(z[i]-state[i-1])-2*damping*omega*vel+force[i])/RATE
            vel+=dv
            state[i]=state[i-1]+vel/RATE
        return state
    def accel(x):
        return np.gradient(np.gradient(low(x,.058)))*RATE**2
    for side,tag in [(-1.,'R'),(1.,'L')]:
        point=q['travel']+q['head']+apply(q['R'],np.array([.068*side,.108,-.049]))
        ax,ay,az=apply(q['R'].transpose(0,2,1),np.stack([accel(k) for k in point.T],axis=1)).T
        wind=q['gust']
        s=int(side)
        out=side*np.sin(6.12*T+.89*side)
        z=q['pitch']-np.rad2deg(-q['dress_rot'][:,0])
        sidewind=wind*(.97+.45*noise(88+s,.22)+.2*noise(92+s,.078))
        lateral=.00223*sidewind+.00054*q['roll']
        axial=.00256*q['walk']+.00174*wind+.000354*z
        loft=.0003+.00042*q['walk']+.00139*sidewind
        u=damped(lateral,-ax,3.61+.219*side,.447)
        v=damped(axial,-ay,3.74-.161*side,.558)
        w=damped(loft,-az,5.47+.161*side,.57)
        r=.00144*(wind+.16)*noise(3426+s,.072)+.00067*out*(q['walk']+.12)
        spin=.00138*(wind+.215)*noise(1187+s,.12)
        extra=.00181*(wind+.114)*noise(332+s,.095)
        yield tag,array(u,v,w),array(r,spin,extra),smooth(0.,15.,low(z,.119))

def traffic():
    # The red cab creeps into the rank. A southbound-to-northbound counter
    # movement is kept beyond the actor and outside the foreground crossing.
    in_y=marks(-1.,7.3,0.,10.17,6.33,26.83,10.,33.05,14.,38.86,18.07,43.09,
               20.03,43.88,21.17,44.01,22.,44.01,52.,44.01)
    out_y=marks(-1.,63.,0.,59.2,6.,36.45,10.,24.48,16.,8.28,21.1,-1.17,24.1,-3.95,25.13,-4.1,52.,-4.1)
    for name,x,y,crossfall,radius,wb,fwd in [
        ('01',-.11+.24*np.sin(in_y*.088+.734),in_y,-.048,.3368,2.886,1),
        ('08',4.59+.41*np.sin(out_y*.109),out_y,-.044,.324,2.76,-1)]:
        grade=np.arctan((bridge(y+fwd*wb)-bridge(y))/wb)
        z=bridge(y)+crossfall
        heading=np.arctan(-np.gradient(x)/np.where(abs(np.gradient(y))<1e-6,1e-6,np.gradient(y)))
        heading=np.where((y<44.) if fwd>0 else (y>-4.06),heading,0.)
        heading=low(heading,.179)+(0. if fwd>0 else -np.pi)
        xyz=array(x,y,z)
        roll=-fwd*(y-y[0])/radius
        angles=array(grade-.00022*np.sin(2.2*y),-.012*fwd+0.*y,heading)
        yield name,xyz,angles,roll

def film():
    q=solve()
    out={}
    # Half frames retain short lip contacts under a 165-degree shutter.
    frames=np.arange(-1.,1502.5,.5)
    out['frames']=frames
    for k,v in q['face'].items():sample(out,'face/'+k,v,frames)
    for k in ['travel','head','head_rot','throat','throat_rot','dress','dress_rot','swallow','air','live','gaze']:
        sample(out,k,q[k],frames)
    for k,v in coat(q).items():
        sample(out,'coat/'+k,v,frames)
    for n,main,loose,lift in locks(q):
        for channel,signal in [('fall',main),('flutter',loose),('lift',lift)]:
            sample(out,'nape/'+n+'/'+channel,signal,frames)
    for n,p,r,spin in traffic():
        for channel,signal in [('xyz',p),('rot',r),('wheel',spin)]:
            sample(out,'street/'+n+'/'+channel,signal,frames)
    # Vary spill and sky light on a shared timebase, the first movement is already in Charles' shot.
    for k,v in {
        'sun':marks(-.1,1.043,4.,.929,7.3,1.,12.53,.983,14.45,.947,18.5,.86,21.97,.855,23.9,.763,
            28.,.689,36.3,.74,41.5,.721,43.8,.706,47.74,.761),
        'earth':marks(-1,.0,12.4,.0,15.,.074,19.9,.191,23.617,.373,27.855,.812,
            36.2,.924,42.,.971,46.7,1.012,48.,1.12),
        'city':marks(-1,.962,6.7,.897,12.8,1.,21.7,1.018,29.96,1.047,44.,1.009,48.,1.122)
    }.items():sample(out,'sky/'+k,v,frames)
    shots=[]
    # Visual landmarks in local coordinates. Crop estimates include arc of the lifted head.
    pts={'R':[-.031,.001,0],'L':[.031,.001,0],'chin':[0,.002,-.119],'brow':[0,-.006,.036],'lips':[0,-.013,-.072],
         'crown':[0,.076,.12],'collar':[0,.014,-.168]}
    for j,(code,tag,a,b,lens,aperture,*rest) in enumerate(SHOTS):
        cam,ang,foc=evaluate(q,j)
        shots.append(dict(code=code,name=tag,a=a,b=b,lens=lens,fstop=aperture))
        sf=np.arange(a-4.,b+4.5,.5)
        key='camera/'+code+'/'
        out[key+'frames']=sf
        for field,y in [('position',cam),('rot',ang),('focus',foc)]:sample(out,key+field,y,sf)
        R=transform(ang).transpose(0,2,1)
        mask=(T>=(a-1)/30)&(T<=(b-1)/30)
        fields=[code]
        for k,p in pts.items():
            if k=='collar':
                center=q['dress']+apply(transform(q['dress_rot']),p)
            else:center=q['head']+apply(q['R'],p)
            ray=apply(R,center-cam)
            uv=ray[:,:2]*np.array([lens/36.,-lens/15.075])/(-ray[:,2:])+.5
            margin=uv[mask,1]
            fields.append(f'{k} {100*margin.min():.0f}..{100*margin.max():.0f}')
            if k=='R':
                x=uv[mask,0];fields.append(f'x {x.min():.2f}..{x.max():.2f}')
        print('  '.join(fields))
    out['shots']=json.dumps(shots,ensure_ascii=False)
    for k,v in out.items():
        if k!='shots' and not np.isfinite(v).all():raise ValueError(k)
    path=F/'work'/'acting';path.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(path/'score.npz',**out)
    (path/'shots.json').write_text(json.dumps(shots,indent=2),'utf8')
    print('score channels',len(out))
if __name__=='__main__':film()
