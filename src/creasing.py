"""Secondary skin tension lines, scored in the UV chart in millimetres.
The two sides are traced separately. The paths turn over the rolled lid by
following the construction rings and remain attached to the same skin cells.
"""
from anatomy import *
from numba import njit
@njit(cache=True)
def deposit(layer,xy,h,w,lip):
    n=layer.shape[0]
    for j in range(1,len(xy)-1):
        x,y=xy[j]
        dx=(xy[j+1,0]-xy[j-1,0])*.5;dy=(xy[j+1,1]-xy[j-1,1])*.5
        step=sqrt(dx*dx+dy*dy)
        if step<.00001:continue
        px=dy/step;py=-dx/step
        W=max(.71,w[j]);L=max(1.22,W*1.21)
        strength=h[j]*min(1.9,step)/(1.77245*L)
        m=max(3.46*W,2.82*L)
        for row in range(max(0,int(y-m)),min(n,int(y+m+1.))):
            for col in range(max(0,int(x-m)),min(n,int(x+m+1.))):
                s=((col-x)*px+(row-y)*py)/W
                t=((row-y)*px-(col-x)*py)/L
                v=strength*exp(-t*t)
                ridge=.39*exp(-.625*(s-lip*1.74)**2)
                bank=.13*exp(-.49*(s+lip*1.81)**2)
                layer[row,col]+=v*(ridge+bank-exp(-s*s))
def score(field,m):
    n=field.n
    pitch=field.p
    layer=np.zeros((n,n),np.float32)
    r=np.random.default_rng(127514)
    def etch(pts,width,depth,bank=1.,irreg=.08):
        pts=np.asarray(pts)
        span=np.linalg.norm(np.diff(pts,axis=0),axis=1)
        pts=pts[np.r_[True,span>.36]]
        if len(pts)<2:return
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1)/pitch)]
        length=s[-1]
        cs=CubicSpline(s,pts,bc_type='natural')
        t=np.linspace(0,length,max(13,round(length*pitch*2.46)))
        tn=t/length
        rng=r.uniform(0,6.28,8)
        path=cs(t)
        direction=unit(cs(t,1))
        shift=irreg*(.43*sin(t*3.15+rng[0])+.71*sin(1.72*t+rng[1])+.27*cos(7.35*t+rng[2])+.14*sin(13.6*t+rng[7]))
        path+=np.c_[direction[:,1],-direction[:,0]]*(shift*pitch)[:,None]
        pressure=ramp(tn,0.,r.uniform(.1,.35))*ramp(tn,1.,r.uniform(.6,.88))
        exposure=1+.27*sin(1.3*t+rng[3])+.21*sin(4.61*t+rng[4])+.097*sin(13.64*t+rng[5])
        w=pitch*width*(.73+.27*pressure)*(.99+.17*sin(2.17*t+rng[6])+.13*cos(5.1*t+rng[1]))
        deposit(layer,path,pressure*depth*exposure,w,bank)
    def cut(xyz,width,depth,**kw):
        etch(field.locate(xyz),width,depth,**kw)
    p=m['verts'];f,k,t=m['feat'].T
    atlas=m['atlas']*np.array([n,-n])+[0,n]-.5
    def lid(side,zone):
        ids=np.flatnonzero((f==zone)&((p[:,0]*side>0) if side else True)&(k>.1))
        levels=np.unique(k[ids])
        rings=np.stack([ids[k[ids]==j] for j in levels])
        ts,ix=np.unique(t[rings[0]],return_index=True)
        grid=atlas[rings[:,ix]]
        fx,fy=[RectBivariateSpline(levels,ts,o) for o in grid.transpose(2,0,1)]
        def path(q):
            a,b=np.asarray(q).T
            return np.c_[fx.ev(b,a),fy.ev(b,a)]
        return path
    for side in (-1,1):
        top=lid(side,1);bottom=lid(side,-1)
        # Folds from the orbital ligament toward the upper margin, long at the
        # canthus, breaking up into short hatching over the tarsus proper.
        for centre in np.arange(18.9,44.6,.51):
            start=centre+r.uniform(-.29,.29)
            move=r.normal((centre-32)*.077,.86)
            k0=r.uniform(2.38,5.81)
            k1=k0+r.uniform(1.21,5.64)
            a=np.linspace(k0,k1,6)
            q=np.linspace(0,1,6)
            x=start+q*move-.53*sin(q*pi)*np.sign(start-31.1)+r.uniform(-.15,.15,6)
            etch(top(np.c_[x,a]),r.uniform(.041,.117),r.uniform(.014,.061),r.choice([-1,1]),irreg=.041)
        # Deeper branching creases in the thin inner half of the lid.
        for k0 in range(8):
            u=r.uniform(19.6,30.6)
            pts=[[u,3.02],[u+r.uniform(.07,.65),4.46],[u+r.uniform(.01,.62),6.01],[u-r.uniform(.1,1.44),7.79]]
            etch(top(pts),r.uniform(.087,.188),r.uniform(.031,.078),irreg=.052)
        for mid in np.arange(6.17,13.5,1.39):
            u=r.uniform(24.,35.)
            pts=np.c_[np.linspace(u,min(44.43,u+r.uniform(7,16)),7),mid+.71*sin(np.linspace(0,3.6,7)+3.8)+r.uniform(-.24,.24,7)]
            etch(top(pts),r.uniform(.075,.18),r.uniform(.031,.074),irreg=.068)
        # Small lines distributed along the wet/dry transition of both lips of the lid.
        for trace in [top,bottom]:
            for j in range(49):
                x=r.uniform(19.1,44.4)
                w=r.uniform(.27,.97)
                pts=[[x,.18],[x+.06,.39],[x+r.uniform(-.24,.23),.7],[x+r.uniform(-.34,.36),.7+w]]
                etch(trace(pts),r.uniform(.032,.069),r.uniform(.012,.035),irreg=.034)
        for j in range(56):
            u=r.uniform(18.4,41.4)
            b=r.uniform(2.18,13.22)
            a=r.uniform(2.,12.)
            q=np.linspace(0,1,7)
            points=np.c_[u+q*min(a,44.86-u),b+r.uniform(-2.49,3.1)*q+.54*sin(q*4.27+u)]
            etch(bottom(points),r.uniform(.047,.159),r.uniform(.016,.067),r.choice([-1.,1.]),irreg=.054)
        # Thin, irregular superficial lines flow radially into the temple.
        for pt in [((39,-8.5),(44,-6.74),(49,-6),(52.4,-4.13),(54.4,-3.92)),
                   ((44,-4),(47,-4.36),(50,-3.17),(52,-.4),(53.62,.48)),
                   ((46,-6),(48.27,-5.98),(51.85,-7.12),(55.12,-9.3)),
                   ((40,-17),(43,-16),(46,-17),(51,-14.4),(56,-14.71)),
                   ((32,-14.7),(37,-17),(42.75,-18.4),(47,-21.56),(50,-28.4)),
                   ((37,-10.5),(41,-11.7),(46,-14.1),(47.7,-16.69)),
                   ((31,-22),(36,-22.3),(43,-25.6),(47,-29),(48,-33.8),(49.6,-43.7)),
                   ((30,-23),(35,-25),(40,-26),(44.27,-30),(46.18,-36),(46.25,-43.52)),
                   ((43,-13),(46.81,-15.01),(49.81,-20.67),(53,-25.02))]:
            cut(np.asarray(pt)*[side,1]+r.uniform(-.61,.62,(len(pt),2)),r.uniform(.098,.205),r.uniform(.047,.11))
        for j in range(101):
            y=r.normal(-9.61,6.76)
            x=r.uniform(37.24,52.69)
            t0=r.uniform(-.71,.51)
            q=np.linspace(0,1,5)
            w=r.uniform(2.07,9.3)
            pts=np.c_[side*(x+q*w),y+t0*q*w+.4*sin(q*4.28+x)]
            cut(pts,r.uniform(.041,.115),r.uniform(.019,.06),irreg=.07)
        for j in range(144):
            y=r.uniform(-84.34,-13.48)
            x=r.uniform(21.,49.1)
            w=r.uniform(2.12,9.97)
            q=np.linspace(0,1,6)
            slope=clip((36.-x)*.052+.016*(y+44)+r.normal(0,.41),-.67,.87)
            pts=np.c_[side*(x+slope*q*w+.32*sin(q*4.28+x)),y-q*w]
            cut(pts,r.uniform(.047,.128),r.uniform(.017,.061),irreg=.079)
    # Additional incipient cracks around the mouth. They follow the radial
    # lines on the outer lip, fading before entering the oral mucosa.
    for j in range(121):
        x=r.uniform(-25.1,25.1)
        side=r.choice([-1.,1.])
        length=r.uniform(1.7,5.64)
        a=np.linspace(0,1,5)
        t0=r.uniform(.16,1.69)
        pts=np.c_[x+(.04*x+r.normal(0,.26))*a,-71.33+side*(t0+a*length)]
        cut(pts,r.uniform(.046,.117),r.uniform(.019,.059),irreg=.047)
    # The red lip carries a small number of deep transverse splits. The
    # short vertical grooves change direction on either side of these.
    upper=lid(0,2);lower=lid(0,-2)
    def lip_path(wet,coords,w,h,reverse=-1.):
        etch(wet(coords),w,h,reverse,irreg=.037)
    lip_path(lower,[[-18.7,3.41],[-15.,3.63],[-12.63,3.98],[-8.2,3.35],[-6.6,3.86],[-3.2,3.46],[.6,4.17],[5.96,3.76],[9.31,3.83],[12.91,3.31],[17.15,3.52],[19.97,3.03]],.116,.124)
    lip_path(lower,[[.61,4.62],[3.66,4.14],[7.67,4.46],[11.86,3.87],[14.23,4.11],[15.43,3.69]],.124,.091)
    lip_path(lower,[[-14.69,4.11],[-7.26,4.75],[-3.61,4.39],[1.,4.78],[4.61,4.41]],.089,.096)
    lip_path(lower,[[-18.,1.53],[-15.34,1.86],[-13.21,1.64],[-10.46,1.78],[-8.36,1.45],[-5.61,1.74]],.151,.094,1.)
    lip_path(upper,[[-19.35,1.19],[-14.6,1.84],[-10.2,1.61],[-5.26,2.51],[-2.63,2.31],[.71,2.63],[4.56,2.24],[9.76,2.14],[14.4,2.52]],.103,.102)
    for rim,slip in [(lower,1.),(upper,-1.)]:
        for j in range(25):
            x=r.uniform(-22.4,22.4)
            t0=r.uniform(.16,3.96)
            dist=r.uniform(2.6,12.3)
            if x+dist>25.:dist=-dist
            a=np.linspace(0.,1.,7)
            pts=np.c_[x+a*dist,t0+.37*sin(3.8*a+x)+r.uniform(-.74,.97)*a+r.uniform(-.12,.12,7)]
            lip_path(rim,pts,r.uniform(.041,.106),r.uniform(.022,.083))
        for j in range(60):
            x=r.uniform(-21.4,21.8)
            t0=r.uniform(.14,2.63)
            dist=r.uniform(1.39,4.01)
            a=np.linspace(0.,1.,6)
            drift=r.normal(.0,.45)+slip*.039*x
            pts=np.c_[x+a*drift+.194*sin(4.97*a-x)+r.uniform(-.12,.12,6),t0+a*dist]
            lip_path(rim,pts,r.uniform(.054,.149),r.uniform(.035,.116),slip)
            if j%3==0:
                tip=pts[2]+[r.uniform(-.19,.17),r.uniform(-.1,.17)]
                end=tip+[r.choice([-1,1])*r.uniform(.27,1.21),r.uniform(.39,1.76)]
                lip_path(rim,np.linspace(tip,end,3),.067,.068,-slip)
    return np.clip(layer,-.182,.104)
