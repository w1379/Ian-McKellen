"""Deterministic pigment, relief and optical response synthesis on the rest surface.
Runs in CPython. Inputs are numerical fields and editable region definitions.
The renderer needs no external source photographs or camera projection.
"""
from anatomy import *
from atlas import surface
from numba import njit,prange
import cv2,sys,argparse,time
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

@njit(cache=True)
def spots(a,centres,amplitudes,rx,ry,ang,exponent):
    # Elliptical follicle pits, spots, subtle relief and capillary reservoirs.
    # Variable edge falloff prevents repeated uniform circular brush marks.
    n=a.shape[0]
    for j in range(len(rx)):
        X,Y=centres[j,0],centres[j,1]
        w,h=rx[j],ry[j]
        ca=cos(ang[j]);sa=sin(ang[j])
        lx=max(0,int(X-2.8*max(w,h)))
        hx=min(n,int(X+2.8*max(w,h))+1)
        ly=max(0,int(Y-2.8*max(w,h)))
        hy=min(n,int(Y+2.8*max(w,h))+1)
        amp=amplitudes[j];e=exponent[j]
        for y in range(ly,hy):
            b=y-Y
            for x in range(lx,hx):
                r=x-X
                p=(ca*r+sa*b)/w
                q=(ca*b-sa*r)/h
                t=p*p+q*q
                if t<7.82:
                    if e==0.:
                        # A shallow rounded rim with an offset central pit.
                        f=1.2*exp(-t*1.42)-.2*exp(-t*.3)
                    else:
                        f=exp(-(t**e))
                    a[y,x]+=f*amp

@njit(cache=True,parallel=True)
def fissures(X,Y,seeds):
    # Network of superficial skin lines. Shear and domain warp are applied first.
    # The closest two irregular cells define a fine groove with a rounded bottom.
    h,w=X.shape;sh,sw=seeds.shape[:2]
    out=np.zeros_like(X)
    for j in prange(h):
        for i in range(w):
            x,y=X[j,i],Y[j,i]
            m=10.;second=11.
            for rr in range(int(np.floor(y))-1,int(np.floor(y))+2):
                for cc in range(int(np.floor(x))-1,int(np.floor(x))+2):
                    k=rr%sh;l=cc%sw
                    dx=cc+seeds[k,l,0]-x;dy=rr+seeds[k,l,1]-y
                    r=dx*dx+dy*dy
                    if r<m:
                        second=m;m=r
                    elif r<second:second=r
            gap=sqrt(second)-sqrt(m)
            out[j,i]=.23-exp(-(gap/.106)**2)
    return out

def skin_terms(n):
    """Sample the six effective contributions on the handmade rest UV chart.

    The files carry signed coefficients, split by byte for compression.
    Both sums undo adjacent differences modulo 65536. No colour photograph,
    projection, lighting field or unused image margin is needed at rebuild time.
    """
    blocks=[('micro',('grain','pads','bump')),('chroma',('pigment','blood','gold'))]
    out=[]
    for file,keys in blocks:
        with np.load(Path(__file__).with_name(file+'.npz'),allow_pickle=False) as data:
            for name,scale in zip(keys,data['units'],strict=True):
                q=data[name+'_hi'].astype('uint16')
                q<<=8
                q|=data[name+'_lo']
                np.cumsum(q,axis=0,dtype='uint16',out=q)
                np.cumsum(q,axis=1,dtype='uint16',out=q)
                q=q.view('int16')
                if q.shape!=(n,n):
                    mode=cv2.INTER_CUBIC if n>q.shape[0] else cv2.INTER_AREA
                    q=cv2.resize(q.astype('float32'),(n,n),interpolation=mode)
                out.append((q,scale/32760.))
    return out

class Fields:
    def __init__(self,n):
        self.n=n
        self.p=n/196.
        self.grids={}
        self.seed=26841
        self.cells=np.random.default_rng(971001).uniform(.03,.97,(151,137,2)).astype('float32')
    def noise(self,seed,pitch,X,Y,stretch=1.,rotate=0.,skew=0):
        # pitch in anatomical millimetres of the face chart
        ratio=1./pitch
        x=(X*cos(rotate)+Y*sin(rotate))*ratio+137.
        y=(Y*cos(rotate)-X*sin(rotate))*ratio/stretch+58.84+skew*x
        if seed not in self.grids:
            rng=np.random.default_rng(self.seed+seed)
            # Wrap the lattice in floating point BEFORE converting to OpenCV
            # coordinates. Out-of-range cubic taps must never clamp an axis.
            size=(1283,1423) if pitch<.255 else (433,521)
            g=rng.standard_normal(size,dtype=np.float32)
            self.grids[seed]=np.pad(g,3,mode="wrap")
        grid=self.grids[seed]
        sx=(np.asarray(x,dtype='float32')%(grid.shape[1]-6))+3.
        sy=(np.asarray(y,dtype='float32')%(grid.shape[0]-6))+3.
        return cv2.remap(grid,sx,sy,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)*1.166
    def physical(self,AT):
        self.AT=AT
        # Small nearest-point database for anatomical marks.
        step=max(1,self.n//1050)
        xyz=AT[::step,::step,:3]
        X,D,Z=np.moveaxis(xyz,-1,0)
        j,i=np.where((D>-38)&(AT[::step,::step,8]>.5)&(Z>-119)&(Z<50)&(AT[::step,::step,3]>.21))
        self.locator=cKDTree(xyz[j,i][:,[0,2]])
        self.pixels=np.c_[i,j]*step
    def locate(self,xz):
        return self.pixels[self.locator.query(np.atleast_2d(xz))[1]].astype('float32')
    def makepits(self):
        n=self.n;p=self.p
        out=np.zeros((n,n),'float32')
        rng=np.random.default_rng(177426)
        count=168275
        qp=(rng.uniform(0,1,(count,2))*n).astype('float32')
        i,j=np.minimum(qp.astype('int32'),n-1).T
        t=self.AT[j,i];x,d,z=t[:,0:3].T
        a=abs(x)
        muzzle=bell(a,z,12,-79,31,32)
        lid=bell(a,z,32,-1,16,10.2)
        nose=bell(a,z,7,-33,13,13)*ramp(d,9,17)
        cheek=bell(a,z,29,-34,18,14)
        freq=.63+.32*nose+.19*cheek+.17*muzzle-.29*lid
        retain=(rng.random(count)<freq)&(t[:,4]<.9)&(t[:,8]>.5)
        # Normalised dimensions. Scale tapered down in the throat and occiput.
        size=clip(rng.lognormal(-.18,.39,count),.36,2.05)
        rad=(.076+.049*nose+.022*cheek+.017*muzzle-.019*lid)*size
        angle=np.sign(x)*.4+rng.normal(0,.97,count)+.11*z
        # A variable elliptical aspect ratio along tension.
        magn=(.86+1.47*nose+.64*cheek+.5*muzzle-.51*lid)
        amp=clip((size**.57)*magn*clip(rng.normal(.91,.36,count),.11,1.92),.09,3.1)
        xt=rad*p*clip(rng.normal(1.34,.26,count),.72,2.3)
        yt=rad*p
        spots(out,qp[retain],amp[retain],xt[retain],yt[retain],angle[retain],np.zeros(retain.sum()))
        return out


    def islands(self):
        n=self.n;p=self.p
        rng=np.random.default_rng(484751)
        yy=np.zeros((n,n),'float32')
        def scatter(points,rad,amp,mult=1.0):
            cnt=len(points);s=np.array(rad)*p
            stretch=clip(rng.normal(1.19,.32,cnt),.81,1.91)
            ang=rng.uniform(-pi,pi,cnt)
            power=clip(rng.lognormal(.15,.51,cnt),.54,2.72)
            spots(yy,points,np.array(amp)*mult,s*stretch,s,ang,power)
        # Photographic anchors. Distinct small sunspots and two melanocytic points.
        points=np.array([[-16.1,-38.56,.39,.65],[1.41,-84.16,.35,1.23],
            [-7.62,-12.71,.31,.55],[18.78,-56.14,.48,.61],[48.31,-35.21,.63,.77],
            [-27.28,-28.78,.48,.68],[36.41,-46.83,.49,.53],[-47.83,-40.29,.91,.5],
            [38.88,2.48,.36,.59],[57.42,-22.63,.64,.51],[44.07,17.41,.47,.41],
            [33.41,27.71,1.49,.34],[-3.13,-98.54,.47,.41],[18.11,-6.45,.33,.45],
            [-57.3,-42.51,1.03,.74],[58.3,-41.7,.87,.69],[47.13,-71.58,.83,.61]])
        scatter(self.locate(points[:,:2]),points[:,2],points[:,3])
        for cnt,r,mul in [(530,.92,.299),(4300,.38,.203),(25022,.153,.166)]:
            pts=(rng.random((cnt,2))*n).astype('float32')
            i,j=pts.astype('int32').T
            h=self.AT[j,i,:]
            x,d,z=h[:,:3].T
            c=1.+1.38*bell(abs(x),z,47.5,-38,13,23)+.61*bell(abs(x),z,34,23,21,22)
            c*=.81+.3*bell(abs(x),z,16,-36,14,24)
            rad=clip(rng.lognormal(-.31,.47,cnt),.21,2.78)*r
            amplitude=mul*clip(rng.lognormal(-.76,.64,cnt),.067,2.74)*c
            scatter(pts,rad,amplitude)
        return yy
    def blood(self):
        # Rosacea, capillary beds, faint branching below the dermis
        n=self.n;p=self.p
        rng=np.random.default_rng(722936)
        out=np.zeros((n,n),'float32')
        foci=np.array([[4.6,-36.8,.84,.64],[6.84,-37.93,.61,.34],[2.14,-40.62,1.51,.23],
            [-4.4,-34.25,.59,.69],[-3.36,-25.1,.39,.75],[9.37,-29.67,.28,.54],[2.69,-38.09,.43,.94],[3.53,-40.11,.45,.69],[-13.25,-37.11,.47,.67],[-8.44,-40.37,.46,.69],[.52,-84.56,.38,.7],
            [-32.63,-54.86,.88,.77],[28.71,-25.27,.65,.42],[4.28,-17,.47,.54]])
        points=self.locate(foci[:,:2])
        spots(out,points,foci[:,3],p*foci[:,2],p*foci[:,2]*1.13,rng.random(len(foci))*pi,np.ones(len(foci)))
        for count,r,s in [(510,.58,.51),(5100,.23,.44),(15283,.11,.25)]:
            points=(rng.uniform(0,n,(count,2))).astype('float32')
            size=clip(rng.lognormal(-.18,.39,count),.25,2.73)*r*p
            amp=rng.uniform(.06,1.29,count)*s
            spots(out,points,amp,size*rng.uniform(.65,1.72,count),size,rng.random(count)*pi,np.ones(count))
        fine=np.zeros((n,n),'uint8')
        def branch(pos,angle,length,w,strength,it):
            g=angle;xx,yy=pos
            pts=[]
            count=max(3,int(length/.18))
            h=length*p/count
            for j in range(count):
                g+=.119*(angle-g)+rng.normal(0,.267)
                xx+=h*cos(g);yy+=h*sin(g)
                pts.append([xx,yy])
            pts=np.array(pts)
            cv2.polylines(fine,[(pts*16).astype('int32')],False,min(255,int(strength*255)),max(1,round(w*p)),cv2.LINE_AA,shift=4)
            if it>0:
                for k in range(rng.integers(1,4)):
                    jj=int(count*rng.uniform(.22,.91))
                    branch(pts[jj],g+(-1)**k*rng.uniform(.53,1.33),length*rng.uniform(.33,.74),w*.72,strength*.73,it-1)
        for s in [-1,1]:
            for cx,cz,w,h,ct,angle in [(13,-33,7.1,7.2,47,1.48),(1,-36,4.5,5.3,22,-.45),
                        (36,-32,8.8,7.8,62,-.38),(35,-53,9.6,12.4,27,.7),(24,-11,3.8,4.1,19,.14),
                        (22,5,3.1,2.96,16,-1.47),(34,5,5.7,1.83,23,1.34),(31,-5.7,4.3,1.69,22,.16),(47,6,6.2,9.4,16,-.93),(25,27,10.7,6.6,27,.41)]:
                xx=rng.normal(cx,w,ct)*s;zz=rng.normal(cz,h,ct)
                locs=self.locate(np.c_[xx,zz])
                for u in locs:
                    branch(u,rng.normal(angle,1.)*s,rng.uniform(.84,3.81),rng.uniform(.027,.09),rng.uniform(.21,.83),int(rng.integers(0,3)))
        # only local softness, no baked directional shade
        out+=cv2.GaussianBlur(fine.astype('float32')/255.,(0,0),p*.047)*1.35
        out+=cv2.GaussianBlur(fine.astype('float32')/255.,(0,0),p*.138)*.86
        return out


    def tile(self,i0,i1):
        p=self.p;n=self.n
        at=self.AT[i0:i1]
        x,d,z,nd,lip,lid,mu,conc,valid=np.moveaxis(at,-1,0)
        a=abs(x)
        H,W=x.shape
        Y,X=np.mgrid[i0:i1,0:n].astype('float32')
        X=(X+.5-n*.5)/p; Y=(Y+.5-n*.5)/p
        # Cell-scale variations do not slide on posed skin.
        def noise(j,size,stretch=1.,rotate=0.,skew=0):
            return self.noise(j,size,X,Y,stretch,rotate,skew)
        # Surface contributions have already been gated for visibility, hair,
        # nostrils and the eye/lip margins on the original rest chart.
        hf,pads,bump,pigment,redness,yellowness=(
            q[i0:i1].astype('float32')*scale for q,scale in self.terms)
        # Oblique view, after occlusion rejection in the intrinsic chart.
        g0,vest,lat,angle,rg,gb,_=np.moveaxis(self.EXTRA[i0:i1],-1,0)
        # Modest colour and roughness changes according to tissue type
        upper=bell(a,z,14.24,-61,22.7,11)
        lower=ramp(z,-74,-89)
        goatee=ga(a,0,30)*ga(z,-101,19)
        perioral=bell(a,z,12,-71,23.71,16.64)
        lidmask=bell(a,z,32.1,-.59,16.4,7.9)
        bag=bell(a,z,31,-11.49,15,10.6,-.22)
        tear=bell(a,z,21.53,-4.51,9.12,9.7,-.5)
        brow=bell(a,z,32.6,17.66,17,6.64,.17)
        orbit=bell(a,z,32,4.67,23.33,16.66)
        cheek=bell(a,z,38.27,-32.3,16.57,17.96,-.25)
        temple=bell(a,z,54.24,-7.19,13.5,27.12)
        bridge=bell(a,z,1.83,-12.61,8.14,16.76)*ramp(d,-4,10)
        tip=bell(a,z,4.67,-37.1,13.87,9.57)*ramp(d,11,25)
        alar=bell(a,z,16.43,-37.,7.36,9.37)*ramp(d,3,14)
        nose=ga(a,0,18.1)*ga(z,-31,19.)*ramp(d,4.,15.)
        nasal_interior=bell(a,z,11.56,-41.6,6.1,6.91)*ramp(d,9.,16.)*ramp(d,26.,21.)*ramp(nd,.5,-.31)
        neck=ramp(z,-108,-129)
        front=ramp(d,-53,-24)*ramp(z,54,32)*ramp(z,-146,-109)
        strip=ramp(z,-164,-146)*ramp(a,74,58)
        face=front*strip
        # broad diffuse vascular colour through a thin irregular envelope
        cloudy=noise(19,10.8,.77,.13)
        var=noise(14,4.84)
        fleck=noise(18,2.1,1.17,.42)
        marbling=noise(99,.86,1.44,.57)
        fine=noise(23,.32,1.38,.91)
        grain=noise(63,.128,1.19)
        finest=noise(481,.059,1.18)
        pits=self.pits[i0:i1]
        mod=1+.13*fleck+.18*marbling
        lobes=.13*cloudy+.082*var+.098*fleck+.083*marbling+.058*fine+.035*grain
        warm=.157*noise(21,13.11)+.093*noise(24,3.2)+.076*noise(28,.85)
        frost=.07*noise(32,6.7)+.071*noise(33,1.41)+.04*noise(320,.27)
        lent=self.lent[i0:i1]*clip(1.+.13*marbling+.24*fine+.091*grain,.3,1.56)
        solar=clip(.57+.52*cheek+.45*temple+.15*upper+.16*bridge-.36*lidmask,.15,1.)
        lent=clip(lent*solar*strip*(1.-.92*lip),0,1.46)
        flush=self.bed[i0:i1]*clip(.49+.86*cheek+.73*tip+.84*alar+.56*bag+.21*orbit,.4,1.62)
        flush=1.37*np.tanh((flush*(1.-.37*tip))/1.45)*strip*(1.-.72*lip)
        oc=clip(conc,-.54,.54)
        incise=self.lines[i0:i1]
        furrow=clip(-incise*14.,-.47,1.32)
        age=clip(.62+.38*face-.63*lip-.36*lid-.16*lidmask-.15*neck,.16,1.1)
        albedo=(.026*var+.019*fleck+.016*marbling+.021*fine+.014*grain+.011*finest+.025*cloudy)*age
        albedo+=pigment+np.tanh(hf/.068)*.081
        albedo-=.076*oc*face+.139*furrow+.036*tip
        albedo-=(.092+.057*nose+.032*cheek)*clip(pits,-.26,2.96)*age
        albedo+=.062*np.tanh(lat/.084)+.048*np.tanh(angle/.151)
        albedo-=.079*orbit+.074*tear+.057*lip+.062*brow
        albedo-=.11*vest
        albedo-=.158*bag+.138*lidmask+.103*brow+.119*orbit+.069*upper+.063*goatee+.137*neck+.136*tear
        albedo-=.133*lidmask+.07*bag+.146*tear+.076*orbit
        albedo+=age*(.027*marbling+.027*fine+.035*grain+.039*finest)
        albedo+=.022*noise(205,1.37,1.244,.5)+.015*noise(191,3.71,1.34)+.019*finest
        albedo+=.026*bridge+.023*noise(43,20.47)*front
        # Pigment concentrations in log-reflectance. No light or highlights multiplied in.
        haem=(.57*lobes+.41*warm-.24*frost)*age+redness
        haem+=.39*cheek+.61*tip+.26*alar+.174*bridge-.074*bag+.15*tear+.112*lidmask
        haem+=.23*np.tanh(rg/.064)+.13*ga(x,-34.4,12.3)*ga(z,-34.61,12.1)
        haem+=.13*ga(z,-100,12)*ga(a,5,21)+.17*oc*face+1.16*flush
        mel=(.19*warm+.17*lobes+.14*frost)*age+.67*lent
        carotene=yellowness+.36*warm+.17*frost+.18*np.tanh(gb/.073)
        pale=clip(.54*upper+.64*goatee+.17*temple+.23*orbit+.28*bag+.31*lidmask,0,1)
        # Linear-light reflectances.
        red=.448*np.exp(albedo+.075*haem-.82*mel-.119*lent-.047*pale-.034*carotene)
        green=.235*np.exp(albedo-.214*haem-1.28*mel-.209*lent-.061*pale-.076*carotene)
        blue=.170*np.exp(albedo-.237*haem-1.53*mel-.293*lent+.093*pale-.326*carotene)
        violet=clip(.38*bag+.47*lidmask+.52*lid+.52*tear,0,1)
        red*=1-.114*violet
        green*=1-.192*violet
        blue*=1-.123*violet
        red*=1.-.033*perioral-.037*bridge+.045*tip
        green*=1.-.091*tip+.021*neck
        blue*=1.+.066*tear+.038*temple
        # Lashes, waterline and lips. Masks originate in the intrinsic rim loops.
        lipm=clip(lip*(.944+.102*marbling+.062*fine+.046*grain+.067*fleck),0,1.)
        lm=clip(lid*(.86+.091*fleck+.054*fine),0,1)
        lipUp=ramp(z,-74.26,-69.2)
        rill=noise(511,.19,3.25,-.28)
        broken=noise(512,.62,.366,.015)*.63+noise(513,1.11,.29,.156)*.41
        age_edge=ramp(abs(x),12.,23.5)
        blanch=clip(.64+.12*cloudy+.18*marbling+.13*fine+.087*fleck-.34*furrow,0.,1.)
        dry=clip(.5+.32*marbling+.24*fine+.13*rill,.0,1.)
        lipgain=clip(1+.071*marbling+.051*fine+.058*grain+.022*rill+.043*broken+.073*var-.038*lipUp-.083*oc+.055*finest-.192*furrow+.043*blanch,.41,1.51)
        dark=clip(1.023+.095*fleck+.034*rill+.073*fine+.048*broken-.072*furrow,.51,1.46)
        eyeLight=1.+.07*fine+.031*grain
        red=mix(red,(.274+.025*lipUp+.018*age_edge)*lipgain,lipm)
        green=mix(green,(.109+.022*lipUp+.015*age_edge)*lipgain*dark,lipm)
        blue=mix(blue,(.125-.012*lipUp+.011*age_edge)*lipgain*dark,lipm)
        red=mix(red,.292*eyeLight,lm)
        green=mix(green,.105*eyeLight,lm)
        blue=mix(blue,.084*eyeLight,lm)
        red=mix(red,.361*eyeLight,mu)
        green=mix(green,.084*eyeLight,mu)
        blue=mix(blue,.068*eyeLight,mu)
        nasal_interior=np.maximum(nasal_interior,.95*vest)
        red*=1.-.56*nasal_interior
        green*=1.-.73*nasal_interior
        blue*=1.-.68*nasal_interior


        # Micro-relief. Signed millimetres, encoded independently of albedo.
        xx=X+.086*noise(61,.62)+.031*noise(74,.237)+.012*grain
        yy=Y+.097*noise(81,.72)+.043*noise(79,.241)+.016*fine
        cells=fissures((xx+.39*yy)/.582,(yy-.39*xx)/.381,self.cells)
        cells2=fissures((xx-.95*yy)/.366,(yy+.95*xx)/.69,self.cells)
        traction=noise(203,.162,3.07,.39,.13)*.6+noise(207,.29,3.8,-1.05,.22)*.67
        pores=-(.035+.006*tip+.0027*cheek)*clip(pits*mod,-.48,2.93)
        hatch=(cells*.011+cells2*.0051+traction*.0032)*clip(.67+.32*marbling+.05*var,.12,1.58)
        relief=age*(.0056*marbling+.0063*fine+.0042*grain+.0024*finest)
        relief+=age*(pores+hatch)+.0038*lent+.0024*flush
        relief+=.022*np.tanh(hf/.043)+bump
        relief=mix(relief,.0056*grain+.0036*finest+.0032*traction+.0056*fine-.011*mod*clip(pits,0,1.),.68*lidmask)
        relief=mix(relief,rill*.006+.0071*fine+.0052*grain+.0043*finest+.0033*traction+.0085*broken,lipm)
        relief*=1.-.77*mu
        relief+=age*(.0039*noise(219,.36,2.19,-.96)+.0052*noise(220,.27,1.17,-.28))*(1-.76*lid)
        relief*=1.37+.3*cheek+.13*bag-.43*neck-.39*lip
        relief+=.0029*traction*lidmask+.0067*grain*lidmask
        relief+=incise*clip(.89+.18*fine+.13*grain+.07*marbling,.45,1.29)*(1.-.8*mu)
        relief+=age*(.0049*grain+.0029*finest+.0037*noise(296,.158,.94,-.25))
        relief-=.0029*age*cloudy
        # The broad bed of each skin crease goes into geometry. Keep the
        # finer rim, pores, fissures and very small striations in the shader.
        from mesostructure import cut
        tensile=age*(.0128*noise(791,.494,2.89,-.97)+.0113*noise(792,.448,1.94,.56))*(.71+.39*temple+.66*bag+.37*cheek)
        tensile+=.019*broken*lip+.008*lidmask*noise(793,.32,2.43,-.18)
        height=cut(self,i0,nose,tip,cheek,temple,lip,bag,pads,hf,incise,pits,mod,X,Y,fine,cloudy,marbling,tensile)
        relief+=.0081*np.tanh(lat/.061)+.0048*np.tanh(angle/.096)
        relief+=.009*np.tanh(pits*.75)*age
        # Oil distribution favours nasal tip and wet tissues.
        oil=clip(.21*cheek+.42*tip+.24*bridge+.28*alar+.13*bag+.14*lidmask+.19*orbit-.13*upper-.25*goatee-.16*neck+.037*warm,-.3,.74)
        rough=.479-.19*oil-.044*lobes+.026*var+.022*fine+.021*marbling+.016*grain+.06*clip(pits,0,.8)
        rough-=.035*np.tanh(hf/.047)-.053*furrow-.015*marbling-.031*finest-.017*grain
        spec=.338+.172*oil+.028*fleck+.015*grain-.031*clip(pits,0,.64)
        scatter=.623+.053*tip+.061*alar+.077*bag+.064*lidmask+.036*cheek-.127*neck+.021*var
        rough=mix(rough,.374+.115*dry+.024*grain,lipm)
        rough=mix(rough,.416+.035*fine,lm)
        rough=mix(rough,.207+.032*grain,mu)
        spec=mix(spec,.356+.039*fine,lipm)
        spec=mix(spec,.409+.042*marbling,lm)
        spec=mix(spec,.535,mu)
        scatter=mix(scatter,.79,lipm)
        # Compress only inaccessible areas, keep a neutral bleed around UV borders.
        gain=clip((valid*.83+.17*strip)*ramp(abs(X),98.1,91.7)*ramp(Y,-96.,-91.)*ramp(Y,98,96),0,1)
        red=mix(.442,red,gain)
        green=mix(.223,green,gain)
        blue=mix(.168,blue,gain)
        relief*=gain
        rgb=np.stack([blue,green,red],axis=-1)
        specular=np.stack([clip(scatter,.42,.94),clip(spec,.145,.57),clip(rough,.155,.715)],axis=-1)
        return rgb,specular,relief,height
    def bake(self,folder):
        n=self.n
        self.terms=skin_terms(n)
        c=np.zeros((n,n,3),'uint16')
        s=np.zeros((n,n,3),'uint8')
        h=np.zeros((n,n),'uint16')
        D=np.zeros((n,n),'float32')
        for j in range(0,n,256):
            end=min(n,j+256)
            col,r,mm,H=self.tile(j,end)
            D[j:end]=H
            # 16 bit sRGB reflectance, linear response channels, 16-bit height
            encoded=1.055*np.maximum(col,.004)**(1/2.4)-.055
            c[j:end]=clip(encoded*65535+.5,0,65535).astype('uint16')
            s[j:end]=clip(r*255+.5,0,255).astype('uint8')
            h[j:end]=clip((mm/.32+.5)*65535+.5,0,65535).astype('uint16')
            if j%1024==0: print('Bands',j,end,np.median(col,axis=(0,1)).round(3),'relief rms (mm)',round(float(mm.std()),4),flush=True)
        from mesostructure import filter_map
        D=filter_map(D,self.p*.147)
        # Suppress any possible bleed of the physical field onto the seam.
        D*=np.minimum(1.,self.EXTRA[:,:,0]*2.68)
        gate=self.EXTRA[:,:,0]>.46
        print('Physical mm quantiles',np.percentile(D[gate],[0.,.1,5,95,99.9,100]).round(5),'rms',float(D[gate].std()),flush=True)
        # Do not double the slope of fine observed details.
        h=clip(h.astype(np.float32)-D*(.42*65535./.32),0,65535).astype('uint16')
        D=clip((D/.48+.5)*65535+.5,0,65535).astype('uint16')
        # Extend last valid texels along the inner returns, avoiding filter seams.
        missing=(self.AT[:,:,8]==0)
        for i in range(9):
            valid=cv2.dilate((1-missing).astype('uint8'),None)>0
            edge=valid&missing
            if not edge.any():break
            y,x=np.where(edge)
            for dx,dy in [(0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(-1,1),(1,-1)]:
                ok=~missing[(y+dy)%n,(x+dx)%n]
                u,v=y[ok],x[ok];a,b=(u+dy)%n,(v+dx)%n
                c[u,v]=c[a,b];s[u,v]=s[a,b];h[u,v]=h[a,b]
            missing[edge]=False
        folder.mkdir(parents=True,exist_ok=True)
        for name,arr in [('pigment',c),('response',s),('relief',h),('dermis',D)]:
            if not cv2.imwrite(str(folder/(name+'.png')),arr,[cv2.IMWRITE_PNG_COMPRESSION,3]):raise IOError(name)
        print('->',folder,flush=True)
def bake(n=3072,dest='skin'):
    t=time.time()
    model=np.load(WORK/'face.npz')
    print('Rasterising',n,flush=True)
    fields=Fields(n)
    fields.physical(surface(model,n))
    from mesostructure import measure
    fields.EXTRA=measure(model,n)
    print('Measuring skin',round(time.time()-t,1),flush=True)
    from creasing import score
    fields.lines=score(fields,model)
    print('Creases',float(fields.lines.min()),float(fields.lines.std()))
    fields.pits=fields.makepits()
    fields.lent=fields.islands()
    fields.bed=fields.blood()
    print('Folding layers',round(time.time()-t,1),flush=True)
    fields.bake(WORK/dest)
    print('Finished in',round(time.time()-t,1),'seconds')
if __name__=='__main__':
    import numba
    numba.set_num_threads(min(6,numba.get_num_threads()))
    with threadpool_limits(limits=1):
        bake(int(sys.argv[1]) if len(sys.argv)>1 else 3072,sys.argv[2] if len(sys.argv)>2 else 'skin')
