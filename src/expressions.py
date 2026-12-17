"""Static sculpt targets in head-local millimetres. Run in the external venv.
The principal movements are defined in tissue coordinates. Small per-ring
corrections protect the overlapping folds. No expression scans or bases.
"""
from anatomy import *
from sculpt import neighbours, relax

HINGE=.21
GLIDE=4.8
DROP=2.35
LATERAL=3.4
ADVANCE=2.8
def generate(path=WORK/'face.npz'):
    m=dict(np.load(path))
    v=m['verts'].astype(np.float64)
    x,d,z=v.T
    f,k,t=m['feat'].astype(float).T
    eye=abs(f)==1
    lip=abs(f)==2
    norm=np.abs(x)
    upper=f>0
    # A minimum envelope lock on the arched eyelid margins.
    lidlock=np.where(eye,ramp(k,1.9,13.8),1.)
    mask=ramp(d,-57,-12)*ramp(norm,69,46)
    # Soft contact with the helmet. The deepest moving relief is in its aperture.
    cranial=mask*ramp(z,55,23)*ramp(z,-55,-27)
    A=neighbours(m)
    bank={}
    def store(name,vec,weight=1.,passes=3):
        if not np.isscalar(weight):
            vec=vec*weight[:,None]
        if passes:
            vec=relax(vec,A,.62,passes)
        idx=np.flatnonzero(abs(vec).max(axis=1)>.000023)
        assert idx.size and np.isfinite(vec).all(),name
        bank[name+'/i']=idx.astype(np.int32)
        bank[name+'/v']=vec[idx].astype(np.float32)
        print(name,len(idx),np.max(np.linalg.norm(vec[idx],axis=1)).round(3))
    # The broad jaw contribution falls to zero toward the cervical column.
    # At the paired labial loops it is replaced by a continuous angle-dependent
    # split between the maxillary and mandibular skin. Both meet at the corners.
    u=clip((t+.58)/28.28,-1.,1.)
    a=abs(u)
    g=np.where(lip,sqrt(clip(1.-a*a,0,1)),0.)
    imp=lip*ramp(k,16.65,4.)
    bg=ramp(-z,43.5,94.)*ramp(d,-103,-28)*ramp(z,-155,-104)
    bg*=1.-.94*ramp(z,-82.,-62.)*ramp(norm,40.,12.)
    outer=(.37-.33*g*(1-.37*ramp(a,.805,.985)))*upper+(.37+.515*g*(1-.37*ramp(a,.805,.985)))*(~upper)
    w=mix(bg,outer,imp)
    w*=1.-.17*ga(norm,55,11)*ga(z,-57,23)
    def jaw(q):
        c=cos(HINGE*q);s=sin(HINGE*q)
        delta=v3(0,(d+79)*(c-1)+(z+18)*s+GLIDE*q,(z+18)*(c-1)-(d+79)*s-DROP*q)
        # lip cushion around the lower incisors and modest seal on the lateral wet return
        delta[:,1]+=q*lip*(.8+.87*ramp(k,7,-4))*g*ramp(k,13.,5.)
        pull=np.sign(x)*ga(norm,26,11)*ga(z,-70,15)*ramp(d,-45,-17)
        delta[:,0]-=q*1.04*pull
        return delta*w[:,None]
    whole=jaw(1.)
    store('JawOpen',whole,passes=6)
    store('JawArc',jaw(.5)-.5*whole,passes=6)
    seal=lip*ramp(k,-8.5,-3.15)*ramp(k,8.67,-.2)
    strain=mix(w,.328,seal)
    store('JawSlide',v3(strain*LATERAL,-.17*x/28*strain,0),passes=4)
    store('JawForward',v3(0,strain*ADVANCE,strain*.22),passes=4)
    # Orbicularis oris, upper and lower slips. The everted lip travels forward
    # while the corner recedes toward the centre of the mouth.
    comp=ramp(d,-46,-16)*ramp(z,-118,-91)*ramp(z,-36,-57)
    q=ga(z,-71.5,15.)*ga(norm,6,27)*comp
    crescent=ga(norm,22,18)*ga(z,-71,17.)*comp
    centre=g**1.18
    lipcore=imp*(1.-.25*ramp(k,-4,-10))
    short=mix(crescent,.66+.34*a,lipcore)
    proj=mix(q,1.-.33*a*a,lipcore)
    inward=(-.284*(x+.29))*short
    store('Purse',v3(inward,6.18*proj,-.12*(z+71.4)*proj),passes=5)
    over=np.where(upper,1.,-1.)
    differential=g**1.3*lip*ramp(k,13.8,2.26)
    bend=ramp(k,0,3)*ramp(k,12.7,4.24)
    store('Funnel',v3(inward*.69,4.29*proj+1.41*lip*centre*bend,
        differential*over*(2.48+.96*ga(k,3.45,2.85))),passes=5)
    # Orbicularis rounds the aperture by carrying the cheeks inwards while
    # the central lip rolls outwards. Relative compression is largest near
    # the canine teeth. Advanced jaw support keeps the canal clear.
    roundweight=lip*ramp(k,17.9,3.)*(1.-.28*ramp(k,-2.09,-10.))
    widen=(.43+.57*ga(a,.47,.36))*roundweight
    roundlip=roundweight*ramp(a,.49,.96)
    store('Round',v3(-.23*t*roundweight,1.3*widen+1.82*roundlip,
         over*g*(2.16*widen-.71*roundlip)),passes=8)
    store('LipsPart',v3(-.016*x*proj,.42*proj,differential*over*(3.04-.49*ramp(k,2.15,6.7))),passes=4)
    store('ChinRaise',v3(.036*x,1.52-.97*ga(z,-83,2.54),4.16),
        comp*bell(x,z,0,-92,22,15)*np.where(lip,ramp(k,2.74,13.61),1.),5)
    centreline=np.where(upper,1.,-1.)
    for lab,sel in [('Upper',upper),('Lower',~upper)]:
        roll=lip*sel*centre**2.3*ramp(k,10.4,4.2)
        pinch=roll*ramp(k,-.38,3.36)
        store('Roll'+lab,v3(-.015*x*pinch,-1.65*pinch-.68*roll*ramp(k,-9,-2),-centreline*1.04*pinch),passes=5)
    clamp=lip*centre**1.72*ramp(k,11,5.)
    store('LipPress',v3(.024*x*clamp,1.28*clamp,-over*clamp*(.76*ramp(k,-.13,3.18)+.65*ramp(k,1.81,5.3))),passes=4)
    for side,label in [(-1,'.R'),(1,'.L')]:
        def setkey(key,*pos,**kw):store(key+label,*pos,**kw)
        h=side*x
        def b(cx,cz,rx,rz,lean=0):return bell(h,z,cx,cz,rx,rz,lean)
        hemi=ramp(h,-9.8,10.2)
        on=(h>0.)&eye
        setkey('Blink',m['blink'],(h>0),0)
        from contraction import targets
        targets(m,side,setkey)
        from smile import fan
        fan(m,side,setkey)
        # Levator and tarsal plateau. The two leaves of the hood move together
        # through the first few rings, then unroll below the eyebrow.
        aperture=ga(t,31.1,12.6)*ramp(t,19.1,23.)*ramp(t,44.35,39.)*on
        mobile=ramp(k,14.5,4.86)*(.66+.34*ramp(k,-6,-2.))
        rise=np.where(upper,2.67,-.76)*mobile
        setkey('LidLift',v3(0,-.25*ga(k,4.5,2.6),rise),aperture,3)
        # Sphincter moves the lower lid a little farther than the upper lid.
        tighten=aperture*mobile
        squirrel=b(40.5,-11.3,13.5,10.7,.09)*lidlock*mask
        temp=ga(h,48,7.86)*ga(z,-4.+.31*(h-46),3.2)*lidlock*mask
        setkey('Squint',v3(-side*.48*temp,.59*squirrel+.14*tighten+.51*temp,
             tighten*np.where(upper,-1.31,1.67)+1.92*squirrel+.27*temp),passes=4)
        # Downcast gaze follows the superior limbus. Consume part of the
        # existing lid closure and bring the inferior lid down with the gaze.
        low=m['blink']*.407
        low[:,2]-=np.where(upper,.54,1.57)*tighten
        setkey('Downcast',low,(h>0),2)
        # Frontalis, medial and temporal portions, and corrugator/procerus.
        # Sculpt the skin pile either side of a few extant glabellar furrows.
        safe=cranial*lidlock*hemi
        inner=b(13.7,19.4,18.6,16.6,.13)
        outerb=b(38.6,18.55,15.94,15.45,-.19)
        knot=b(16.77,14.19,18.44,13.1,.14)
        brow=b(30,16.,15.35,11.87,.05)
        pleat=.22*ga(z,26.96+.59*sin(.33*h),.93)-.28*ga(z,28.57+.53*sin(.33*h),.78)
        setkey('BrowInnerUp',v3(side*.68*inner,.67*inner+pleat*ga(h,11,18),5.25*inner),safe,4)
        setkey('BrowOuterUp',v3(side*1.65*outerb,.13*outerb+pleat*ga(h,32,13),5.68*outerb),safe,4)
        corrug=ga(h,5.3+.06*(z-14),.88)*ga(z,15.5,7.25)
        ridge=ga(h,8+.26*(z-14),2.04)*ga(z,15.7,8.)
        setkey('BrowKnit',v3(side*(-2.33*knot-.52*brow),1.22*knot+.64*ridge-.49*corrug,
            -2.46*knot-1.14*brow),safe,3)
        setkey('BrowLow',v3(-side*.58*brow,.68*brow,-3.11*b(32.6,14.3,17,13)),safe,4)
        # Zygomatic lift, infraorbital bag, oblique crow's-feet.
        optic=ramp(-z,.7,19.9)*ramp(k,-2.1,3.5)
        free=np.where(eye,mix(lidlock,optic,.86)*ramp(k,16.,12.)+lidlock*ramp(k,12.,16.),1.)
        cheeks=mask*free*hemi*ramp(z,-75,-50)*ramp(z,17,-2)
        bulk=b(33,-26,18,17,.05)
        bag=b(32.3,-15,15,10,-.13)
        crow=.43*ga(z,-9.46+.09*(h-46),1.27)-.38*ga(z,-7.93-.08*(h-46),.94)
        crow*=ga(h,47.8,10.)
        setkey('CheekLift',v3(side*(1.19*bulk+.13*bag),1.54*bulk+.44*bag+crow,
          3.96*bulk+1.89*bag),cheeks,4)
        fold=b(13.7,-29.27,9.15,13.45,.05)
        bridge=ga(h,7.4,5.98)*(ga(z,-11.7-.43*h,1.34)-ga(z,-9.55-.43*h,1.18))
        sneer=b(17.9,-42.51,11.94,13.52)
        nose=ramp(d,-10,4)*lidlock*hemi*ramp(z,-68,-53)
        setkey('NoseScrunch',v3(.68*side*fold,1.12*fold+.45*bridge+.46*sneer,
             2.17*fold+2.38*sneer),nose,4)
        wing=b(18.6,-41.12,7.23,8.4,.19)
        setkey('Nostril',v3(side*2.16,.23,.65),wing*nose,4)
        # Corner pulls are a continuous warp across both lips.  Preserve the
        # vermilion contact line by applying identical pull to both wet margins.
        lowerface=ramp(d,-48,-19)*ramp(z,-122,-98)*ramp(z,-21,-45)*ramp(h,-7,7)
        sideblend=ramp(t*side,-9.6,9.6)
        layer=lip*sideblend*ramp(k,14.5,3.)
        corner=b(28.8,-70.66,18.7,15.9,-.14)*lowerface
        spread=b(26.9,-70.4,19.2,14.68)*lowerface
        side_cheek=b(39.4,-51.25,18.,19.,.66)*lowerface
        mouthline=b(20,-70.69,21.2,10.1)*lowerface
        smile=corner*.86+.24*side_cheek
        side_lip=g**.86*ramp(k,14.2,3.2)*lip*sideblend
        side_tissue=ramp(k,8.71,3.52)*lip*sideblend
        # Position of mouth corners and lift of modiolus. Reduce excess
        # movement of the commissure on the deepest face of the reflected lip.
        retract=ramp(k,-1.24,-10)*lip
        sail=1.-.17*retract
        upperpull=g**1.23*layer*upper
        lowerpull=g**1.27*layer*(~upper)
        edge=1.-.44*retract
        setkey('Smile',v3(side*(4.79*smile+1.18*side_cheek),(-2.51*smile-.85*mouthline)*edge+1.71*side_cheek,
              (8.98*smile+.72*upperpull+.64*mouthline)*sail),passes=6)
        # Zygomatic pull on an open mouth carries the modiolus upward,
        # leaving the central lower lip almost horizontal. A direct superposition
        # of a closed-mouth smile and jaw rotation produces a sharp V there.
        flatten=lip*sideblend*g**.63*(1.-.33*retract)
        upper_arc=ga(a,0.,.486)*upper*ramp(k,17.7,1.65)
        lower_arc=(~upper)*ramp(k,17.95,1.69)
        rollout=(.72+11.34*a**1.71)*lower_arc*ramp(a,1.014,.764)
        glide=flatten*(2.38*upper_arc-rollout)
        setkey('SmileArc',v3(side*.49*flatten*lower_arc,flatten*(1.21*lower_arc-.38*upper_arc),glide),passes=7)
        setkey('Frown',v3(side*1.25*corner,-.51*corner,-5.63*corner*sail),passes=6)
        setkey('Dimple',v3(side*2.86*spread,-2.28*spread*edge-.77*b(32.8,-66.8,3.7,5.2)*lowerface,
              1.48*spread),passes=5)
        setkey('Stretch',v3(side*(5.61*spread+.83*side_cheek),-2.81*spread*edge,
                     1.03*spread-.48*side_cheek),passes=6)
        raised=b(15.87,-53.,12.9,11)*lowerface
        wingpull=b(17.4,-43.9,9.97,12.39)*lowerface
        # Levator labii superioris runs to the side of the nasal ala.
        power=g**1.23*upper*sideblend*lip*ramp(k,18.,1.3)*(.83+.35*ga(a,.56,.29))
        roll=ga(k,1.,3.6)
        setkey('UpperLift',v3(side*(.68*raised+.89*power),.51*raised-.71*power*roll,
             5.83*power+1.95*raised+1.42*wingpull),passes=6)
        setkey('LowerDown',v3(side*(.92*lowerpull),-.87*lowerpull*roll,-5.66*lowerpull),passes=5)
        # Buccinator inflation and hollow. Skin over the cheek is free to slide
        # against the lining, the lip aperture remains locked.
        sidewall=ramp(d,-63,-19)*ramp(z,-105,-87)*ramp(z,-23,-47)*ramp(h,14.9,37)
        puff=b(41.76,-61.85,19.36,22.)*sidewall*np.where(lip,ramp(k,.5,12),1)
        puff*=1.-.62*ramp(h,31.,46.)
        setkey('Puff',v3(4.83*side,4.93,.62),puff,6)
        setkey('Hollow',v3(-2.62*side,-3.24,.64),puff,6)
    if os.getenv("FIT_TISSUE","1")=="1":
        from elasticity import solve,threadpool_limits
        with threadpool_limits(limits=1):
            solve(m,A,bank)
    np.savez_compressed(WORK/'forms.npz',**bank)
    print('BASIS',len(bank)//2,round(sum(q.nbytes for q in bank.values())/1e6,2),'MB')
if __name__=='__main__':
    generate()
