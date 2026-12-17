"""Secondary sagging tissue. Landmarks marked in the frontal study are
converted to rest-space millimetres before the sculpting pass. The resulting
changes are carried by the moving skin. There is no view-dependent relief.
"""
from anatomy import *
from sculpt import Brush,relax

def study(p):
    x,d,z=p.T
    a,b,c=-.0847074,.083265,.040401
    r=x*sin(a)+d*cos(a)
    q=x*cos(a)-d*sin(a)
    v=r*sin(b)-z*cos(b)
    h=r*cos(b)+z*sin(b)
    k=1./(1.-h/1448.)
    return (399.77+5.31396*k*(q*cos(c)-v*sin(c)),270.925+5.31396*k*(q*sin(c)+v*cos(c)))

class Burin(Brush):
    def __init__(self,P,mask,seed=974):
        self.idx=np.flatnonzero(mask>1e-5)
        self.x,self.z=study(P[self.idx])
        self.x/=5.31396;self.z/=5.31396
        self.gate=mask[self.idx]
        self.guard=np.ones(len(self.idx))
        self.stream=np.zeros(len(self.idx))
        self.noise=np.random.default_rng(seed).uniform(0.,2*pi,947)
        self.i=0
    def valley(self,path,w,depth,leading=-1.,puff=.61,softness=1.,irreg=.085):
        path=np.asarray(path)/5.31396
        self.bank(self.x,self.z,1,path,depth*np.array([-.41,-.89,-1.,-.86,-.42]),
                  np.array([.73,1.08,.92,1.,.83])*w,irreg=irreg,sharp=.27)
        self.bank(self.x,self.z,1,path,depth*puff*np.array([.42,1.,.91,.81,.4]),
                  w*2.06*softness,off=leading*w*1.94*softness,irreg=irreg*.97)
        self.bank(self.x,self.z,1,path,depth*np.array([.11,.21,.14,.18,.07]),
                  w*1.22,off=-leading*w*1.54,irreg=irreg)
    def height(self,n,limit):
        h=np.zeros(n)
        h[self.idx]=limit*np.tanh(self.stream/limit)*self.gate
        return h

def palpebral(m,A):
    P=m['verts']
    x,d,z=P.T;f,k,t=m['feat'].T
    a=abs(x);side=np.sign(x)
    # Allow a little more vertical weight over the orbital rim than in
    # the smiling pose. The uppermost crease follows the lower tarsus.
    field=ramp(a,9.42,17.41)*ramp(a,62.,53.)*ramp(d,-39.,-16.)
    field*=ramp(z,2.8,-3.24)*ramp(z,-39.,-28.)
    field*=np.where(abs(f)==1,ramp(k,1.44,4.77),1.)
    pad=bell(a,z,30.21,-15.16,11.4,5.09,-.32)
    toe=bell(a,z,25.7,-13.74,5.73,3.71,-.62)
    shelf=bell(a,z,29.7,-9.16,9.68,3.97,-.038)
    trough=bell(a,z,21.04,-14.49,8.97,2.41,-.97)
    nasion=bell(a,z,18.38,-7.74,3.33,6.98,-1.08)
    wing=bell(a,z,41.1,-13.21,7.78,5.68)
    temporal=bell(a,z,48.48,-17.24,4.68,9.41,.36)
    point=bell(x,z,26.65,-13.68,5.27,4.81,-.31)
    deep=bell(x,z,-30.3,-12.7,9.24,2.68,-.28)
    dl=bell(x,z,37.45,-10.59,6.21,3.17,.84)
    dd=1.08*pad+.67*toe+.73*shelf-.61*trough-.78*nasion-.48*wing+.73*temporal
    dd+=.73*point+.29*deep-.51*dl
    dz=-.68*pad-.35*toe-.37*shelf+.35*trough+.38*wing+.54*point-.31*deep+.34*dl
    dx=side*(-.67*toe-.31*shelf+.08*pad+.39*nasion-.39*wing)
    x0,y0=study(P)
    # Extending a compressed corner under the leading edge of the fold.
    dd+=1.11*bell(x0,y0,533.,331.,16.,19.,.66)
    dd-=.81*bell(x0,y0,506.,327.,13.,29.,1.34)
    dd+=.42*bell(x0,y0,270.,313.,31.,10.,.06)
    dx-=.63*bell(x0,y0,530.,347.,21.,31.,.78)
    dx+=.61*bell(x0,y0,285.,333.,24.,31.,-.62)
    volume=relax(v3(dx,dd,dz)*field[:,None],A,.71,4)
    # Under-eye fat is a broad smooth surface split by several discontinuous
    # lines. Retain local undulations above the medial and lateral corners.
    rolled=relax(P,A,.7,12)
    tidy=clip(.65*pad+.44*shelf+.41*wing+.39*point+.34*toe,0.,.91)
    volume+=(rolled-P)*(tidy*field)[:,None]
    E=Burin(P,field)
    line=E.valley
    # Sitter right. Broken lower eyelid, hanging shallow crescent,
    # narrow oblique pleat crossing the belly at its medial end.
    line([(145,282),(171,289),(210,293),(244,296),(277,292),(304,291)],.54,.61,1.,.58)
    line([(159,290),(178,299),(219,300),(264,306),(288,303),(306,308)],.52,.66,-1.,.39)
    line([(178,294),(188,301),(209,308),(253,312),(270,309),(292,310)],.47,.54)
    line([(151,314),(175,309),(205,317),(227,321),(252,315),(282,314),(301,319)],.48,.65,1.,.45)
    line([(110,371),(135,352),(163,342),(192,335),(217,334),(245,324),(271,317),(290,318),(301,328),(298,343)],.72,1.22,-1.,.58)
    line([(165,320),(176,325),(201,333),(216,334),(235,328)],.54,.72,-1.,.47)
    line([(126,374),(150,354),(184,353),(210,352),(232,343),(251,330)],.56,.82,-1.,.62)
    line([(167,362),(186,355),(200,357),(219,353),(240,344),(258,333)],.37,.61)
    line([(160,388),(186,378),(225,374),(254,367),(279,356),(299,340),(310,318),(308,295)],.76,1.03,-1.,.58)
    line([(172,396),(210,388),(239,380),(257,376)],.51,.78,-1.,.42)
    line([(226,378),(255,372),(274,361),(289,353),(303,334)],.43,.71,-1.,.48)
    line([(243,332),(246,339),(242,346),(234,356)],.37,.44)
    line([(267,309),(273,314),(270,325),(268,344)],.45,.51,1.)
    line([(276,305),(286,315),(284,326),(276,337)],.56,.51,1.)
    line([(308,294),(302,301),(298,313),(296,325)],.51,.74)
    line([(311,297),(318,310),(313,332),(319,346)],.61,.61)
    # Sitter left. The rear of the same pouch is smoother but the leading
    # end doubles back on itself. Its upper bank overlaps the lower bank.
    line([(495,295),(522,298),(544,300),(568,300),(595,297),(613,293),(632,286)],.62,.64,1.,.45)
    line([(499,302),(523,305),(542,311),(566,313),(587,315),(608,307),(622,296)],.58,.64,-1.,.39)
    line([(483,318),(498,308),(517,311),(532,316),(557,319),(577,325),(596,322),(608,315)],.42,.62)
    line([(489,321),(508,318),(522,327),(540,323),(566,326),(588,326),(604,317)],.6,.79,-1.,.62)
    line([(516,359),(522,335),(531,320),(553,326),(574,337),(591,343),(611,338),(624,317),(630,297)],.62,1.24,-1.,.73)
    line([(520,359),(526,340),(535,334),(555,344),(578,357),(599,361),(615,356)],.68,1.13,-1.,.64)
    line([(528,365),(529,351),(535,342),(546,344),(559,352)],.45,.81,1.,.39)
    line([(516,314),(516,328),(509,348),(514,360)],.48,.66,1.,.54)
    line([(493,305),(494,323),(507,345),(523,364),(552,385),(579,397),(605,400),(636,397)],.71,1.14,-1.,.54)
    line([(503,348),(525,372),(551,390),(574,398),(608,403)],.48,.73,-1.,.46)
    line([(547,365),(565,362),(583,370),(592,380),(597,400),(587,414)],.46,.68,1.,.51)
    line([(567,353),(594,357),(603,365),(608,383),(624,391),(625,405)],.48,.74,1.,.45)
    line([(605,302),(614,313),(609,327),(606,341),(594,354)],.51,.61,-1.,.57)
    line([(629,293),(635,316),(630,330),(627,347),(639,372),(643,394)],.56,.86,-1.,.64)
    line([(548,376),(568,387),(602,393),(613,387)],.45,.56,-1.,.43)
    line([(619,334),(624,349),(620,372),(615,386)],.43,.74,1.,.54)
    # Short outer branches joining the creases of the temple.
    for s0 in [[(79,356),(102,339),(129,329),(154,311),(169,294)],
               [(88,322),(112,308),(135,300),(150,289),(167,286)],
               [(103,312),(114,292),(135,284),(152,277)],
               [(88,294),(111,276),(128,270),(139,252)],
               [(127,438),(127,394),(133,370),(146,355)],
               [(582,413),(609,417),(622,425),(625,450)],
               [(630,276),(643,295),(656,309),(667,329),(682,329)],
               [(651,259),(657,279),(680,304),(708,312)],
               [(614,323),(636,331),(659,351),(681,360),(694,393)],
               [(642,328),(644,349),(661,371),(668,404)],
               [(635,311),(646,304),(664,320),(671,345)]]:
        line(s0,.61,.9,-1.)
    n=unit(relax(normals(m),A,.76,13))
    h=E.height(len(P),1.39)
    relief=relax((n*.69+np.array([0.,.31,0.]))*h[:,None],A,.29,1)
    medial=bell(x,z,23.41,-13.81,9.86,9.41,-.37)
    # The closer to the root of the nose, the thinner the lower sac is.
    # Its anterior wall remains almost tangent to the adjacent cheek.
    atten=clip(1.-.71*medial-.38*ga(x,29.74,12.74)*ga(z,-12.61,11.41)-.24*toe-.18*pad,.18,1.)
    sculpt=volume-(rolled-P)*(tidy*field)[:,None]
    mod=(rolled-P)*((.87+.11*point)*tidy*field)[:,None]
    move=sculpt*atten[:,None]+mod+relief*(.89-.18*medial-.13*wing-.18*ga(x,42.,8.59))[:,None]
    move+=relax(v3(0.,-.46*medial-.27*toe,.36*point)*field[:,None],A,.64,3)
    m['verts']=P+move
    m['blink']-=move*ramp(k,9.42,3.46)[:,None]*(abs(f)==1)[:,None]


def alar(m,A):
    P=m['verts']
    x,d,z=P.T
    u,v=m['uv'].T
    a=abs(u);s=np.sign(u)
    q=-v
    mask=ramp(a,5.2,11.)*ramp(q,9.,17.)*ramp(a,48.,34.)*ramp(q,70.,53.)
    def plane(a0,q0,sx,sy,tilt=0.):
        return ga(a,a0+(q-q0)*tilt,sx)*ga(q,q0,sy)
    # The small return behind the wing is concave from the front and
    # rolls over below the nostril. Its hook disappears into the upper lip.
    ridge=19.44+.27*(q-27.4)-.036*(q-30.1)**2
    root=19.35+.29*(q-21.4)-.014*(q-27.3)**2
    valley=ga(a,root,1.83)*ga(q,29.1,7.74)
    channel=ga(a,root+.41,1.06)*ga(q,25.16,6.81)
    cap=plane(18.38,30.64,2.37,5.39,.13)
    bulge=plane(17.53,32.95,3.03,5.21,-.19)
    tail=plane(16.76,37.44,3.01,2.83,-.46)
    clip0=plane(21.,37.41,1.98,3.47,-.23)
    socket=plane(17.64,41.44,3.71,1.59,-.86)
    upper=plane(15.72,25.61,3.18,4.37,-.28)
    outer=plane(15.51,33.14,2.87,4.78)
    wing=plane(17.37,29.7,3.91,5.22,.11)
    dome=plane(13.73,26.86,2.86,6.23,.04)
    dx=cap*.98+bulge*.79+.41*tail-1.37*valley-.36*channel-.74*clip0-.31*socket
    dx+=.62*upper-.59*dome-.48*plane(21.86,25.73,2.68,4.74,.49)
    dx+=.34*ga(u,-17.41,4.21)*ga(v,-29.11,4.73)
    dd=.63*bulge+.97*wing-.83*valley-.42*channel+.48*outer
    dd-=.52*tail+.84*clip0+.81*socket+.82*upper
    dd+=.19*cap-.22*dome+.56*plane(11.72,30.32,2.86,4.37,.09)
    dz=.67*cap+.63*bulge+.24*valley-.56*tail+.97*clip0+.42*socket+.44*outer
    # Flared upper end of the alar crease and the sloping nasofacial wall.
    bank=plane(25.54,31.95,5.2,9.76,.43)
    mound=plane(28.86,40.15,5.19,11.13,.39)
    corner=plane(31.57,49.79,5.41,10.86,.32)
    trench=plane(24.3,43.44,1.74,9.69,.42)
    central=plane(25.46,27.42,7.81,7.46,.21)
    fold=plane(28.6,52.74,1.96,9.37,.43)
    dx-=.72*bank+.83*mound+.67*central
    dd+=1.64*bank+1.67*mound+1.09*corner-1.17*trench+1.05*central-.83*fold
    dz+=.34*bank+.39*mound-.59*central+.27*corner
    # Soft cartilage above the ala flows into the lateral plane of the tip.
    # Reduce thickness at the lit rim, leave a longer posterior inner wall.
    dist=plane(13.76,37.59,3.42,2.37,.07)
    fringe=plane(12.63,35.21,3.44,2.39,.17)
    sill=plane(12.34,42.58,4.67,2.56,-.13)
    lug=plane(11.18,39.71,3.34,2.67,-.34)
    dx+=.81*dist+.57*fringe+.43*sill
    dd+=.21*dist+.41*fringe-.73*lug+.37*sill
    dz+=.18*dist+.54*fringe+1.18*lug-.38*sill
    move=relax(v3(dx*s,dd,dz)*mask[:,None],A,.62,4)
    Q=P+move
    low=plane(18.11,38.51,4.1,4.81,-.26)
    seam=plane(20.69,35.14,2.86,5.64,-.03)
    smooth=relax(Q,A,.73,21)-Q
    Q+=smooth*clip(.84*low+.49*seam+.36*valley+.49*bulge,0.,.93)[:,None]
    m['verts']=Q


def rim(m,A):
    P=m['verts']
    u,v=m['uv'].T
    a=abs(u);s=np.sign(u);q=-v
    x,d,z=P.T
    # The outer nasal cartilage turns continuously in two directions.
    # Project a portion of the lateral strip onto a tilted ellipsoid then
    # blend the reflected tangent into the base and forward-facing surface.
    cx=14.04-.33*s;cd=17.46-.31*s;cz=-35.19+.24*s
    px=abs(x)-cx;pd=d-cd;pz=(z-cz)+.16*pd
    r=np.sqrt((px/7.83)**2+(pd/8.91)**2+(pz/9.41)**2)
    gate=ramp(a,11.86,15.53)*ramp(a,22.4,19.07)*ramp(q,20.26,27.86)*ramp(q,42.12,38.16)
    gate*=1.-.68*bell(a,q,14.27,38.46,2.14,2.93)
    ht=.84*gate*clip(1./np.maximum(r,.1)-1.,-.29,.34)
    delta=v3(px*s,pd,pz-.16*pd)*ht[:,None]
    def loc(uc,qc,uw,qw,drift=0.):
        return ga(a,uc+drift*(q-qc),uw)*ga(q,qc,qw)
    sulcus=loc(21.36,36.73,1.93,4.71,-.14)
    root=loc(18.4,24.11,2.83,4.21,.32)
    point=loc(17.52,31.4,3.47,4.51,.09)
    tip=loc(15.6,29.9,2.14,4.18,-.17)
    lobe=loc(15.52,36.94,3.04,2.93,.18)
    floor=loc(12.64,39.34,3.23,2.04,-.17)
    breadth=loc(11.98,29.21,4.4,6.1,.07)
    dx=-.72*sulcus-.36*root+.26*point-.28*tip+.42*lobe+.21*floor+.14*breadth
    dd=-.74*sulcus-.76*root-.22*point-.56*tip+.22*lobe-.33*floor+.48*breadth
    dz=.17*sulcus-.14*point-.28*tip-.68*lobe+.61*floor-.29*breadth
    # Avoid the small flat at the most prominent point of the wing.
    mask=ramp(a,8.94,14.51)*ramp(a,23.52,19.97)*ramp(q,17.81,26.44)*ramp(q,43.44,39.94)
    Q=P+relax(delta+v3(dx*s,dd,dz),A,.64,4)
    h=relax(Q,A,.77,26)-Q
    plate=.78*mask+.41*loc(14.61,30.04,3.71,6.41)+.27*root+.18*point
    Q+=clip(plate,0.,.92)[:,None]*h
    m['verts']=Q


def temper(m,A):
    P=m['verts']
    u,v=m['uv'].T
    x,d,z=P.T;f,k,t=m['feat'].T
    # Preserve the narrow nose socket but round its underside. The medial
    # upper brow is a broad convex surface, with a soft intermittent notch.
    buckle=bell(abs(u),v,18.81,-40.21,3.4,2.33,.36)
    cant=bell(abs(u),v,17.61,-37.94,3.64,3.91,.64)
    root=bell(abs(x),z,8.16,13.74,9.1,10.61,.61)*ramp(d,-8.,1.8)
    adj=clip(.94*buckle+.34*cant+.64*root,0.,.95)
    delta=(relax(P,A,.74,17)-P)*adj[:,None]
    delta[:,0]-=np.sign(u)*.43*buckle
    delta[:,1]+=.59*cant-.19*buckle+.16*root*sin(.86*x+.31*z)
    delta[:,2]+=.67*buckle-.47*cant+.31*ga(u,-8.74,6.71)*root
    # Suppress a high-frequency echo along the resting lip seam. Apply
    # exactly the same vertical offset to both wet returns at their contact.
    rows=np.flatnonzero(abs(f)==2)
    I=rows.reshape(len(np.unique(k[rows])),-1)
    row=I[np.argmin(abs(k[I[:,0]]))]
    active=row[f[row]==2.]
    T=t[active]
    weight=ramp(k,-9.52,-3.56)*ramp(k,7.82,1.73)*ramp(abs(t),27.94,22.)
    diff=gaussian_filter1d(z[active],3.83,mode='nearest')-z[active]
    ii=np.argsort(T)
    dz=np.interp(t[rows],T[ii],diff[ii])*.69
    delta[rows,2]+=dz*weight[rows]
    delta[rows,1]+=(gaussian_filter1d(d[I],1.91,axis=1,mode='wrap')-d[I]).ravel()*.32*weight[rows]
    move=relax(delta,A,.49,2)
    m['verts']=P+move
    m['blink']-=move*ramp(k,11.,3.)[:,None]*(abs(f)==1)[:,None]
