"""Wear on a worked wool collar, selvedges, leather and old metal.
The three channels are colour broken at high spots, handling pressure and
material left in the hollows. All are evaluated on the tailor's table in mm.
"""
import numpy as np
from numpy import sin,cos,pi
from wardrobe_shape import ga,smooth,unit,normal,dot,diff,gauze,dist,blend
from wardrobe_loom import HAND
import wardrobe_uv as chart

def _read(items,field,n=3,kind=np.float32):
    p=np.empty(len(items)*n,kind)
    items.foreach_get(field,p)
    return p.reshape(-1,n)

def _variation(u,v,seed):
    """Smooth, seeded value noise in a panel's local coordinates."""
    table=np.random.default_rng(seed).standard_normal((131,127))
    i,j=np.floor(u).astype(int),np.floor(v).astype(int)
    a,b=u-i,v-j
    a*=a*(3.-2.*a)
    b*=b*(3.-2.*b)
    def band(t):
        return blend(table[i%131,t%127],table[(i+1)%131,t%127],a)
    return blend(band(j),band(j+1),b)

def _marl(u,v,seed):
    return (.44*_variation(u/21.,v/11.,seed)+.36*_variation(u/8.,v/4.8,seed+1)+
            .285*_variation(u/3.79,v/2.47,seed+2))

def _separate(a,b,c):
    return np.clip(np.stack(np.broadcast_arrays(a,b,c),-1),0.,1.)

def _turns(P):
    # Work from the actual crest instead of a particular row of vertices.
    # The two ends of this band are near the fastener, the middle at the back.
    s=dist(P[int(.673*(len(P)-1))])[None]
    v=dist(P)
    j=np.arange(P.shape[1])
    high=v[np.argmax(P[...,2],axis=0),j]
    high=gauze(high[None],3.72,0.)
    return s,v-high,v[-1:]-v

def _scuff(s,t):
    # Marks left where the turned collar flexes, including small changes of
    # direction. Short, parallel flecks are kept on the same patch of wool.
    out=np.zeros_like(t)
    for u,level,reach,width,angle,depth in (
        (8.3,6.8,8.8,3.2,-.42,.41),(16.7,1.3,4.,.99,-.41,.329),
        (39.1,8.3,9.7,2.02,-.65,.28),(43.7,6.2,4.17,1.03,-.54,.17),
        (70.3,-1.,14.1,3.91,.28,.28),(76.5,3.1,7.2,1.08,.39,.24),
        (117.3,5.,13.64,3.81,.535,.328),(110.2,4.2,7.38,1.64,.681,.375),
        (137.2,24.5,8.56,1.61,-.107,.191),(159.2,-1.,8.7,4.,.28,.267),
        (165.3,6.3,14.5,1.89,.584,.197),
        (-5.3,8.,4.6,2.5,.32,.453),(-19.,4.7,9.63,2.12,.06,.26),
        (-35.4,-2.6,11.,2.02,.075,.256),(-48.1,12.,13.4,3.1,.62,.417),
        (-54.8,9.7,7.61,1.03,.52,.151),(-98.1,2.,21.5,3.63,.25,.25),
        (-109.,1.62,9.72,1.2,.357,.19),(-144.8,-3.,8.6,4.23,-.27,.243),
        (-169.1,13.7,15.64,2.45,-.065,.29)):
        x=s-u if u>=0 else s-s[0,-1]-u
        out+=depth*ga(x,0.,reach)*ga(t,level+angle*x+.44*sin(x*.39),width)
    return out

def finish_roll(p):
    # There is less loft on a broken-in roll. Tiny diagonal kinks collect
    # between the pad stitches while the joining seams stay in place.
    s,t,end=_turns(p)
    row=np.linspace(0.,1.,len(p))[:,None]
    work=_scuff(s,t)
    pressure=_variation((s-.34*t)/7.3,t/12.4,4028)
    pressure+=.426*_variation((s+.47*t)/3.67,t/9.34,4039)
    drag=_variation((s-.71*t)/15.3,t/3.66,4325)
    lift=(.18*pressure+.14*drag)*(.383+.72*ga(t,1.44,13.))
    lift-=(.322*work+.055*ga(t,-1.5,4.7))
    lift+=.153*_variation((s-.55*end)/4.93,end/7.7,7571)*ga(end,9.4,4.32)
    lift=lift.clip(-.444,.408)*smooth(row,.415,.56)*smooth(row,.951,.775)
    lift*=smooth(s,2.,8.1)*smooth(s[0,-1]-s,2.,8.1)
    lift*=.27+.73*smooth(p[...,1],228.,145.)
    return p+normal(p)*gauze(lift,.761,.687)[...,None]

def _yoke(p):
    s,t,r=_turns(p)
    n=_marl(s,t,412)
    nap=_marl(s+.36*t,t,988)
    rub=_scuff(s,t-.61*nap)
    x,y,z=np.moveaxis(p,-1,0)
    side=np.minimum(s,s[0,-1]-s)
    front=.39+.61*smooth(y,223.,137.)
    crown=ga(t,1.27+1.53*nap,8.6)
    fold=ga(r,6.1+.79*n,3.51)
    lip=ga(side,0.,2.77)*smooth(t,-15.,9.)
    inside=ga(t,-10.42,18.)*ga(abs(x),101.,32.)*ga(y,96.,66.)
    bright=(.035+.247*crown+.18*fold+.361*lip+.394*ga(side,5.1,8.4)*fold)
    bright*=np.clip(1.+.964*n+.312*nap,.038,2.03)
    bright+=1.233*rub*np.clip(1.03+.55*nap,.253,1.84)
    press=inside*.472+crown*.253+.319*rub+.247*lip
    press*=np.clip(.94-.33*nap+.51*n,.19,1.6)
    shade=(.044+.523*ga(r,9.35,3.07)+.47*ga(side,1.,5.27)*ga(t,-4.,21.))
    shade+=.214*inside+.16*ga(t,17.21,5.73)
    shade*=np.clip(.949-.733*n,.268,1.67)
    return _separate(bright*front,press*front,shade)

def _mantle(p):
    # A worn ridge reflects a different nap from the adjacent trough.
    d=diff(p,1)
    q=normal(p)
    k=dot(diff(q,1),d)/np.maximum(dot(d,d),.0001)
    high=smooth(k,.008,.061)
    low=smooth(-k,.012,.078)
    u=dist(p,1)
    s=np.minimum(u,u[:,-1:]-u)
    v=dist(p)
    x,y,z=np.moveaxis(p,-1,0)
    mix=_marl(x*.676+.75*y,z-.23*x,6267)
    upper=smooth(z,-558.,-183.)*(.288+.712*smooth(y,267.,65.))
    edge=ga(s,7.,4.12)
    bright=.018+(.041+.165*high+.146*edge)*upper
    bright*=np.clip(.866+.722*mix,.057,2.06)
    contact=ga(z,-202.,29.)*ga(s,3.,14.6)
    lifted=ga(s,17.1+.129*(z+219.),3.27)*ga(z,-211.,20.)*smooth(x,0.,-61.)
    bright+=.218*contact+.161*lifted
    press=.097*high*upper+.18*contact
    shade=(.256*low+.041+.226*ga(s,10.1,3.12))*upper
    shade+=.117*ga(v,95.,17.)
    shade*=np.clip(1.-.71*mix,.194,1.83)
    return _separate(bright,press,shade)

def _sandwich(mesh,p,top):
    # Keep only a light trace on the underside and carry it over the rolled rim.
    n=len(p)*p.shape[1]
    order=np.arange(n).reshape(p.shape[:2])
    boundary=np.r_[order[:,0],order[-1,1:],order[-2::-1,-1],order[0,-2:0:-1]]
    steps=(len(mesh.vertices)-2*n)//len(boundary)
    surface=top.reshape(-1,3)
    edge=surface[boundary]
    vol=np.linspace(0.,1.,steps+2)[1:-1,None,None]
    rim=(1.-vol**2)*edge[None]+sin(vol*pi)*(.168,.18,.065)
    return np.vstack((surface,surface*(.145,.136,.36),rim.reshape(-1,3))).clip(0.,1.)


# Each section is fitted by wardrobe_trim. Curve indices below follow the
# folded side of that section, never an image projection from the camera.
def _section(p,key):
    j=np.arange(p.shape[1])[None]
    s=dist(p[:,p.shape[1]//3])[:,None]
    x,y,z=np.moveaxis(p,-1,0)
    front=smooth(y,221.,38.)
    if key in ('15','16'):
        # These bands are a few mm wide. Occasionally the binding has lost its
        # surface dye and a little of the thread core appears on the outside.
        crest=ga(j,3.8,2.04)+.67*ga(j,16.4,1.52)
        high=ga(j,3.1,5.13)+.34*ga(j,17.,1.81)
        furrow=ga(j,8.4,2.38)+ga(j,13.3,1.47)
        n=_marl(s,j*.633,1723 if key=='16' else 2171)
        streak=.3*_variation(s/32.,j*.15,3163)
        if key=='16':
            end=np.minimum(s,s[-1]-s)
            front=.5+.5*front
            rub=.48*ga(end,0.,11.71)+.33*ga(s,50.5,7.11)
            rub+=.31*ga(s,129.3,10.18)+.461*ga(s[-1]-s,81.,16.57)
            rub+=.19*ga(s[-1]-s,184.3,18.2)
        else:
            front=smooth(z,-495.,-204.)
            rub=.224*ga(z,-177.,13.91)+.185*ga(z,-223.6+sin(x*.13)*32.,18.)
        scale=np.clip(.89+.632*n+streak,.073,2.06)
        bright=(.059+.329*crest+.071*high+rub*(.33+.67*high))*scale
        press=(.311*high+.377*rub)*(.86+.124*n)
        shade=.329*furrow+.133*ga(j,19.6,3.17)
        shade=shade*np.clip(1.-.52*n,.27,1.84)
    elif key in ('03','18'):
        n=_marl(s,j*1.47,2903 if key=='03' else 8359)
        if key=='03':
            high=ga(j,9.81,2.77)+.48*ga(j,15.,.98)
            front=.28+.72*front
            thumb=ga(x,-18.,18.)+.776*ga(x,36.,15.6)
            bright=(.313+.282*thumb)*high+.038
            press=.62*ga(j,8.25,3.15)+.176*ga(j,14.,3.12)
            shade=.417*ga(j,16.87,1.49)+.365*ga(j,20.,2.54)
        else:
            thumb=ga(x,-9.31,19.)+.377*ga(x,41.2,11.)
            high=ga(j,23.,2.07)+.547*ga(j,5.71,1.69)
            bright=(.39+.286*thumb)*high+.046
            press=.427*ga(j,22.,2.7)+.3*ga(j,5.,2.37)
            shade=.49*ga(j,19.,1.23)+.31*ga(j,8.,1.11)
            shade=shade+.45*ga(abs(x),42.,7.8)
        bright=bright*np.clip(.91+.712*n,.048,1.98)
        press=press*np.clip(.93-.287*n,.212,1.32)
        shade=shade*np.clip(.918-.479*n,.159,1.9)
    elif key in ('11','12'):
        high=ga(j,11.71,1.73) if key=='11' else ga(j,7.4,1.48)
        front=smooth(z,-579.,-236.)
        n=_marl(x,z,2287)
        bright=(high*.216+.048)*np.clip(1.+n,.127,2.)
        press=.223*high
        shade=.237*ga(j,8.32 if key=='11' else 3.6,2.1)
    else:
        n=_marl(s,j*.46,1367)
        high=ga(j,5.,2.57)
        bright=(.376 if key in ('13','17') else .236)*high*np.clip(.86+.71*n,.044,2.12)
        press=.29*high
        shade=.081
    return _separate(front*bright,front*press,front*shade)

def _alloy(p,key):
    x,y,z=np.moveaxis(p,-1,0)
    arm=abs(x+7.11)
    if key=='20':
        # Pull-up leather creases under each washer. The flange is burnished,
        # with a slightly darker oval under it and a dry, cracked top edge.
        j=np.arange(p.shape[1])[None]
        ferrule=-7.11+np.sign(x+7.11)*29.23
        seat=-176.17+1.02*sin(ferrule*.033)+3.5*(ferrule/56.)**2+2.47
        d=np.hypot(x-ferrule,z-seat)
        n=_marl(x,z*1.37,3734)
        lip=ga(j,2.2,1.23)+ga(j,13.43,1.12)+.485*ga(arm,36.,1.13)
        joint=ga(arm,.718,.954)
        thumb=ga(arm,5.6,5.11)*ga(j,11.,4.49)
        line=ga(j,4.,.783)+ga(j,12.,.795)
        bright=.411*lip+.384*joint+.284*ga(d,2.51,.382)+.217*thumb+.073
        bright*=np.clip(.89+.882*n,.044,2.08)
        press=.386*lip+.531*thumb+.371*ga(d,2.1,.53)
        shade=.378*line+.683*ga(d,1.72,.47)
        shade=shade+.38*ga(arm,17.4,7.4)*ga(j,8.,2.21)
    elif key=='22':
        # A rubbed line along each filed shoulder of the catch. Tarnish remains
        # down in the engraving and at the two ends of the joint.
        j=np.arange(p.shape[1])[None]
        n=_marl(x*4.17,z*3.03,3811)
        bevel=np.array([.071,.152,.203,.615,.93,.419,.281,.031,.01,.029,.14,
            .213,.345,.653,.979,.663,.302,.371,.091,.074,.128,.657,.524,
            .248,.179,.161,.056,.019,.019])[None]
        touch=.293*ga(arm,.6,1.03)+.297*ga(arm,22.37,1.62)
        touch+=.328*ga(x,-24.,2.)+.286*ga(x,3.8,3.2)
        clean=np.clip(.57+touch+.374*n,.12,1.26)
        bright=bevel*clean
        press=(.882*bevel+.76*touch)*(.874+.226*n)
        cut=ga(j,8.27,1.57)+.843*ga(j,19.3,1.13)
        shade=(.667*cut+.317*ga(arm,.81,.426)+.075)*np.clip(.916-.403*n,.21,1.73)
    elif key=='23':
        j=np.arange(len(p))[:,None]
        bright=.65*ga(j,7.,1.29)+.43*ga(j,1.29,1.34)
        press=bright*.81
        shade=.76*ga(j,4.1,1.16)
        bright=bright*(.89+.18*sin(x*5.2+z*2.42))
    else:
        bright=x*0.
        press=.04
        shade=.672
    return _separate(bright,press,shade)

def _assign(o,data):
    field=o.data.attributes.new(HAND,'FLOAT_VECTOR','POINT')
    values=np.ascontiguousarray(data,np.float32).reshape(-1,3)
    assert len(values)==len(o.data.vertices),o.name
    field.data.foreach_set('vector',values.ravel())

_SECTIONS={'11':26,'12':16,'13':10,'14':10,'15':23,'16':23,'17':10,
           '18':33,'19':10,'20':19,'21':8,'22':29,'23':40}

def handling(shop):
    for obj in sorted(shop.root.children,key=lambda x:x.name):
        key=obj.name[:2]
        if key in ('04','05'):
            panel=shop.cloak if key=='04' else shop.yoke
            top=(_mantle if key=='04' else _yoke)(panel)
            age=_sandwich(obj.data,panel,top)
        elif key=='03':
            age=_section(shop.stand.swapaxes(0,1),key).swapaxes(0,1)
        elif key in _SECTIONS:
            Q=_read(obj.data.vertices,'co').astype(float).reshape(-1,_SECTIONS[key],3)*1.e3
            age=(_alloy if key>='20' else _section)(Q,key)
        else:
            continue
        _assign(obj,age)
    _spun(shop)


def _pick(obj,count,seed):
    """Seat the broken ends on the same triangles as the short nap."""
    m=obj.data
    key=obj.name[:2]
    rng=np.random.default_rng(seed)
    p=_read(m.vertices,'co').astype(float)*1.e3
    f=_read(m.loop_triangles,'vertices',3,np.int32)
    # The full pattern is double sided. Omit the lining and the closed return.
    if key in ('05','04'):
        f=f[_read(m.loop_triangles,'material_index',1,np.int32)[:,0]==0]
    triangles=p[f]
    x,y,z=np.moveaxis(triangles.mean(axis=1),-1,0)
    wear=_read(m.attributes[HAND].data,'vector')[f].mean(1)
    normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    n=unit(normal)
    # Leave the parts close to the hair and neck as pressed wool.
    outward=.74*n[:,0]*np.sign(x)-.81*n[:,1]+.32*n[:,2]
    view=smooth(y,196.,77.)*smooth(z,-384.,-178.)*smooth(outward,-.327,.365)
    if key=='05':
        view*=smooth(z,-167.,-155.)+.42*smooth(y,42.,17.)
        view*=1.-smooth(y,29.,51.)*smooth(abs(x),119.,92.)*smooth(z,-124.,-146.)
    elif key=='04':
        view*=smooth(abs(x),60.,102.)*smooth(z,-137.,-179.)
    elif key=='03':
        view=smooth(y,39.,21.)*smooth(z,-159.,-153.)*smooth(n[:,1],-.37,-.87)
    elif key=='18':
        view=smooth(y,11.,6.4)*smooth(abs(z+174.),8.6,12.71)*smooth(-n[:,1],.55,.91)
    elif key in ('15','16'):
        # Only the outside of the tape.
        u=(f%23).mean(1)
        view*=smooth(u,.84,3.08)*smooth(u,17.61,15.31)
    weights=view*np.linalg.norm(normal,axis=1)*(.033+wear[:,0])**1.41
    weights*=np.maximum(.17,1.-wear[:,1])
    chosen=rng.choice(len(f),size=count,p=weights/weights.sum(),replace=False)
    u,v=rng.uniform(size=(2,count))
    v=np.sqrt(v)
    b=np.stack((1.-v,(1.-u)*v,u*v),axis=-1)
    pt=np.sum(triangles[chosen]*b[:,:,None],axis=1)
    up=n[chosen]
    a=rng.normal(size=pt.shape)
    if key in ('15','16'):
        # The worn parts of the welt flare sideways, away from its stitch line.
        edge=triangles[chosen,1]-triangles[chosen,0]
        a+=unit(edge)*np.sign(a[:,:1])*.825
    tangent=unit(a-dot(a,up)[:,None]*up)
    return pt,up,tangent

def _fingers(obj,count,seed):
    # A few of the original, three-dimensional lockstitches have started to
    # shed a ply. Each strand starts in the same yarn, including on the welt.
    rng=np.random.default_rng(seed)
    p=_read(obj.data.vertices,'co').astype(float).reshape(-1,7,4,3)*1.e3
    core=p.mean(axis=2)
    x,y,z=core[:,3].T
    ring=p[:,3]
    up=unit(ring[:,0]+ring[:,3]-ring[:,1]-ring[:,2])
    w=smooth(y,114.,19.)*smooth(z,-318.,-197.)*smooth(up[:,1],.05,-.51)
    w*=smooth(y,46.,24.)+smooth(abs(x),91.,137.)
    w*=1.-ga(x,-7.,31.)*ga(z,-175.,14.)
    pick=rng.choice(len(w),size=count,p=w/w.sum(),replace=False)
    axis=unit(core[pick,4]-core[pick,1])*rng.choice((-1.,1.),(count,1))
    tangent=unit(axis+np.cross(axis,up[pick])*rng.uniform(-.649,.597,(count,1)))
    return core[pick,3],up[pick],tangent

def _spun(shop):
    # One low-cost mesh so each buried end shares the same fit as the garments.
    # Small full yarns and the occasional broken one supplement the much finer
    # fibres of the groom. Lengths and widths are physical, in millimetres.
    counts={'03':14,'04':128,'05':156,'15':22,'16':52,'18':13,'26':12}
    groups=[]
    selected=[o for o in shop.root.children if o.name[:2] in counts]
    for seq,obj in enumerate(sorted(selected,key=lambda o:o.name)):
        k=obj.name[:2]
        count=counts[k]
        seed=278387+170*seq
        root,normal,tangent=(_fingers if k=='26' else _pick)(obj,count,seed)
        field=np.full(count,int(k))
        groups.append((root,normal,tangent,field))
    root,n,a,key=[np.concatenate(r) for r in zip(*groups)]
    rng=np.random.default_rng(418652)
    count=len(root)
    b=np.cross(n,a)
    seam=np.isin(key,(15,16))
    dark=np.isin(key,(3,18))
    pulled=(key==26)
    u=rng.uniform(0.,1.,count)
    long=(u>.953-.104*seam)|pulled
    loop=(u<.327+.188*seam)&~long
    length=rng.uniform(.54,1.32,count)
    length[loop]*=1.27
    length[long]=rng.uniform(1.61,3.82,long.sum())
    length*=1.-.42*dark
    radius=length*rng.uniform(.087,.129,count)
    radius[loop]*=.801
    radius[long]=rng.uniform(.051,.119,long.sum())
    envelope=length*.849+radius
    d=np.linalg.norm(root[:,None]-root[None],axis=-1)
    keep=~np.any(np.tril(d<1.27*(envelope[:,None]+envelope[None]),-1),axis=1)
    shade=rng.choice([0,1,2],count,p=(.433,.432,.135))
    shade[dark]=3
    shade[pulled]=1
    steps=9
    t=np.linspace(0.,1.,steps)[None]
    size=length[:,None]
    width=radius[:,None]
    loose=~loop
    # Return loops settle back through the face fabric. Snags are slightly
    # curved, with ends drawn down by the weight of the wet cloth.
    phi=sin(t*pi)
    stretch=rng.uniform(.192,.357,(count,1))
    arch=stretch*(1.-.301*long[:,None])
    tilt=rng.uniform(.013,.367,(count,1))*loose[:,None]
    h=arch*phi+tilt*t
    h+=.037*sin(2.*pi*t)*rng.uniform(-1.,1.,(count,1))
    h=h*size-width*1.03
    h+=width*.711*pulled[:,None]
    curl=rng.uniform(-.111,.129,(count,1))*phi
    curl+=rng.uniform(-.026,.031,(count,1))*sin(2.*pi*t)
    curl+=.041*long[:,None]*sin(2.38*pi*t+rng.uniform(-.63,.514,(count,1)))*t
    pos=root[:,None]+a[:,None]*(t*size)[...,None]
    pos+=b[:,None]*(curl*size)[...,None]+n[:,None]*h[...,None]
    # Transport the square section around the curve without a sudden twist.
    along=unit(np.gradient(pos,axis=1))
    high=unit(np.cross(along,b[:,None]))
    right=np.cross(high,along)
    phase=np.arange(4)*pi*.5+pi*.25
    ring=right[:,:,None]*sin(phase)[:,None]+high[:,:,None]*cos(phase)[:,None]
    thick=width*(1.-.712*loose[:,None]*t**2.6)
    thick*=.843+.163*phi+rng.uniform(-.067,.067,(count,steps))
    P=(pos[:,:,None]+ring*thick[:,:,None,None])[keep]
    j=np.arange(np.prod(P.shape[:-1])).reshape(P.shape[:-1])
    z=np.concatenate((j,j[:,:,:1]),axis=2)
    f=np.stack((z[:,:-1,:-1],z[:,1:,:-1],z[:,1:,1:],z[:,:-1,1:]),axis=-1).reshape(-1,4)
    f=np.vstack((f,j[:,0],j[:,-1,::-1]))
    k=shade[keep]
    index=np.r_[np.repeat(k,(steps-1)*4),k,k]
    shop.mesh('27  ·  Worked ends',P,f,['Lifted wool','Saddle thread','Split yarn','Felt ends'],
              index=index,layout=chart.yarn(len(P),steps))
