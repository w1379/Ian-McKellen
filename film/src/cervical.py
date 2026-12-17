"""Neck below the chin. The coordinate is computed once on the unposed
q03 throat. The maps never move relative to a vertex, including in extension.
No reference photograph, render, or facial tracking data enter the textures.
Distances are along the skin in millimetres.
"""
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parents[1]
OUT=F/'work'/'acting'
PX=12
XMAX=96
YMAX=88
ATTRIBUTE='Neck   |   unstretched'
def fade(a,b,x):
    t=np.clip((x-a)/(b-a),0.,1.)
    return t*t*(3.-2.*t)
def G(x):
    return np.exp(-x*x)
def expose(u,v):
    return fade(1.,9.,v)*fade(67.,49.5,v)*fade(90.,63.,np.abs(u))
def cords(u,v):
    # The insertion lies beneath the side of the jaw, not at the chin.
    a=np.abs(u)
    side=np.tanh(u*.073)
    upper=v-30.
    diag=a-27.1-.441*upper-.16*side*upper-.794*np.sin(.149*v+side*.4)
    mast=(1.09+.18*side)*G((diag+.312*side)/(5.08+.4*side))
    mast-=.412*G((diag+6.6)/3.41)+.353*G((diag-7.82)/4.02)
    mast*=G((v-31.)/29.)
    # Paired platysmal bands become more evident when the chin rises.
    fan=a-11.76-.122*upper+1.65*side+.593*np.cos(v*.184+.83*side)
    plat=(.67-.26*side)*G(fan/2.55)-.381*G((fan-3.17)/2.087)
    plat+=.172*G((fan-6.7)/1.21)
    plat*=G((v-26.)/23.9)
    centre=u-.039*upper-1.586
    cartilage=.685*G(centre/7.3)*G((v-20.81)/7.02)
    cartilage-=.412*G((centre+1.16)/5.58)*G((v-13.)/3.51)
    cartilage-=.251*G((centre-1.)/7.38)*G((v-31.)/3.32)
    cartilage+=.29*G((centre+7.3)/2.06)*G((v-20.)/13.03)
    return mast,plat,cartilage
def lines(u,v,soft):
    # Horizontal bands taper towards the nape. The central section is broken
    # by the shadow of the thyroid cartilage, with unequal ends left and right.
    a=np.abs(u)
    wr=0.
    for h,tilt,s,amp,span,shift in [(11.3,.107,1.36,.76,37.,-8.),
             (16.3,.058,1.19,.423,34.,8.8),(22.28,.046,1.69,.967,41.,1.8),
             (27.71,.105,1.11,.516,29.,23.),(33.346,.056,1.48,.69,36.,-2.3),
             (38.75,.113,1.16,.328,24.,-17.),(44.1,.063,1.39,.478,29.,8.)]:
        y=h+tilt*a+.931*np.sin(u/9.95+h*.879)+.42*np.sin(u*.227+h*.394)
        y+=.16*np.sin(.654*u+shift*v*.0018)+.145*np.sin(.393*u-h)
        w=v-y
        strength=G((u-shift)/span)*amp*(.812+.19*np.cos(u/5.+h*.294))
        if soft:
            q=-.322*G(w/s)+.246*G((w-2.45)/2.12)
        else:
            width=(.381+.183*np.sin(.196*u+h))*(.477+.427*s)
            q=-G(w/width)+.235*G((w-.74)/(1.72*width))
        wr+=q*strength
    return wr
def maps():
    import cv2 as cv
    W,H=2*XMAX*PX,YMAX*PX
    rng=np.random.default_rng(1376235)
    def gauss(x,y=None):
        w=max(3,round(2*XMAX/x))
        h=max(3,round(YMAX/(y or x)))
        return cv.resize(rng.standard_normal((h,w),dtype=np.float32),(W,H),interpolation=cv.INTER_CUBIC)
    u=((np.arange(W,dtype='f')+.5)/PX-XMAX)[None,:]
    v=((H-.5-np.arange(H,dtype='f'))/PX)[:,None]
    du=.112*gauss(.56)+.064*gauss(.236)+.346*gauss(2.61)
    dv=.066*gauss(.679)+.034*gauss(.294)+.192*gauss(2.64)
    soft=expose(u,v)
    t=u+du+.111*dv
    s=v+dv-.046*du
    groove=lines(t,s,False)
    sheets=lines(t,s,True)
    fold=.031*gauss(.36,1.39)+.028*gauss(1.2,.39)
    fold+=.027*gauss(.48,.24)+.017*gauss(.17)
    cell=gauss(.293)
    pores=np.clip(-cell-1.17,0,2.)
    pin=np.maximum(gauss(.269,1.)-1.1,0.)
    fold+=.185*groove-.067*pores-.021*pin
    # Lentigines: groups, penumbras, faint solitary spots, irregular outlines.
    marks=np.zeros_like(fold)
    for i in range(218):
        x=rng.uniform(-68.,68.);y=rng.uniform(3.,61.)
        r=np.clip(rng.lognormal(-.728,.696),.16,2.36)
        l=round(x*PX+W*.5);b=round(H-y*PX)
        half=round((3.*r+1.2)*PX)
        region=np.s_[max(0,b-half):b+half,max(0,l-half):l+half]
        xx=(t[region]-x)/r;yy=(s[region]-y)/r
        g=G(xx+.29*yy)*G(yy*rng.uniform(.91,1.62))
        marks[region]+=rng.uniform(.123,.63)*g
    fleck=.032*gauss(.45)+.034*gauss(1.33)+.037*gauss(2.91)
    fen=.019*gauss(4.86,10.18)+.02*gauss(4.12)+.023*gauss(1.67,1.18)
    veins=G((t+19.83+.134*(s-32.)+1.6*np.sin(.204*s-.86))/2.36)*G((s-23.)/15.)
    veins+=G((t-27.44-.268*(s-38.)+.81*np.sin(.32*s))/2.15)*G((s-38.)/18.5)
    vasc=fen*1.9-.102*veins+.061*marks
    flesh=1.+fleck-.086*pores+.124*groove+.115*sheets-.022*pin
    rgb=np.stack([flesh+vasc-.468*marks-.008,flesh-.18*vasc-.694*marks-.023,
                  flesh-.26*vasc-.782*marks-.025],axis=-1)
    data1=.5+.5*soft[...,None]*(rgb-1.)
    data2=.5+soft*fold
    OUT.mkdir(parents=True,exist_ok=True)
    for path,img in [('Grain',data2),('Sun',data1[:,:,::-1])]:
        fn=OUT/('Neck_'+path+'.png')
        assert cv.imwrite(str(fn),np.rint(np.clip(img,0.,1.)*65535.).astype('uint16'),[16,4])
        print(fn.name,img.shape,np.round(np.percentile(img,[.001,5,95,99.99]),3),flush=True)
if __name__=='__main__':maps()
def regions(points):
    slab=points[:92*474].reshape(92,474,3)*1000.
    x,y,z=np.moveaxis(slab,2,0)
    v=np.r_[np.zeros((1,474)),np.cumsum(np.linalg.norm(np.diff(slab,axis=0),axis=2),axis=0)]
    angle=np.arctan2(x,96.-y)
    u=60.*angle
    vec=np.zeros((len(points),3),'f')
    # On the hidden occipital seam use the same neutral sample on both sides.
    u[:,0]=u[:,1]
    v[(u<-95.)|(u>95.)]=0.
    vec[:u.size,:2]=np.stack([np.clip((u+XMAX)/(2*XMAX),0.,1.),np.minimum(v/YMAX,1.)],axis=2).reshape(-1,2)
    direction=np.stack([np.sin(angle),-np.cos(angle),-.109*np.ones_like(x)],axis=2)
    mast,plat,centre=cords(u,v)
    coarse=lines(u,v,True)
    tension=expose(u,v)
    def delta(a):
        q=np.zeros_like(points)
        q[:u.size]=(direction*(.001*tension*a)[:,:,None]).reshape(-1,3)
        return q
    return vec,delta(.79*mast+.93*plat+centre+coarse*.89),delta(.31*mast+.43*plat-.36*coarse)
def wire(head,coords):
    import bpy
    from skin import node
    a=head.data.attributes.get(ATTRIBUTE)
    if a is None:a=head.data.attributes.new(ATTRIBUTE,'FLOAT_VECTOR','POINT')
    a.data.foreach_set('vector',coords.ravel())
    tree=head.data.materials[0].node_tree
    bs=tree.nodes['Dermis • diffuse transport']
    tint=tree.nodes['Reflectance trim']
    relief=tree.nodes['Surface relief • mm']
    # Keep a readable graph, with the extra pair of maps in its own row.
    for n in tree.nodes:
        if n==bs or n.type=='OUTPUT_MATERIAL':n.location.x+=635
    uv=node(tree,'Attribute',ATTRIBUTE,(-1300,-613))
    uv.attribute_name=ATTRIBUTE
    def tex(code,pos,title):
        name='Neck   |   '+title
        img=bpy.data.images.load(str(OUT/('Neck_'+code+'.png')),check_existing=True)
        img.name=name
        img.colorspace_settings.name='Non-Color'
        if not img.packed_file:img.pack()
        t=node(tree,'TexImage',name,pos,Vector=uv.outputs['Vector'])
        t.width=221;t.image=img;t.extension='EXTEND';t.interpolation='Linear'
        return t.outputs['Color']
    sun=tex('Sun',(-1001,-599),'Sun and wind')
    surface=tex('Grain',(-726,-612),'Dry lines')
    scale=node(tree,'VectorMath','Neck   |   dbl',(-311,769))
    scale.operation='SCALE'
    tree.links.new(sun,scale.inputs[0]);scale.inputs['Scale'].default_value=2.
    pigment=node(tree,'VectorMath','Neck   |   pigment',(74,689))
    pigment.operation='MULTIPLY'
    tree.links.new(tint.outputs[0],pigment.inputs[0]);tree.links.new(scale.outputs[0],pigment.inputs[1])
    tree.links.new(pigment.outputs[0],bs.inputs['Base Color'])
    fine=node(tree,'Bump','Neck   |   relief',(51,-427),Strength=.67,Distance=.00061,
              Height=surface,Normal=relief.outputs[0])
    tree.links.new(fine.outputs[0],bs.inputs['Normal'])
    tree.links.new(fine.outputs[0],bs.inputs['Coat Normal'])
def install(ob,origin,shape,drive,controls):
    uv,static,activity=regions(origin)
    k=shape(ob,'Platysma   |   Collarette',origin+static)
    k.value=1.
    k=shape(ob,'Platysma   |   Draw',origin+activity)
    controls.drive(k,'value','s',{'s':(drive,'Extension')})
    wire(ob,uv)
    print('CERVICAL',np.round(np.max(abs(static),axis=0)*1000.,2),flush=True)
