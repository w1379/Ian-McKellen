"""World for both units. Directions in the street frame. One HDR illumination field.
Front scud and high cirrostratus advect independently on the dome. Planet radius is
measured in tangent space and transforms exactly like a distant point on a sky sphere.
"""
from pathlib import Path
import bpy,math
from mathutils import Vector
from math import cos,sin,pi,radians
F=Path(__file__).resolve().parents[1]
def facing(yaw,elevation):
    a=radians(yaw);b=radians(elevation)
    return (sin(a)*cos(b),cos(a)*cos(b),sin(b))
def keys(inp,values,index=-1):
    for i,x in values:
        if index<0:inp.default_value=x
        else:inp.default_value[index]=x
        inp.keyframe_insert(data_path='default_value',index=index,frame=i)
class Wire:
    def __init__(self,tree):
        self.b=tree
        tree.nodes.clear()
        self.occupied={}
    def n(self,type,lab,x,y,w=175):
        k=self.b.nodes.new('ShaderNode'+type);k.label=lab;k.name=lab
        k.location=(x*248,y*241);k.width=w
        return k
    def put(self,k,i,q):
        socket=k.inputs[i]
        if isinstance(q,bpy.types.NodeSocket):self.b.links.new(q,socket)
        elif isinstance(q,(tuple,list,Vector)) and socket.type=='RGBA' and len(q)==3:socket.default_value=(*q,1.)
        else:socket.default_value=q
    def v(self,x,y,lab,op,a,b=None):
        n=self.n('VectorMath',lab,x,y);n.operation=op
        self.put(n,0,a)
        if b is not None:self.put(n,'Scale'if op=='SCALE'else 1,b)
        return n.outputs['Value'if op in ['DOT_PRODUCT','LENGTH']else 'Vector']
    def m(self,x,y,lab,op,a,b,clamp=False):
        n=self.n('Math',lab,x,y);n.operation=op;n.use_clamp=clamp
        self.put(n,0,a);self.put(n,1,b)
        return n.outputs[0]
    def mix(self,x,y,lab,a,b,t):
        n=self.n('MixRGB',lab,x,y)
        self.put(n,0,t);self.put(n,1,a);self.put(n,2,b)
        return n.outputs[0]
    def range_(self,x,y,lab,a,low,high,u=0.,v=1.):
        n=self.n('MapRange',lab,x,y);n.interpolation_type='SMOOTHSTEP';n.clamp=True
        for i,z in enumerate([a,low,high,u,v]):self.put(n,i,z)
        return n.outputs[0]
    def axes(self,d,az,el,size,Y=0.,animated=True):
        x,y=-10.,Y
        div=self.v(x,y,'Facing the meridian','DOT_PRODUCT',d,facing(az,el))
        div=self.m(x+1,y,'Reject counter-direction','MAXIMUM',div,.00001)
        inv=self.n('Value','Reciprocal tangent span',x+1,y+1)
        inv.outputs[0].default_value=1./size
        if animated:keys(inv.outputs[0],[(-2,1.265/size),(841,1.135/size),(1089,.993/size),(1502,.827/size)])
        weight=self.m(x+2,y+.4,'Size on the sky','DIVIDE',inv.outputs[0],div)
        du=self.v(x+2,y+1.6,'Horizon','DOT_PRODUCT',d,facing(az+90.,0))
        dv=self.v(x+2,y-.84,'Pole','DOT_PRODUCT',d,facing(az,el+90.))
        du=self.m(x+3,y+1.6,'Horizontal offset','MULTIPLY',du,weight)
        dv=self.m(x+3,y-.84,'Vertical offset','MULTIPLY',dv,weight)
        du=self.m(x+4,y+1.6,'Half width','ADD',du,.5)
        dv=self.m(x+4,y-.83,'Sensor ratio','MULTIPLY',dv,4./3.)
        dv=self.m(x+5,y-.83,'Half height','ADD',dv,.5)
        map_=self.n('CombineXYZ','Meridian UV',x+6,y)
        self.put(map_,0,du);self.put(map_,1,dv)
        return map_.outputs[0]
    def cloud(self,lab,ray,rotate,speed,fall,k,altitude,preview):
        a=self.n('VectorRotate',lab+'  |  wind',-14,altitude);a.rotation_type='Z_AXIS'
        self.put(a,'Vector',ray)
        yaw=2.*pi*(.25-rotate)
        keys(a.inputs['Angle'],[(j,yaw+speed*radians((j-1035)/30.)) for j in (-50,1550)])
        if self.b.animation_data:
            # Uniform motion between two keys, without startup easing.
            action=self.b.animation_data.action
            for f in action.layers[0].strips[0].channelbags[0].fcurves:
                if f.data_path==a.inputs['Angle'].path_from_id('default_value'):
                    for step in f.keyframe_points:step.interpolation='LINEAR'
        vec=self.v(-13,altitude,lab+'  |  ceiling','MULTIPLY',a.outputs[0],(1.,1.,fall))
        img=self.n('TexEnvironment',lab,-12,altitude,232)
        self.put(img,0,vec)
        path=F/'assets'/'sky'/(k+'_puresky_8k.hdr')
        img.image=bpy.data.images.load(str(path),check_existing=True)
        if preview and img.image.size[0]>3072:img.image.scale(3072,1536)
        return img.outputs[0]
def build(s,reverse=False,kind='silver',preview=False):
    atmosphere=bpy.data.worlds.new('Second Earth   /   '+kind)
    s.world=atmosphere
    atmosphere.use_nodes=True
    w=Wire(atmosphere.node_tree)
    tc=w.n('TexCoord','Edinburgh horizon',-17,0)
    ray=tc.outputs['Generated']
    if reverse:ray=w.v(-16,0,'Face towards Old Town','MULTIPLY',ray,(-1.,-1.,1.))
    alt=w.v(-12,6,'Apparent altitude','DOT_PRODUCT',ray,(0,0,1))
    airkeys={
        'silver':(.704,.151,1.689,.799,1.123,.967,.771,.352,.117,.527,1.379,1.188,29.75),
        'ochre':(.693,.141,1.814,.817,1.068,.985,.786,.357,.137,.634,1.351,1.159,28.26),
        'pearl':(.713,.167,1.47,.761,1.204,.951,.764,.364,.115,.583,1.16,1.248,28.31),
        'north':(.593,.189,1.658,.748,1.33,.95,.829,.312,.079,.661,1.461,1.202,28.17),
        'storm':(.82,.224,1.476,.747,1.329,.911,.821,.355,.103,.61,1.413,1.186,28.12)}
    r0,strength,gamma,r1,fall,amount,high,low,skyf,veil,gain,size,lift=airkeys[kind]
    # Clear path to the upper cloud field behind the lower, darker stratus.
    base=w.cloud('High ice',ray,r0,.086,1.,'farm_field'if kind=='north'else'citrus_orchard_road',3.73,preview)
    lum=w.v(-10,4.73,'Luminance','DOT_PRODUCT',base,(.27,.63,.10))
    ton=w.mix(-9,3.41,'North light',lum,base,.755)
    slope=w.m(-9,4.73,'Local contrast','POWER',lum,gamma-1.)
    slope=w.m(-8,4.73,'Sky exposure','MULTIPLY',slope,strength)
    main=w.v(-7,3.51,'Silver lining','SCALE',ton,slope)
    main=w.v(-6,3.51,'Ice field','MULTIPLY',main,(.978,.977,1.053)if kind!='north'else(.875,.981,1.104))
    main=w.v(-5,3.51,'Sun behind a veil','MINIMUM',main,(16.,15.33,14.16))
    # Bright low-angle horizon where the atmosphere thickens. Avoid energising the lower hemisphere.
    low_sky=w.range_(-7,5.93,'Below the skyline',alt,.24,-.052)
    floor=w.v(-6,5.19,'Sea fog','SCALE',main,.26)
    floor=w.v(-5,5.19,'Ambient','ADD',floor,(.173,.201,.244))
    main=w.mix(-4,3.51,'Horizon',main,floor,low_sky)
    # Optical depth is a function of ray elevation with a curvature limit at the horizon.
    alt=w.m(-10,6,'Ground plane','MAXIMUM',alt,0.)
    mass=w.m(-9,6,'Altitude squared','MULTIPLY',alt,alt)
    mass=w.m(-8,6.86,'Long slant','ADD',mass,.042)
    mass=w.m(-7,7.19,'Slant range','POWER',mass,-.5)
    depth=w.v(-6,7.22,'Wavelength bias','SCALE',(-.076,-.103,-.148),mass)
    # Vector exponents are computed componentwise to preserve the spectral cast of a deep sightline.
    ch=w.n('SeparateXYZ','Air mass',-5,7.21);w.put(ch,0,depth)
    trans=w.n('CombineXYZ','Transmittance',-3,7.24)
    for i,col in enumerate('RGB'):
        t=w.m(-4,8.36-i*1.158,col+' transmission','POWER',math.e,ch.outputs[i])
        w.put(trans,i,t)
    tr=trans.outputs[0]
    air=w.v(-2,6.09,'Rayleigh scatter','SUBTRACT',(1.,1.,1.),tr)
    air=w.v(-1,6.09,'Air light','MULTIPLY',air,tuple(x*veil for x in (.356,.491,.622)))
    ice=w.v(-2,4.37,'Wisps in front','SCALE',main,skyf)
    haze=w.v(0,5.076,'Silver air','ADD',air,ice)
    uv=w.axes(ray,1.94,26.05,.498,0.)
    planet=w.n('TexImage','The Iron Ring   /   Orbital plate',-3,0,238)
    planet.image=bpy.data.images.load(str(F/'work'/'captive'/'Dawn_06.exr'),check_existing=True)
    planet.image.alpha_mode='PREMUL'
    planet.extension='CLIP'
    planet.interpolation='Linear'
    w.put(planet,0,uv)
    if preview and planet.image.size[0]>2900:planet.image.scale(2900,1450)
    earth=w.v(-1,1.82,'Deep space','MULTIPLY',planet.outputs[0],tr)
    earth=w.v(0,2.,'Orbit exposure','SCALE',earth,2.018)
    earth=w.v(1,3.,'On the far side','ADD',earth,haze)
    base=w.mix(2,2.72,'Through the air',main,earth,planet.outputs['Alpha'])
    # Front layer. A second spectral response and a wind with much higher angular speed.
    fl=w.cloud('Low scud',ray,r1,.398,fall,'industrial_sunset',-3.26,preview)
    value=w.v(-10,-3.58,'Optical density','DOT_PRODUCT',fl,(.27,.63,.10))
    density=w.range_(-8,-4.63,'Rain front',value,high,low,0.,amount)
    stratus=w.mix(-8,-2.956,'Cloud light',value,fl,.73)
    stratus=w.v(-7,-2.956,'Cloud in shadow','MULTIPLY',stratus,(.183,.223,.271))
    result=w.mix(3,2.12,'Between us',base,stratus,density)
    # Drive only the luminous return from the earth. The same sky is visible to glossy rays.
    bkg=w.n('Background','Haar',5,2.37)
    w.put(bkg,'Color',result);w.put(bkg,'Strength',1.)
    out=w.n('OutputWorld','Waverley Bridge',6,2.37)
    w.put(out,0,bkg.outputs[0])
    atmosphere.color=(.173,.209,.256)
    if hasattr(atmosphere,'cycles'):
        atmosphere.cycles.sampling_method='MANUAL'
        atmosphere.cycles.sample_map_resolution=768 if reverse else 1024
    return atmosphere
