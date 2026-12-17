"""Photographic sets. Everything behind the head is a physical element in
the scene: a mottled, distant cyclorama, plus distant out-of-focus practicals.
No composited photographic background, flare layers, masks over the face or denoised plates.
"""
import bpy,math
import numpy as np
from mathutils import Vector
from math import sin,cos,pi
import studio as st
SETS=('ember','slate','hearth','window','cinder','silver','veranda','noon','forge')
def lamp(col,name,loc,tgt,size,watts,tint,gloss=True,disk=False,twist=0):
    data=bpy.data.lights.new(name,'AREA')
    ob=st.object_(name,data,col)
    ob.location=st.mm(*loc)
    ob.rotation_euler=(Vector(st.mm(*tgt))-ob.location).to_track_quat('-Z','Y').to_euler()
    ob.rotation_euler.rotate_axis('Z',math.radians(twist))
    data.shape='ELLIPSE' if disk else 'RECTANGLE'
    data.size=size[0]*.001;data.size_y=size[1]*.001
    data.color=tint;data.energy=watts
    ob.visible_glossy=gloss
    return ob
def outside(obj):
    obj.visible_shadow=False
    obj.visible_diffuse=False
    obj.visible_glossy=False
    obj.visible_transmission=False
    obj.visible_volume_scatter=False
    obj.display_type='WIRE'
    return obj
def emissive(name):
    material=bpy.data.materials.new(name)
    material.use_nodes=True
    nodes=material.node_tree.nodes
    nodes.clear()
    e=nodes.new('ShaderNodeEmission')
    o=nodes.new('ShaderNodeOutputMaterial')
    o.location=(242,0)
    material.node_tree.links.new(e.outputs[0],o.inputs[0])
    return material,e
def cyclorama(col,mode):
    m,e=emissive('Cyclorama   /   '+mode)
    tree=m.node_tree
    # World-space mottling breaks up the horizon. Lit layers overlap in blue
    # and amber, shifted in height relative to the lens.
    def n(name,label,x,y):
        a=tree.nodes.new('ShaderNode'+name);a.location=(x,y);a.label=label;return a
    link=tree.links.new
    pos=n('NewGeometry','Wall',-1320,28)
    def cloud(label,scale,grain,dist,y):
        nd=n('TexNoise',label,-1054,y)
        link(pos.outputs['Position'],nd.inputs['Vector'])
        nd.inputs['Scale'].default_value=scale
        nd.inputs['Detail'].default_value=grain
        nd.inputs['Roughness'].default_value=.56
        nd.inputs['Distortion'].default_value=dist
        return nd.outputs[0]
    a=cloud('Plane',2.97 if mode=='cinder' else 1.16,1.7,.26,183)
    b=cloud('Stipple',13.16 if mode=='cinder' else 5.53,2.3,.14,-208)
    z=n('SeparateXYZ','Height',-1011,427)
    link(pos.outputs['Position'],z.inputs[0])
    def math_(op,ar,br,x,y):
        node=n('Math',op.title(),x,y)
        node.operation=op
        for q,k in enumerate([ar,br]):
            if isinstance(k,bpy.types.NodeSocket):link(k,node.inputs[q])
            else:node.inputs[q].default_value=k
        return node.outputs[0]
    ember=mode in {'ember','cinder'}
    f=math_('MULTIPLY',z.outputs[2],.31 if ember else .23,-779,511)
    noise=math_('ADD',math_('MULTIPLY',a,.68,-791,206),math_('MULTIPLY',b,.32,-785,-43),-585,194)
    value=math_('ADD',noise,f,-547,415)
    ramp=n('ValToRGB','Scenic pigment',-366,199)
    ramp.width=296
    pal={
     'cinder':[(.09,(.009,.013,.014)),(.26,(.014,.018,.02)),(.44,(.022,.024,.021)),(.56,(.045,.039,.031)),(.67,(.079,.053,.033)),(.79,(.127,.082,.056)),(.91,(.18,.096,.052))],
     'ember':[(.09,(.0095,.014,.015)),(.32,(.018,.021,.024)),(.48,(.033,.034,.031)),(.63,(.085,.063,.04)),(.83,(.23,.134,.063)),(1,(.45,.23,.113))],
     'slate':[(.16,(.004,.006,.01)),(.35,(.008,.013,.021)),(.52,(.019,.029,.047)),(.75,(.051,.081,.119)),(.95,(.076,.104,.158))],
     'hearth':[(.09,(.004,.005,.007)),(.36,(.012,.011,.014)),(.59,(.051,.035,.028)),(.78,(.11,.059,.039)),(.95,(.14,.08,.05))],
     'silver':[(.13,(.012,.018,.025)),(.55,(.031,.046,.08)),(.94,(.097,.168,.3))],
     'window':[(.09,(.011,.015,.018)),(.39,(.027,.038,.041)),(.58,(.081,.104,.119)),(.78,(.264,.279,.251)),(1.,(.34,.38,.35))]}
    ramp.color_ramp.elements.remove(ramp.color_ramp.elements[1])
    for i,(where,color) in enumerate(pal[mode]):
        el=ramp.color_ramp.elements.new(where) if i else ramp.color_ramp.elements[0]
        el.position=where;el.color=(*color,1.)
    ramp.color_ramp.interpolation='B_SPLINE'
    link(value,ramp.inputs[0]);link(ramp.outputs[0],e.inputs['Color'])
    rings=164
    t=np.arange(rings)*2*pi/rings
    v=[(3.82*sin(a),3.82*cos(a),z0) for z0 in (-7.,7.) for a in t]
    faces=[(i,(i+1)%rings,rings+(i+1)%rings,rings+i) for i in range(rings)]
    me=bpy.data.meshes.new('Sweep')
    me.from_pydata(v,[],faces);me.materials.append(m)
    outside(st.object_('Cyclorama   /   3.82 m',me,col))
def practicals(col,mode):
    if mode not in {'ember','cinder','hearth'}:return
    # Remote luminaires with finite apertures. Only their out-of-focus
    # silhouette reaches the image, never a post-processing effect.
    r=np.random.default_rng(254639)
    m,e=emissive('Distant windows  /  '+mode)
    e.inputs['Color'].default_value=(1.,.472,.145,1.)
    e.inputs['Strength'].default_value=2.41 if mode=='ember' else 1.64
    v=[];faces=[]
    def glow(p,x,y,z):
        off=len(v); t=np.arange(18)*2*pi/18.
        v.extend([(x+p*cos(q),y,z+p*r.uniform(.94,1.07)*sin(q)) for q in t])
        faces.append(tuple(range(off,off+18)))
    for x,y,z,size in [(-.17,1.63,.091,.009),(-.184,1.72,.063,.007),(-.199,1.89,.042,.0085),(.161,1.49,.245,.0061),(.183,1.87,.23,.0056),(.197,1.93,.216,.0031),(-.193,2.32,.401,.014),(-.163,1.46,.285,.0038),(.274,2.71,.353,.0057),(.314,2.9,.388,.007),
                           (.177,1.57,-.138,.0043),(.244,1.67,-.096,.0027),(-.199,1.93,-.014,.0066),(-.21,1.93,-.032,.0034),
                           (-.263,2.7,.117,.0071),(.96,1.66,-.008,.0056),(1.03,1.72,.19,.007),(1.18,2.22,.03,.0031)]:
        glow(size,x,y,z)
    me=bpy.data.meshes.new('Room  /  practicals')
    me.from_pydata(v,[],faces);me.materials.append(m)
    outside(st.object_('Small apertures   /   distant',me,col))
def stage(col,mode):
    world=bpy.data.worlds.new('Air   /   '+mode)
    st.SCN.world=world
    world.use_nodes=True
    b=next(n for n in world.node_tree.nodes if n.type=='BACKGROUND')
    b.inputs[0].default_value=(.611,.743,.887,1)
    b.inputs[1].default_value={'ember':.031,'cinder':.032,'slate':.029,'hearth':.026,'window':.085,'silver':.034,'veranda':.051,'noon':.187,'forge':.034}[mode]
    target=(0,-3,-19)
    def light(name,pos,wh,power,color,g=True,disk=False,angle=0,at=target):
        return lamp(col,name,pos,at,wh,power,color,g,disk,angle)
    if mode=='forge':
        light('High window',(258,306,212),(167,283),3.46,(1.,.892,.773),True,False,9)
        light('Edge  /  brass',(303,-126,56),(118,188),6.44,(1.,.447,.136),True,True,8,(34,-29,8))
        light('Bounce  /  brass',(273,-142,-167),(280,177),.89,(1.,.454,.191),False,True)
        light('Vault  /  burnished',(-43,-245,417),(378,175),1.17,(.741,.859,1.),True,True,18)
        light('Window  /  steel',(-292,-155,155),(141,276),1.64,(.434,.647,.927),True,False,-18)
        light('Paper  /  reflected',(-206,312,42),(272,343),.49,(.739,.806,.922),False)
        light('Door  /  reflected',(-128,429,108),(58,97),.37,(.87,.948,1.),True,False,-8)
        light('Lintel  /  reflected',(-169,427,118),(13,83),.048,(.87,.948,1.),True,False,-8)
        light('Dust  /  bounce',(136,167,-289),(330,282),.202,(.849,.714,.591),False)
    elif mode=='ember':
        light('Burnished  /  high side',(315,4,76),(106,174),5.24,(1.,.439,.152),True,True,15,(24,-38,-13))
        light('Bounce  /  red',(287,-184,-93),(172,175),1.65,(1.,.326,.131),False,True)
        light('Sky  /  silk',(196,320,412),(280,273),2.37,(1.,.857,.641),True,True,11)
        light('Shell  /  ceiling',(-130,-147,348),(389,116),1.43,(.81,.92,1.),True,False,27)
        light('Blue  /  return',(-311,-139,132),(91,311),1.13,(.393,.639,.94),True,False,-13)
        light('Porcelain  /  card',(-200,315,-15),(262,340),.34,(.68,.826,1.),False)
        light('Cornea  /  glint',(107,467,122),(63,31),.19,(1.,.724,.414))
        light('Floor  /  dusty gold',(25,154,-289),(280,240),.119,(.928,.72,.52),False)
    elif mode=='cinder':
        light('Solar  /  blade',(277,-129,71),(99,109),5.96,(1.,.46,.183),True,True,13,(43,-44,7))
        light('Warm bounce',(280,-159,-159),(263,102),.63,(1.,.48,.232),False,True)
        light('Vault',(282,278,420),(255,278),1.84,(1.,.896,.747),True,True,24)
        light('Silver cloud',(-87,-232,392),(345,141),.68,(.83,.91,1.),True,True,-18)
        light('Steel seam',(-251,-113,188),(137,222),.571,(.453,.696,.904),True,True,-33)
        light('Fill  /  reflected',(-182,352,38),(371,444),.52,(.8,.861,.931),False)
        light('Cornea  /  glint',(68,541,18),(34,21),.255,(.971,.867,.763))
        light('Dusk  /  bounce',(51,142,-283),(261,264),.174,(.914,.821,.714),False)
    elif mode=='slate':
        light('Skylight  /  key',(309,224,234),(244,353),5.88,(.953,.927,.893),True,True,24)
        light('Cloud  /  top',(-66,-126,389),(438,147),1.32,(.433,.71,1.),True,True,-12)
        light('Edge  /  moon',(-237,-219,177),(84,236),5.21,(.37,.594,.902),True,False,-9)
        light('Flame  /  edge',(353,-234,-47),(203,164),4.84,(1.,.426,.196),True,True)
        light('Front  /  bounce',(-181,271,31),(296,367),.49,(.79,.814,.882),False)
        light('Catch  /  eye',(-247,352,123),(81,66),.419,(.863,.929,1.))
        light('Faint  /  low',(-98,115,-308),(257,240),.21,(.70,.786,.932),False)
    elif mode=='noon':
        # Low winter sun to the sitter's left. The grey roadway is a broad
        # bounce below the helmet; it does not supply a second pupil highlight.
        light('Sun  /  veiled',(361,735,448),(129,137),28.71,(1.,.866,.663),True,True)
        light('Sky  /  canopy',(-42,101,455),(666,530),5.12,(.655,.841,1.),False)
        light('Street  /  paving',(21,247,-179),(435,342),.83,(1.,.891,.798),False)
        light('Building  /  north',(-409,242,49),(491,497),2.73,(.78,.862,1.),False)
        light('Glass  /  square',(-111,558,109),(63,104),.35,(.967,.983,.99))
        light('Tree  /  dapple',(-173,-286,119),(213,322),3.35,(1.,.96,.882))
    elif mode=='veranda':
        light('Door  /  wide',(396,84,54),(226,393),6.39,(1.,.854,.684),True,False,3)
        light('High sky',(186,297,278),(211,326),2.67,(.76,.88,1.),True,False,-11)
        light('Side  /  bounce',(230,264,-181),(212,199),.74,(1.,.79,.603),False)
        light('Paper',(18,313,52),(66,224),.49,(1.,.91,.804),True,False,7)
        light('Wall',(-249,237,76),(426,341),.49,(.97,.822,.81),False)
        light('Shaft',(-184,-177,312),(64,353),2.16,(.771,.924,1.),True,False,-7)
    elif mode=='silver':
        light('Dressing room  /  key',(-349,291,177),(368,472),9.11,(.934,.97,1.),True,False,-12)
        light('Dressing room  /  bounce',(-151,311,-97),(397,352),1.66,(1.,.836,.756),False)
        light('Reflected  /  warm',(267,268,37),(332,317),.56,(1.,.773,.637),False)
        light('White  /  ceiling',(-213,-106,282),(244,174),4.74,(.745,.861,1.),True,True,22)
        light('Cornea  /  glint',(-117,451,128),(83,91),.56,(.678,.799,1.))
    elif mode=='hearth':
        light('Flame  /  edge',(299,-206,172),(94,297),5.14,(1.,.401,.14),True,False,13)
        light('Ceiling  /  bounce',(92,77,426),(358,416),1.25,(.773,.878,.96),True,True)
        light('Paper  /  key',(-219,317,219),(213,271),3.49,(1.,.798,.595),True,True,-23)
        light('Cool  /  return',(-242,-273,61),(84,274),2.95,(.442,.692,1.),True,False,5)
        light('Earth  /  bounce',(133,217,-194),(321,261),.34,(.982,.76,.632),False)
    else:
        light('Window  /  north',(-341,183,215),(307,417),5.41,(1.,.926,.812),True,False,-18)
        light('Transom  /  daylight',(261,318,232),(238,379),1.71,(.78,.919,1.),False)
        light('Courtyard  /  diffuse',(175,-241,173),(199,324),5.3,(.982,.877,.764),True,True)
        light('Table  /  bounce',(-118,144,-247),(258,196),.37,(1.,.86,.754),False)
        light('Cornea  /  left',(-101,516,174),(93,148),.38,(1.,.91,.822))
    bg='window' if mode in {'veranda','noon'} else ('cinder' if mode=='forge' else mode)
    cyclorama(col,bg)
    practicals(col,bg)
def dress(cam,mode,name,aperture=None):
    from mathutils import Vector
    if mode not in SETS:return
    toward=cam.rotation_euler.to_matrix()@Vector((0.,0.,-1.))
    eye=36. if cam.location.x>=0 else -36.
    # Keep the face crisp slightly forward of the near corneal apex. Macro
    # views have their own local focus plane.
    axis={'detail':(32.,2.7,-1.),'lips':(-3.,11.,-70.),'nose':(0.,28.,-38.),
          'side':(41.,1.,-6.),'profile':(-41.,1.,-6.)}.get(name,(eye,4.,-2.))
    df=(Vector(st.mm(*axis))-cam.location).dot(toward)
    cam.data.dof.use_dof=True
    cam.data.dof.focus_distance=df
    cam.data.dof.aperture_fstop=aperture or {'detail':33.,'lips':28.,'nose':28.,'close':21.,'portrait':27.,'wedge':42.}.get(name,11.5 if mode!='window' else 15.)
    cam.data.dof.aperture_blades=9
    cam.data.dof.aperture_rotation=.21
    cam.data.dof.aperture_ratio=1.04
