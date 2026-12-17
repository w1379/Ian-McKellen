"""Optional lacrimal and anterior-eye refinements for the static portrait.

Call apply(pivots, tissue) immediately after optics_tear.install. Leave this
step out to build the original optical assembly. No texture files, keyframes,
Python callbacks or mesh imports are required.
"""
import bpy
import numpy as np
from optics import _node
from optics_grade import _connect, _mix, _scale, _scalar
from optics_contact import _ease, _surface


def _bell(x, centre, width):
    return np.exp(-((x-centre)/width)**2)


def _read(mesh, attr, width):
    data=mesh.attributes[attr].data
    buf=np.empty(len(data)*width,np.float32)
    data.foreach_get({1:'value',3:'vector',4:'color'}[width],buf)
    return buf.reshape(-1,width).astype(float) if width>1 else buf.astype(float)


def _write(mesh, attr, a):
    width=a.shape[1]
    if attr not in mesh.attributes:
        mesh.attributes.new(attr,'FLOAT_VECTOR' if width==3 else 'FLOAT_COLOR','POINT')
    mesh.attributes[attr].data.foreach_set('vector' if width==3 else 'color',
                                           np.ascontiguousarray(a,dtype=np.float32).ravel())


def _caruncle(side, x, t, depth, tone):
    """Small, oblique, lobulated caruncle and the crescent fold just lateral to it."""
    u=t-.457
    sin,cos=np.sin,np.cos
    low=_ease(t,-.105,.137)
    high=_ease(t,1.084,.817)
    alive=low*high
    right=x-20.52-.067*side-.21*u+.092*sin(7.1*u+side*.42)
    fold=x-22.08-.147*side+1.41*u*u-.23*u+.094*sin(7.04*u-.73*side)
    centre=_bell(right,-.02,.668)*_bell(t,.424,.236)
    lobe=_bell(right,.61,.374)*_bell(t,.573,.19)
    lower=_bell(right,-.435,.417)*_bell(t,.28,.134)
    cleft=_bell(right,.364+.225*u,.193)*_bell(t,.376,.32)
    roll=_bell(fold,0.,.217)*_bell(t,.457,.437)
    sulcus=_bell(fold,-.325,.153)*_bell(t,.505,.45)
    border=_bell(fold,.359,.211)*_bell(t,.47,.381)
    edge=_bell(x,19.16+.04*side,.55)*_bell(t,.33,.44)
    # Vary the orientation of the papillae, leaving the closing returns
    # intact. These displacements are measured along the support probe.
    grain=(.49*sin(12.2*x+side+4.15*t)*sin(22.81*t+side)
           +.40*cos(27.3*t+4.3*x)*sin(17.3*x+3.45*t)
           +.32*cos(15.7*x-12.6*t+side))
    detail=grain*(.44+.56*_bell(x,20.85,1.47))
    bud=_bell(right,-.089,.248)*_bell(t,.364,.133)
    cup=_bell(x,20.96-.113*side,.229)*_bell(t,.518,.113)
    bead=_bell(x,20.09+.087*side,.282)*_bell(t,.498,.144)
    ridge=_bell(fold,.232,.231)*_bell(t,.342,.114)
    displacement=(-.109*centre-.048*lobe-.058*lower+.094*cleft
                  -.139*bud-.085*cup-.116*bead-.141*ridge
                  -.102*roll+.078*sulcus+.018*border-.198*edge+.083*detail)
    # Carry the lower lobe into the lacrimal lake. Its rounded medial end
    # nestles between the lid margins instead of ending in a free point.
    bridge=_bell(x,18.99+.052*side,.753)*_bell(t,.434,.482)
    tip=_bell(x,19.53+.078*side,.229)*_bell(t,.423,.152)
    depth_weight=_ease(depth[:,0],.000245,.001119)
    excursion=.001*alive*(displacement-.538*bridge*depth_weight-.059*tip)
    distance=depth[:,0]+excursion
    excursion+=np.maximum(0.,.000045-distance)
    excursion+=np.maximum(0.,.000109-np.abs(distance-.000045))**3/(6.*.000109**2)
    depth[:,0]+=excursion
    depth[:,2]-=excursion
    # Retain connective tissue warmth and add the much deeper, uneven
    # blood colour at the lower papilla, the crease and the canthal recess.
    light=(1.+.159*centre+.124*lobe-.163*sulcus-.137*cleft+.073*edge+.151*detail)
    red=.58*lower+.41*lobe+.65*sulcus+.51*centre+.19*roll
    tone[:,0]=.271*light+.014*red+.029*bridge
    tone[:,1]=.092*light-.018*red+.021*border+.013*bridge
    tone[:,2]=.082*light-.012*red+.019*border+.008*bridge
    # Three signed fields. Interpolate the signed distances before taking
    # the minimum in the shader so fine vessels survive the control cage.
    a=fold-.06-.07*sin(16.2*t-.73*side)-.042*sin(27.3*t+side)
    b=right-.024-.122*sin(9.31*t+.24*side)-.039*cos(31.9*t)-.72*u
    c=t-.398-.074*sin(4.1*x+side)-.019*cos(13.04*x+side)-.13*(x-20.5)
    first=.051*_bell(t,.44,.448)
    second=.036*_bell(t,.56,.289)
    third=.014*_bell(x,20.85,1.18)
    return np.column_stack((a/(.003+first),b/(.002+second),c/(.001+third)))


def _film(side, x, depth, height, lower):
    """A variable meniscus, tapering into each corner and the lacrimal lake."""
    phase=.65*side
    ripple=(.059*np.sin(1.68*x+phase)+.029*np.sin(4.68*x-.55*side)
            +.021*np.cos(8.11*x+phase)+.013*np.sin(12.43*x-phase))
    bead=(_bell(x,22.81+.26*side,.73)+.69*_bell(x,24.97-.31*side,.51)
          +.38*_bell(x,36.17+.71*side,1.15)+.51*_bell(x,40.34,.75))
    swell=1.117+.291*bead+1.55*ripple if lower else 1.04+.15*bead+.74*ripple
    # Scale both the section and its cast height. The other end is still
    # attached to the actual moving globe. Keep the closed profile intact.
    lake=_bell(x,20.21+.17*side,1.092)
    if lower:
        swell+=1.28*lake+.316*_bell(x,19.719,.347)
    # A soft upper bound leaves a gap between opposing menisci as the
    # aperture passes through the intermediate contact zone.
    limit=.519 if lower else .173
    target=swell*np.abs(height[:,2])*1000.
    start=limit-.058
    top=np.where(target<start,target,start+.058*np.tanh((target-start)/.058))
    swell*=top/np.maximum(target,.0001)
    height[:,1:]*=swell[:,None]
    u=depth[:,1]
    bend=np.sin(np.pi*u)
    depth[:,0]-=(.000017*bead+.000067*ripple)*bend
    if lower:
        pool=.56*np.sin(4.6*x+phase)+.44*np.cos(7.51*x)
        height[:,1]+=.000025*bend*pool
        depth[:,0]+=lake*(.000219*u-.000079*(1.-u)+.000053*pool)


def _profile(wet):
    me=wet.data
    p=_read(me,'Lacrimal rest',3)*1000.
    width=_read(me,'Aperture fraction',1)
    depth=_read(me,'Depth profile',3)
    height=_read(me,'Section height',3)
    tone=_read(me,'Lacrimal tone',4)
    distances=np.full_like(p,10.)
    veil=np.ones((len(p),4))
    tags=np.array([v.groups[0].group for v in me.vertices])
    for group in wet.vertex_groups:
        index=tags==group.index
        side=int(np.sign(np.median(p[index,0])))
        x=np.abs(p[index,0])
        d,h,c=depth[index],height[index],tone[index]
        if group.name.endswith('Caruncle and plica'):
            t=width[index]
            distances[index]=_caruncle(side,x,t,d,c)
            # Blend the medial tip into the warm tissue of the canthus.
            # The lateral side is a thinner veil owing to contact with
            # the globe, while the papilla itself retains full opacity.
            medial=_ease(x,19.14-.26*(t-.5),20.42-.22*(t-.5))
            veil[index,:3]=((.21+.79*_ease(x,23.55,21.71))*medial)[:,None]
        elif group.name.endswith('Temporal fornix'):
            c[:,:3]*=(.91,.84,.86)
            t=width[index]
            d[:,0]+=.000077*np.sin(6.1*x+side+4.23*t)*_bell(t,.5,.47)
            veil[index,:3]=(.12+.88*_ease(x,39.37,42.83))[:,None]
        elif group.name.endswith('film'):
            _film(side,x,d,h,group.name.endswith('Lower film'))
        elif group.name.endswith('Lid lining'):
            flush=.54+.27*np.sin(1.34*x-.92*side)+.19*np.cos(3.87*x+.19*side)
            c[:,:3]*=np.column_stack((.924+.12*flush,.917-.186*flush,.967-.11*flush))
            # A shallow punctal depression on the inferior papilla.
            radial=np.hypot((x-22.176-.068*side)/.182,(d[:,0]*1000.-.004)/.094)
            rim=_bell(radial,1.13,.63)
            pit=_bell(radial,0.,.87)
            h[:,1]+=.000028*rim-.000029*pit
            c[:,:3]*=(1.+.068*rim-.47*pit)[:,None]
        depth[index],height[index],tone[index]=d,h,c
    _write(me,'Depth profile',depth)
    _write(me,'Section height',height)
    _write(me,'Lacrimal tone',tone)
    _write(me,'Lacrimal vessels',distances)
    _write(me,'Membrane density',veil)
    me.update()


def _find(tree,label):
    return next(n for n in tree.nodes if n.label==label)


def _range(g, name, source, low, high, a, b, x, y):
    n=_node(g,'MapRange',name,x,y,Value=source)
    n.interpolation_type='SMOOTHSTEP'
    for s,v in (('From Min',low),('From Max',high),('To Min',a),('To Max',b)):
        n.inputs[s].default_value=v
    return n.outputs[0]


def _layer(t, name, row, channels):
    """Add a compact group in front of the named shader sockets."""
    g=bpy.data.node_groups.new(name,'ShaderNodeTree')
    for io in ('INPUT','OUTPUT'):
        for title,kind,socket in channels:
            g.interface.new_socket(name=title,in_out=io,socket_type='NodeSocket'+kind)
    n=_node(t,'Group',name,*row)
    n.node_tree=g
    n.width=211
    for title,kind,s in channels:
        _connect(t,n.inputs[title],s.links[0].from_socket if s.is_linked else s.default_value)
        _connect(t,s,n.outputs[title])
    start=g.nodes.new('NodeGroupInput')
    end=g.nodes.new('NodeGroupOutput')
    start.location=(-1140,348)
    end.location=(927,344)
    return g,start.outputs,end.inputs


def _wet_materials(wet):
    meniscus,fold,lining=(mat.node_tree for mat in wet.data.materials)
    film=_find(meniscus,'Air / tear reflection')
    film.inputs["Roughness"].default_value=.049
    margin=_find(lining,'Wet free margin')
    margin.inputs["Roughness"].default_value=.22
    margin.inputs["Coat Weight"].default_value=.91
    margin.inputs["Coat Roughness"].default_value=.071
    edge=_find(fold,'Limbal diffusion')
    edge.inputs['Color1'].default_value=(.247,.145,.132,1.)
    opacity=_find(fold,'Pigment coverage')
    opacity.inputs['From Max'].default_value=.332
    veil=_node(fold,'Attribute','Translucent fringe',-441,1113)
    veil.attribute_name='Membrane density'
    coverage=_scalar(fold,'MULTIPLY','Feather the edge',opacity.outputs[0],
                     veil.outputs['Fac'],322,1014)
    _connect(fold,_find(fold,'Mucosal veil').inputs[0],coverage)
    skin=_find(fold,'Moist conjunctiva')
    skin.inputs['Subsurface Weight'].default_value=.41
    skin.inputs['Subsurface Scale'].default_value=.000252
    skin.inputs['Roughness'].default_value=.245
    skin.inputs['Coat Weight'].default_value=.87
    for label,where in (('Mucosa tint',(-1460,571)),
                        ('Feather toward sclera',(-1460,963)),
                        ('Tissue space',(-1500,131)),
                        ('Papillae',(-1210,158)),
                        ('Fine tissue',(-764,111)),
                        ('Limbal diffusion',(-1117,738)),
                        ('Moist conjunctiva',(-391,407)),
                        ('Pigment coverage',(-344,1053)),
                        ('Translucent fringe',(-782,1181)),
                        ('Feather the edge',(-77,863))):
        _find(fold,label).location=where
    texture=_find(fold,'Papillae')
    texture.inputs["Scale"].default_value=2880.
    rough=_range(fold,'Patchy wetness',texture.outputs['Fac'],.291,.697,.064,.129,-760,-192)
    _connect(fold,skin.inputs['Coat Roughness'],rough)
    papillae=_find(fold,'Fine tissue')
    papillae.inputs['Strength'].default_value=.84
    papillae.inputs['Distance'].default_value=.000041
    _connect(fold,skin.inputs['Coat Normal'],papillae.outputs[0])
    g,src,dst=_layer(fold,'Caruncle detail',(-780,762),
                       [('Tissue','Color',skin.inputs['Base Color'])])
    trace=_node(g,'Attribute','Small capillaries',-1113,89)
    trace.attribute_name='Lacrimal vessels'
    parts=_node(g,'SeparateXYZ','Distances',-855,80,Vector=trace.outputs['Vector'])
    strands=[]
    for j,s in enumerate(parts.outputs):
        strands.append(_scalar(g,'ABSOLUTE','Capillary '+str(j+1),s,0.,-638,154-j*181))
    d=_scalar(g,'MINIMUM','Pair',strands[0],strands[1],-414,61)
    d=_scalar(g,'MINIMUM','Network',d,strands[2],-191,63)
    ink=_range(g,'Vascular wall',d,.09,1.26,.438,0.,41,17)
    blood=_mix(g,'Perfused tissue',src['Tissue'],(.839,.132,.203,1.),ink,285,340,'MULTIPLY')
    ao=_node(g,'AmbientOcclusion','True lid shadow',-417,697,Distance=.00233)
    ao.samples=5
    tone=_mix(g,'Lacrimal lake',blood,(.671,.52,.466,1.),1.,492,321,'MULTIPLY')
    result=_mix(g,'Under the fold',tone,blood,ao.outputs['AO'],702,341)
    _connect(g,dst['Tissue'],result)


def _cornea(tree):
    glass=next(n for n in tree.nodes if n.type=='BSDF_GLASS')
    split=glass.inputs['Roughness'].links[0].from_node
    split.inputs[0].links[0].from_node.location=(-1521,58)
    split.location=(-1180,70)
    glass.inputs['Normal'].links[0].from_node.location=(-843,139)
    # Fractional changes in tear thickness bend reflected edges a little.
    # Reflections and shadowing remain consequences of the current scene.
    layer,src,dst=_layer(tree,'Precorneal film',(-518,-190),
                        [('Normal','Vector',glass.inputs['Normal']),
                         ('Roughness','Float',glass.inputs['Roughness'])])
    uv=_node(layer,'TexCoord','Eye space',-1112,60)
    bands=_node(layer,'TexNoise','Surface drift',-761,89,Vector=uv.outputs["Object"],
                Scale=604.,Detail=1.67,Roughness=.484,Distortion=.26)
    normal=_node(layer,'Bump','Optical ripple',-327,353,Normal=src['Normal'],
                 Height=bands.outputs["Fac"],Strength=.735,Distance=.000032)
    _connect(layer,dst['Normal'],normal.outputs[0])
    variance=_scalar(layer,'MULTIPLY','Microscopic spread',bands.outputs['Fac'],.031,-294,-149)
    width=_scalar(layer,'ADD','Tear layer',variance,.012,-41,-126)
    roughness=_scalar(layer,'ADD','Surface blur',width,src['Roughness'],259,-111)
    _connect(layer,dst['Roughness'],roughness)


def _tunic(tree):
    white=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
    white.inputs['Specular IOR Level'].default_value=.413
    spread=white.inputs['Roughness']
    wider=_scalar(tree,'ADD','Hydrated sclera',spread.links[0].from_socket,
                  .024,-559,122)
    _connect(tree,spread,wider)
    grade=next(n.node_tree for n in tree.nodes if n.type=='GROUP'
               and n.node_tree.name.startswith('Tunic finish'))
    _find(grade,'Nearby geometry').inputs['Distance'].default_value=.00479
    # The neutral pigment remains available on the Gaze control.
    target=_find(grade,'Warm tissue bounce').inputs[1]
    g,src,dst=_layer(grade,'Episcleral tissue',(-156,689),
                      [('Albedo','Color',target)])
    space=_node(g,'TexCoord','Pigment space',-1060,149).outputs['Object']
    m=_node(g,'VectorMath','Anterior plane',-826,53)
    m.operation='MULTIPLY'
    _connect(g,m.inputs[0],space)
    m.inputs[1].default_value=(1000.,0.,1000.)
    r=_node(g,'VectorMath','Radius in mm',-601,85)
    r.operation='LENGTH'
    _connect(g,r.inputs[0],m.outputs[0])
    radius=r.outputs['Value']
    field=_node(g,'TexNoise','Subtle mottling',-820,-269,Vector=space,Scale=920.,
                Detail=3.2,Roughness=.57,Distortion=.51)
    fade=_range(g,'Peripheral vessels',radius,6.59,10.44,.06,.78,-365,-129)
    pigment=_scalar(g,'MULTIPLY','Blush',field.outputs['Fac'],.46,-356,-452)
    tint=_scalar(g,'ADD','Warmth',fade,pigment,-97,-152)
    tint.node.use_clamp=True
    band=_scalar(g,'SUBTRACT','Limbal centre',radius,5.84,-382,132)
    width=_scalar(g,'ABSOLUTE','Fringe distance',band,0.,-181,145)
    pearl=_range(g,'Soft limbal fringe',width,.044,.65,.34,0.,21,145)
    haze=_node(g,'Gamma','Lift darkest tissue',-285,504,Color=src['Albedo'],Gamma=.752)
    mix=_mix(g,'Ageing limbus',src['Albedo'],haze.outputs[0],pearl,223,421)
    diffuse=_mix(g,'Scleral body',mix,(.91,.881,.84,1.),1.,429,422,'MULTIPLY')
    colour=_mix(g,'Peripheral circulation',diffuse,(.862,.679,.602,1.),
                 tint,643,402,'MULTIPLY')
    _connect(g,dst['Albedo'],colour)


def _iris(tree):
    finish=next(n.node_tree for n in tree.nodes if n.type=='GROUP'
                and n.node_tree.name.startswith('Iris pigment'))
    _find(tree,'Residual microstructure').inputs['Strength'].default_value=.486
    bed=_find(tree,'Iris · fibre bed')
    bed.inputs['Subsurface Weight'].default_value=.231
    bed.inputs['Subsurface Scale'].default_value=.000225
    driver=_find(finish,'Neutral / portrait')
    _connect(finish,driver.inputs[2],_scale(finish,'Pigment depth',
              driver.inputs[2].links[0].from_socket,.861,317,350))


def apply(eyes, tissue):
    """Apply once to the paired pivots and return the same wet tissue.

    The Gaze controls and original pose geometry stay live. For a baseline
    comparison omit this call from the build. Calling it twice on the same
    assembly is a no-op.
    """
    if set(eyes)!= {-1,1} or not tissue.get('lacrimal_v1'):
        raise ValueError("Expected the paired Gaze pivots and a lacrimal assembly")
    if tissue.get("lacrimal_detail"):
        return tissue
    _profile(tissue)
    _wet_materials(tissue)
    for root in eyes.values():
        globe=_surface(root)
        iris=next(o for o in root.children if o.type=='MESH' and o.data.shape_keys
                  and o.data.shape_keys.key_blocks.get('Pupil'))
        interface=next(n.node_tree for n in globe.data.materials[0].node_tree.nodes
                       if n.type=='GROUP')
        _cornea(interface)
        _tunic(interface)
        _iris(iris.data.materials[0].node_tree)
    tissue['lacrimal_detail']=True
    return tissue
