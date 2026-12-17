"""Short raised wool fibres. One static binding per yarn, local to a cut panel."""
import numpy as np
import bpy
from wardrobe_shape import unit,dot,smooth,ga
from wardrobe_loom import PALETTE,RAIN,HAND

def _binding():
    # The whole local frame is retained, including twist about the normal.
    # Coordinates in the rest CURVES datablock remain directly editable.
    tree=bpy.data.node_groups.new('Dress  |  Anchored wool','GeometryNodeTree')
    tree.interface.new_socket(name='Fibres',in_out='INPUT',socket_type='NodeSocketGeometry')
    socket=tree.interface.new_socket(name='Panel',in_out='INPUT',socket_type='NodeSocketObject')
    tree.interface.new_socket(name='Fibres',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    link=tree.links.new
    def node(kind,name,x,y):
        n=tree.nodes.new(kind)
        n.location=x,y
        n.label=name
        n.width=178.
        n.select=False
        return n
    def group(label,x,y,port):
        n=node('NodeGroupInput',label,x,y)
        for s in n.outputs:
            if s.name!=port and s.name:s.hide=True
        return n.outputs[port]
    def attr(name,x,y,kind='FLOAT_VECTOR'):
        n=node('GeometryNodeInputNamedAttribute',name,x,y)
        n.data_type=kind
        n.inputs['Name'].default_value=name
        return n.outputs['Attribute']
    def v(op,title,x,y,a,b):
        n=node('ShaderNodeVectorMath',title,x,y)
        n.operation=op
        link(a,n.inputs[0])
        link(b,n.inputs['Scale'] if op=='SCALE' else n.inputs[1])
        return n.outputs[0]
    def axes(label,x,y,ab,ac):
        n=node('FunctionNodeAxesToRotation',label,x,y)
        n.primary_axis='X'
        n.secondary_axis='Y'
        link(ab,n.inputs['Primary Axis'])
        link(ac,n.inputs['Secondary Axis'])
        return n.outputs['Rotation']
    panel=node('GeometryNodeObjectInfo','In the panel frame',-1820,596)
    panel.transform_space='RELATIVE'
    link(group('Cloth',-2079,642,'Panel'),panel.inputs['Object'])
    point=node('GeometryNodeInputPosition','Panel vertex',-1758,206)
    src=[]
    for i,label in enumerate('ABC'):
        y=355-i*298
        n=node('GeometryNodeSampleIndex','Point '+label,-1170,y)
        n.data_type='FLOAT_VECTOR'
        n.domain='POINT'
        n.clamp=False
        link(panel.outputs['Geometry'],n.inputs['Geometry'])
        link(point.outputs[0],n.inputs['Value'])
        link(attr('nap.'+label,-1451,y-48,'INT'),n.inputs['Index'])
        src.append(n.outputs[0])
    ab=v('SUBTRACT','Seam direction',-932,215,src[1],src[0])
    ac=v('SUBTRACT','Bias direction',-932,-57,src[2],src[0])
    weights=node('ShaderNodeSeparateXYZ','Root weights',-861,541)
    link(attr('nap.weights',-1144,608),weights.inputs[0])
    a=v('SCALE','Along',-624,438,ab,weights.outputs[1])
    b=v('SCALE','Across',-624,211,ac,weights.outputs[2])
    offset=v('ADD','In the triangle',-371,365,a,b)
    seat=v('ADD','Root position',-86,453,src[0],offset)
    reference=axes('Unstrained cloth',-634,-388,
                   attr('nap.AB',-948,-337),attr('nap.AC',-948,-586))
    basis=axes('Seat orientation',-601,-88,ab,ac)
    inv=node('FunctionNodeInvertRotation','To rest frame',-364,-373)
    link(reference,inv.inputs[0])
    rot=node('FunctionNodeRotateRotation','Relative rotation',-73,-74)
    rot.rotation_space='GLOBAL'
    link(inv.outputs[0],rot.inputs['Rotation'])
    link(basis,rot.inputs['Rotate By'])
    cap=node('GeometryNodeCaptureAttribute','Once per fibre',230,529)
    cap.domain='CURVE'
    cap.capture_items.new('ROTATION','Turn')
    cap.capture_items.new('VECTOR','Seat')
    link(group('Wool',-58,679,'Fibres'),cap.inputs['Geometry'])
    link(rot.outputs['Rotation'],cap.inputs['Turn'])
    link(seat,cap.inputs['Seat'])
    old=node('GeometryNodeInputPosition','Rest position',64,-385)
    pos=v('SUBTRACT','Offset from panel',369,-224,old.outputs[0],attr('nap.seat',99,-578))
    carry=node('FunctionNodeRotateVector','Orient wool',653,131)
    link(pos,carry.inputs['Vector'])
    link(cap.outputs['Turn'],carry.inputs['Rotation'])
    out=node('GeometryNodeSetPosition','Place wool',932,485)
    link(cap.outputs['Geometry'],out.inputs['Geometry'])
    link(cap.outputs['Seat'],out.inputs['Position'])
    link(carry.outputs['Vector'],out.inputs['Offset'])
    link(out.outputs['Geometry'],node('NodeGroupOutput','Anchored',1205,497).inputs['Fibres'])
    return tree,socket.identifier

def _material(name,colour):
    m=bpy.data.materials.new('Dress  |  Nap · '+name)
    m.use_nodes=True
    m.diffuse_color=(*colour,1.)
    m.roughness=.62
    t=m.node_tree
    t.nodes.clear()
    def node(kind,x,y):
        n=t.nodes.new(kind)
        n.location=x,y
        n.select=False
        return n
    hair=node('ShaderNodeBsdfHairPrincipled',-185,239)
    hair.parametrization='COLOR'
    hair.inputs['Roughness'].default_value=.637
    hair.inputs['Radial Roughness'].default_value=.692
    hair.inputs['IOR'].default_value=1.327
    hair.inputs['Random Roughness'].default_value=.174
    info=node('ShaderNodeHairInfo',-798,205)
    ramp=node('ShaderNodeValToRGB',-566,203)
    c=ramp.color_ramp
    c.elements.remove(c.elements[1])
    for i,(at,factor,grey) in enumerate(((0.,.41,0.),(.46,.864,.003),
                                             (.86,1.326,.008),(.987,1.94,.023),(1.,2.1,.078))):
        el=c.elements.new(at) if i else c.elements[0]
        el.position=at
        el.color=(*(v*factor+grey for v in colour),1.)
    out=node('ShaderNodeOutputMaterial',191,243)
    t.links.new(info.outputs['Random'],ramp.inputs['Fac'])
    t.links.new(ramp.outputs[0],hair.inputs['Color'])
    t.links.new(hair.outputs[0],out.inputs['Surface'])
    return m

def _roots(o,count,seed,base_length):
    rng=np.random.default_rng(seed)
    mesh=o.data
    def read(items,key,n=3,dtype=np.float32):
        a=np.empty(len(items)*n,dtype)
        items.foreach_get(key,a)
        return a.reshape(-1,n)
    co=read(mesh.vertices,'co')*1.e3
    f=read(mesh.loop_triangles,'vertices',3,np.int32)
    tri=co[f]
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    prob=np.linalg.norm(normals,axis=1)
    # The lighter nap belongs to the face fabric. Keep the lining smooth,
    # reduce the ends hidden under the rib cage and avoid buried return seams.
    material=read(mesh.loop_triangles,'material_index',1,np.int32).ravel()
    pos=tri.mean(1)
    x,y,z=pos.T
    prob*=.16+.84*smooth(z,-523.,-198.)
    prob*=.23+.77*smooth(y,246.,32.)
    prob*=.15+.85*smooth(unit(normals)[:,2],-.94,-.15)
    prob*=np.where(material==0,1.,np.where(material==2,.38,0.))
    if o.name.startswith('01'):
        prob*=smooth(abs(x),174.,92.)*smooth(y,96.,35.)+.003
    choose=rng.choice(len(f),size=count,p=prob/prob.sum())
    nc=count//26
    choose[-2*nc:]=np.repeat(choose[:nc],2)
    tri=tri[choose]
    face=f[choose]
    s,u=rng.uniform(0.,1.,(2,count))
    u=np.sqrt(u)
    w=np.stack((1.-u,u*(1.-s),u*s),axis=-1)
    w[-2*nc:]=.822*np.repeat(w[:nc],2,axis=0)+.178*w[-2*nc:]
    seat=np.sum(tri*w[:,:,None],axis=1)
    # A UV seat for Blender's native curves tools in addition to the
    # per-triangle binding. Keep this on the same side of any UV seam.
    loops=read(mesh.loop_triangles,'loops',3,np.int32)[choose]
    uv=read(mesh.uv_layers['Dress pattern'].uv,'vector',2)
    surface=np.sum(uv[loops]*w[:,:,None],axis=1)
    up=unit(normals[choose])
    g=rng.standard_normal(up.shape)
    g[:,2]-=.273
    along=unit(g-dot(up,g)[:,None]*up)
    cross=np.cross(up,along)
    length=np.clip(np.exp(rng.normal(0.,.528,count)),.16,3.21)*base_length
    wave=rng.uniform(-.337,.339,(count,1))
    lift=rng.uniform(.27,.94,(count,1))
    curl=rng.uniform(-.29,.281,(count,1))
    # A small fraction have been brushed back into the nap.
    end=rng.uniform(-.162,.966,(count,1))
    t=np.array([0.,.206,.468,.711,1.])[None]
    h=t*end+.441*lift*sin_term(t)+.306*t*(1.-end)
    amount=1.
    if HAND in mesh.attributes:
        rub=read(mesh.attributes[HAND].data,'vector')
        tip,pressure,_=np.sum(rub[face]*w[:,:,None],axis=1).T
        h*=1.-.493*pressure[:,None]
        # A small number of longer staples have worked themselves free.
        pick=np.random.default_rng(seed+894).random(count)
        free=((abs(seat[:,0])>111.)|(seat[:,1]<39.)|(seat[:,2]>-121.))
        raised=((tip*.068>pick)&(pressure<.64)&free).astype(float)
        amount=1.+.761*raised[:,None]
        length*=1.+.161*tip+1.386*raised
        lift=.311*tip+.413*raised
        h+=lift[:,None]*t*(1.-.431*t)
    if RAIN in mesh.attributes:
        wet=read(mesh.attributes[RAIN].data,'value',1)
        load=np.sum(wet[face]*w[:,:,None],axis=1)
        h*=1.-.334*load
    h=h*length[:,None]-.023
    a=length[:,None]*(t*(.94-.596*end*end)+curl*(2.*t-1.)*sin_term(t))
    b=length[:,None]*wave*(sin_term(t)+.49*t)
    p=seat[:,None]+up[:,None]*h[:,:,None]+along[:,None]*a[:,:,None]+cross[:,None]*b[:,:,None]
    r=(rng.uniform(.0134,.0288,(count,1))*np.array([.743,1.,.974,.777,.224])[None])
    return face,w,seat,tri,p,r*amount,surface

def sin_term(t):
    return np.sin(np.pi*t)


def install(shop):
    bind,key=_binding()
    # Leave the satin, facings and hidden material free from stray hair.
    cuts={
        '01':(19976,.419,'Gabardine'),
        '04':(107431,.887,'Mulberry'),
        '05':(64321,.843,'Yoke'),
        '18':(5136,.513,'Stand'),
    }
    for o in list(shop.root.children):
        if o.name[:2] not in cuts:continue
        count,height,shade=cuts[o.name[:2]]
        name='30  ·  Nap / '+shade
        mat=_material(shade,PALETTE[shade][0])
        face,w,seat,tri,p,r,surface=_roots(o,count,319108+count,height)
        data=bpy.data.hair_curves.new(name)
        data.add_curves([p.shape[1]]*count)
        data.set_types(type='CATMULL_ROM')
        def attr(name,kind,values,domain='CURVE'):
            channel=data.attributes.get(name) or data.attributes.new(name,kind,domain)
            field='vector' if kind in ('FLOAT_VECTOR','FLOAT2') else 'value'
            channel.data.foreach_set(field,np.ascontiguousarray(values,
                                            np.int32 if kind=='INT' else np.float32).ravel())
        attr('position','FLOAT_VECTOR',p*.001,'POINT')
        attr('radius','FLOAT',r*.001,'POINT')
        for i,label in enumerate('ABC'):
            attr('nap.'+label,'INT',face[:,i])
        attr('surface_uv_coordinate','FLOAT2',surface)
        attr('nap.weights','FLOAT_VECTOR',w)
        attr('nap.seat','FLOAT_VECTOR',seat*.001)
        attr('nap.AB','FLOAT_VECTOR',(tri[:,1]-tri[:,0])*.001)
        attr('nap.AC','FLOAT_VECTOR',(tri[:,2]-tri[:,0])*.001)
        data.materials.append(mat)
        data.surface=o
        data.surface_uv_map='Dress pattern'
        obj=shop.mount(name,data)
        mod=obj.modifiers.new('Rest on cloth','NODES')
        mod.node_group=bind
        getattr(mod.properties.inputs,key).value=o
