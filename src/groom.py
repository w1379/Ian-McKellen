"""Build editable Blender hair curves, with live geodesic attachment to facial controls."""
import bpy,numpy as np
from pathlib import Path
from studio import object_,SCALE,WORK
def plugs(tree,kind,label,pos,**kwargs):
    n=tree.nodes.new(kind);n.name=label;n.label=label;n.location=pos;n.width=166
    for k,v in kwargs.items():
        if isinstance(v,bpy.types.NodeSocket):tree.links.new(v,n.inputs[k])
        else:n.inputs[k].default_value=v
    return n
def grooming_material(name,palette,rough=.39):
    m=bpy.data.materials.new('Hair  |  '+name)
    m.use_nodes=True;m.diffuse_color=(*palette[-2][1],1)
    nt=m.node_tree
    nt.nodes.clear()
    age=plugs(nt,'ShaderNodeAttribute','Silver index',(-1040,180))
    age.attribute_name='silver'
    ramp=plugs(nt,'ShaderNodeValToRGB','Natural greys',(-789,181),Fac=age.outputs['Fac'])
    ramp.width=272
    ramp.color_ramp.elements.remove(ramp.color_ramp.elements[1])
    for j,(fac,col) in enumerate(palette):
        ele=ramp.color_ramp.elements[0] if j==0 else ramp.color_ramp.elements.new(fac)
        ele.position=fac;ele.color=(*col,1.)
    info=plugs(nt,'ShaderNodeHairInfo','Distance from root',(-781,-204))
    value=plugs(nt,'ShaderNodeMapRange','Mature tips',(-531,-154),Value=info.outputs['Intercept'])
    value.inputs['From Min'].default_value=0.
    value.inputs['From Max'].default_value=.78
    value.inputs['To Min'].default_value=.36 if name in ('Beard','Brow') else .51
    value.inputs['To Max'].default_value=1.
    value.interpolation_type='SMOOTHSTEP'
    tone=plugs(nt,'ShaderNodeVectorMath','Soft root',(-298,205))
    tone.operation='SCALE'
    nt.links.new(ramp.outputs[0],tone.inputs[0])
    nt.links.new(value.outputs[0],tone.inputs['Scale'])
    bs=plugs(nt,'ShaderNodeBsdfHairPrincipled','Keratin',(-55,244),Color=tone.outputs[0],Roughness=rough,IOR=1.547)
    bs.model='CHIANG';bs.parametrization='COLOR';bs.width=228
    bs.inputs['Radial Roughness'].default_value=rough*.83
    bs.inputs['Random Roughness'].default_value=.21
    bs.inputs['Offset'].default_value=.038
    plugs(nt,'ShaderNodeOutputMaterial','Strands',(253,237),Surface=bs.outputs[0])
    return m
PALETTES={
  'Nape':[(0,(.025,.021,.018)),(.25,(.059,.051,.048)),(.42,(.159,.147,.128)),(.61,(.281,.268,.243)),(.70,(.401,.373,.33)),(.83,(.64,.606,.561)),(.98,(.773,.747,.693)),(1.,(.829,.79,.707))],
  'Brow':[(0,(.014,.009,.007)),(.18,(.046,.027,.019)),(.46,(.156,.109,.077)),(.61,(.272,.226,.177)),(.77,(.495,.448,.39)),(.93,(.714,.673,.596)),(1.,(.863,.84,.794))],
  'Lash':[(0,(.007,.004,.002)),(.34,(.023,.014,.008)),(.66,(.07,.049,.035)),(.9,(.16,.117,.089)),(1.,(.378,.324,.27))],
  'Beard':[(0,(.012,.007,.004)),(.26,(.048,.027,.016)),(.42,(.113,.07,.041)),(.55,(.24,.185,.128)),(.71,(.401,.363,.316)),(.93,(.656,.616,.56)),(1,(.83,.806,.746))],
  'Fuzz':[(0,(.069,.032,.019)),(.61,(.27,.206,.157)),(1.,(.62,.514,.404))],
}
def attachment(head):
    tree=bpy.data.node_groups.new('Portrait   /   Root attachment','GeometryNodeTree')
    tree.is_modifier=True
    tree.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
    tree.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    def p(t,label,x,y,**kwargs):return plugs(tree,t,label,(x,y),**kwargs)
    def attr(name,kind,x,y):
        n=p('GeometryNodeInputNamedAttribute',name,x,y)
        n.data_type=kind
        n.inputs['Name'].default_value=name
        return n.outputs['Attribute']
    def add(op,name,x,y,v0,v1):
        n=p('ShaderNodeVectorMath',name,x,y)
        n.operation=op
        tree.links.new(v0,n.inputs[0]);tree.links.new(v1,n.inputs['Scale'] if op=='SCALE' else n.inputs[1])
        return n.outputs[0]
    skin=p('GeometryNodeObjectInfo','Surface',-1720,430,Object=head)
    skin.transform_space='RELATIVE'
    pos=p('GeometryNodeInputPosition','Skin vertex',-1692,83).outputs[0]
    nodes=p('NodeGroupInput','Rest strands',796,430)
    fac=attr('mix','FLOAT_VECTOR',-1320,566)
    abc=p('ShaderNodeSeparateXYZ','Barycentric weights',-1080,563,Vector=fac)
    samples=[]
    for j,label in enumerate('abc'):
        h=301-j*275
        ix=attr('root.'+label,'INT',-1344,h-97)
        sample=p('GeometryNodeSampleIndex','Corner '+label,-1042,h)
        sample.data_type='FLOAT_VECTOR';sample.domain='POINT';sample.clamp=False
        tree.links.new(skin.outputs['Geometry'],sample.inputs['Geometry'])
        tree.links.new(pos,sample.inputs['Value'])
        tree.links.new(ix,sample.inputs['Index'])
        samples.append(add('SCALE','Weight '+label,-781,h,sample.outputs[0],abc.outputs[j]))
    s=add('ADD','First edge',-547,310,samples[0],samples[1])
    a=add('ADD','Surface point',-320,304,s,samples[2])
    base=attr('anchor','FLOAT_VECTOR',-337,-27)
    diff=add('SUBTRACT','Movement',-96,203,a,base)
    # Interpolate the actual limit-surface normals on the same three vertices
    # as the position anchor. Tilt hairs in the shortest arc, with flexibility
    # set at the follicle, preserving the length of each Catmull-Rom curve.
    normal=p('GeometryNodeInputNormal','Skin normal',-1620,-740).outputs[0]
    ns=[]
    for j,label in enumerate('abc'):
        h=-580-j*272
        ix=attr('root.'+label,'INT',-1310,h-36)
        sample=p('GeometryNodeSampleIndex','Normal '+label,-1042,h)
        sample.data_type='FLOAT_VECTOR';sample.domain='POINT';sample.clamp=False
        tree.links.new(skin.outputs['Geometry'],sample.inputs['Geometry'])
        tree.links.new(normal,sample.inputs['Value'])
        tree.links.new(ix,sample.inputs['Index'])
        ns.append(add('SCALE','Unit '+label,-781,h,sample.outputs[0],abc.outputs[j]))
    blend=add('ADD','Combine',-539,-580,ns[0],ns[1])
    raw=add('ADD','Interpolated',-309,-687,blend,ns[2])
    n=p('ShaderNodeVectorMath','Normalise',-85,-691)
    n.operation='NORMALIZE'
    tree.links.new(raw,n.inputs[0])
    rest=attr('follicle','FLOAT_VECTOR',-94,-392)
    axis=add('CROSS_PRODUCT','Tilt axis',162,-222,rest,n.outputs[0])
    align=p('ShaderNodeVectorMath','Cosine',165,-693)
    align.operation='DOT_PRODUCT'
    tree.links.new(rest,align.inputs[0]);tree.links.new(n.outputs[0],align.inputs[1])
    angle=p('ShaderNodeMath','Tilt in radians',406,-595)
    angle.operation='ARCCOSINE'
    tree.links.new(align.outputs['Value'],angle.inputs[0])
    factor=attr('conform','FLOAT',412,-803)
    gain=p('ShaderNodeMath','Root stiffness',652,-532)
    gain.operation='MULTIPLY'
    tree.links.new(angle.outputs[0],gain.inputs[0]);tree.links.new(factor,gain.inputs[1])
    original=p('GeometryNodeInputPosition','Rest position',424,95)
    rotate=p('ShaderNodeVectorRotate','Rotate about root',867,-10)
    rotate.rotation_type='AXIS_ANGLE'
    for src,target in [(original.outputs[0],'Vector'),(base,'Center'),(axis,'Axis'),(gain.outputs[0],'Angle')]:
        tree.links.new(src,rotate.inputs[target])
    setting=p('GeometryNodeSetPosition','Carry groom',1138,366,Geometry=nodes.outputs['Geometry'],Position=rotate.outputs[0],Offset=diff)
    p('NodeGroupOutput','Attached',1408,371,Geometry=setting.outputs[0])
    return tree
def create(name,bundle,head,parent,modifier,mat,factor,rest_normals):
    co=bundle[name+'/curve'];n,k,_=co.shape
    data=bpy.data.hair_curves.new(name)
    data.add_curves([k]*n)
    data.set_types(type='CATMULL_ROM')
    obj=object_(name,data,parent)
    def attribute(name,typ,array,dom='CURVE'):
        attr=data.attributes.get(name) or data.attributes.new(name,typ,dom)
        key='vector' if typ=='FLOAT_VECTOR' else 'value'
        attr.data.foreach_set(key,np.ascontiguousarray(array,dtype='int32' if typ=='INT' else 'float32').ravel())
    attribute('position','FLOAT_VECTOR',co*SCALE,'POINT')
    attribute('radius','FLOAT',bundle[name+'/radius']*(factor*.001),'POINT')
    attribute('silver','FLOAT',bundle[name+'/shade'])
    for j,k in enumerate('abc'):attribute('root.'+k,'INT',bundle[name+'/tri'][:,j])
    attribute('mix','FLOAT_VECTOR',bundle[name+'/weight'])
    attribute('anchor','FLOAT_VECTOR',bundle[name+'/base']*SCALE)
    ns=rest_normals[bundle[name+'/tri']]
    ns=(ns*bundle[name+'/weight'][:,:,None]).sum(axis=1)
    ns/=np.maximum(1e-9,np.linalg.norm(ns,axis=-1,keepdims=True))
    attribute('follicle','FLOAT_VECTOR',ns)
    attribute('conform','FLOAT',bundle[name+'/conform'])
    data.materials.append(mat)
    obj.parent=head
    data.surface=head;data.surface_uv_map='Portrait'
    mod=obj.modifiers.new('Root attachment','NODES')
    mod.node_group=modifier
    return obj
def build(collection,head,path,factor=1.):
    pack=np.load(WORK/(path+'.npz'))
    bpy.context.view_layer.update()
    evaluated=head.evaluated_get(bpy.context.evaluated_depsgraph_get())
    rest_normals=np.empty((len(evaluated.data.vertices),3),dtype=np.float32)
    evaluated.data.vertices.foreach_get('normal',rest_normals.ravel())
    shared=attachment(head)
    mats={}
    obs=[]
    for name in dict.fromkeys(n.partition('/')[0] for n in pack.files):
        group=name.partition('.')[0]
        if group not in PALETTES:group='Beard'
        if group not in mats:mats[group]=grooming_material(group,PALETTES[group],{'Beard':.267,'Brow':.284,'Nape':.338,'Fuzz':.434}.get(group,.357))
        obs.append(create(name,pack,head,collection,shared,mats[group],factor,rest_normals))
    pack.close()
    scene=bpy.context.scene
    scene.render.hair_type='CYLINDER'
    scene.render.hair_subdiv=1
    return obs
