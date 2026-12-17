"""Cycles skin, in scene metres. Maps and UVs follow all facial controls."""
from pathlib import Path
import bpy
def node(tree,kind,name,pos,**kwargs):
    n=tree.nodes.new('ShaderNode'+kind)
    n.label=name;n.name=name;n.location=pos
    for k,v in kwargs.items():
        inp=n.inputs.get(k.replace('_',' '))
        if inp is not None:
            if isinstance(v,bpy.types.NodeSocket):tree.links.new(v,inp)
            else:inp.default_value=v
    return n
def photo(tree,folder,base,label,uv,pos,is_data=False):
    image=bpy.data.images.load(str(folder/(base+'.png')),check_existing=True)
    image.name='Face   |   '+label
    image.colorspace_settings.name='Non-Color' if is_data else 'sRGB'
    if not image.packed_file:image.pack()
    n=node(tree,'TexImage',label,pos,Vector=uv)
    n.image=image;n.extension='REPEAT';n.interpolation='Linear'
    n.width=248
    return n.outputs['Color']
def moist(name,color,rough,amount,radius):
    from studio import plain
    m=plain(name,color,rough,.383)
    n=m.node_tree.nodes.get('Principled BSDF')
    n.inputs['Subsurface Weight'].default_value=amount
    n.inputs['Subsurface Scale'].default_value=radius*.001
    n.inputs['Subsurface Radius'].default_value=(1.,.43,.25)
    n.inputs['IOR'].default_value=1.39
    return m
def skin(folder,bump=.71,radius=1.46,sss=1.,exposure=1.):
    m=bpy.data.materials.new('01   |   Epidermis')
    m.diffuse_color=(.47,.224,.157,1)
    m.use_nodes=True;tree=m.node_tree;tree.nodes.clear()
    uv=node(tree,'UVMap','Intrinsic portrait atlas',(-1360,240))
    uv.uv_map='Portrait'
    albedo=photo(tree,folder,'pigment','Reflectance • sRGB 16',uv.outputs[0],(-1100,540))
    spec=photo(tree,folder,'response','R roughness   G sheen   B SSS',uv.outputs[0],(-1100,212),True)
    micro=photo(tree,folder,'relief','Relief ±160 µm',uv.outputs[0],(-1100,-132),True)
    data=node(tree,'SeparateColor','Tissue response',(-748,186),Color=spec)
    fix=node(tree,'VectorMath','Reflectance trim',(-737,530))
    fix.operation='SCALE'
    tree.links.new(albedo,fix.inputs[0]);fix.inputs['Scale'].default_value=exposure
    s=node(tree,'Math','Scattering mix',(-453,12))
    s.operation='MULTIPLY'
    tree.links.new(data.outputs[2],s.inputs[0])
    s.inputs[1].default_value=sss
    surf=node(tree,'Bump','Surface relief • mm',(-694,-225),Strength=bump,Distance=.00032,Height=micro)
    bs=node(tree,'BsdfPrincipled','Dermis • diffuse transport',(-112,471),
       Base_Color=fix.outputs[0],Metallic=0.,Roughness=data.outputs[0],
       IOR=1.415,Specular_IOR_Level=data.outputs[1],Normal=surf.outputs[0],
       Subsurface_Weight=s.outputs[0],Subsurface_Scale=radius*.001,Subsurface_Radius=(1.,.402,.217),
       Subsurface_IOR=1.396,Subsurface_Anisotropy=.32,
       Coat_Weight=.015,Coat_Roughness=.37,Coat_IOR=1.345,Coat_Normal=surf.outputs[0])
    bs.subsurface_method='RANDOM_WALK'
    bs.width=273
    node(tree,'OutputMaterial','Skin', (253,492),Surface=bs.outputs[0])
    coral=moist('02   |   Lid lining',(.371,.092,.068),.29,.73,.98)
    inner=moist('03   |   Buccal lining',(.257,.060,.057),.334,.73,1.33)
    turbinate=moist('04   |   Nasal vestibule',(.21,.064,.055),.478,.562,1.06)
    return [m,coral,inner,turbinate]


def topology(head,folder,amount=1.):
    """Geometric mesostructure. High-frequency epidermis stays in the BSDF."""
    p=folder/'dermis.png'
    if not p.is_file() or not amount:return None
    image=bpy.data.images.load(str(p),check_existing=True)
    image.colorspace_settings.name='Non-Color'
    image.name='Face   |   Dermis ±240 µm'
    if not image.packed_file:image.pack()
    sampler=bpy.data.textures.new('Face   |   Dermis surface',type='IMAGE')
    sampler.image=image
    sampler.use_interpolation=True
    sampler.use_alpha=False
    sampler.extension='EXTEND'
    sampler.filter_size=1.
    mod=head.modifiers.new('Dermis   |   0.48 mm','DISPLACE')
    mod.texture=sampler
    mod.texture_coords='UV'
    mod.uv_layer='Portrait'
    mod.direction='NORMAL'
    mod.space='LOCAL'
    mod.strength=.00048*amount
    mod.mid_level=32768./65535.
    mod.show_expanded=False
    return mod
