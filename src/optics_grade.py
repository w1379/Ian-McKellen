"""Portrait finish. Every slider belongs to one Gaze empty.

The original pigment, dimensions, transmission and optical normal are kept.
Eye finish = 0 restores the neutral materials. All dependencies are ordinary
Blender material nodes and native single-property drivers.
"""
import bpy
from optics import _node, _image, _image_node

# Initial values, upper limits and descriptions for the Custom Properties UI.
CONTROLS = {
    "Eye finish": (1., 1., "Mix from neutral (0) to the portrait finish (1)"),
    "Iris light": (.60, 1.45, "Linear brightness of the iris pigment"),
    "Iris chroma": (.64, 1., "Retention of the original iris colour"),
    "Iris green": (.31, 1., "Shift the slate fibres toward sage grey"),
    "Sclera light": (.65, 1.32, "Linear brightness of the sclera and arcus"),
    "Capillaries": (1.32, 2.5, "Emphasise small conjunctival vessels"),
    "Lid shade": (.72, 1., "Extra attenuation at the moving eyelids and canthi"),
}


def _connect(tree, target, value):
    if isinstance(value,bpy.types.NodeSocket):
        tree.links.new(value,target)
    else:
        target.default_value = value


def _slider(tree, root, name, x, y):
    n = _node(tree,"Value",name,x,y)
    n.width = 166
    s = n.outputs[0]
    s.default_value = root[name]
    d = s.driver_add("default_value").driver
    d.type = 'AVERAGE'
    v = d.variables.new()
    v.type = 'SINGLE_PROP'
    v.targets[0].id = root
    v.targets[0].data_path = '["'+name+'"]'
    return s


def _mix(tree, label, a, b, fac, x, y, mode='MIX'):
    n = _node(tree,"MixRGB",label,x,y)
    n.blend_type = mode
    _connect(tree,n.inputs[0],fac)
    _connect(tree,n.inputs[1],a)
    _connect(tree,n.inputs[2],b)
    return n.outputs[0]


def _scale(tree, label, source, factor, x, y):
    n = _node(tree,"VectorMath",label,x,y)
    n.operation = 'SCALE'
    _connect(tree,n.inputs[0],source)
    _connect(tree,n.inputs['Scale'],factor)
    return n.outputs[0]


def _scalar(tree, op, label, a, b, x, y):
    n = _node(tree,"Math",label,x,y)
    n.operation = op
    _connect(tree,n.inputs[0],a)
    _connect(tree,n.inputs[1],b)
    return n.outputs[0]


def _insert(tree, label, name, channels, x, y):
    """Interpose a small colour group with a bypass on each incoming wire."""
    g = bpy.data.node_groups.new(name,"ShaderNodeTree")
    for direction in ('INPUT','OUTPUT'):
        for channel in channels:
            g.interface.new_socket(name=channel,in_out=direction,socket_type="NodeSocketColor")
    wrapper = _node(tree,"Group",label,x,y)
    wrapper.node_tree = g
    wrapper.width = 214
    for channel,dest in channels.items():
        if dest.is_linked:
            _connect(tree,wrapper.inputs[channel],dest.links[0].from_socket)
        else:
            _connect(tree,wrapper.inputs[channel],dest.default_value)
        _connect(tree,dest,wrapper.outputs[channel])
    entrance = g.nodes.new("NodeGroupInput")
    entrance.location = (-970,396)
    exit_ = g.nodes.new("NodeGroupOutput")
    exit_.location = (922,396)
    return g,entrance.outputs,exit_.inputs


def _iris_grade(t, root, key):
    stroma = next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED')
    base = stroma.inputs['Base Color']
    base.links[0].from_node.location.x = -792
    g,src,dst = _insert(t,"Stroma · "+key,"Iris pigment · "+key,
                        {"Stroma":base},-474,671)
    source = src["Stroma"]
    finish = _slider(g,root,"Eye finish",351,699)
    chroma = _slider(g,root,"Iris chroma",-749,642)
    green = _slider(g,root,"Iris green",-518,834)
    light = _slider(g,root,"Iris light",-184,693)
    grey = _node(g,"VectorMath","Pigment luminance",-751,183)
    grey.operation='DOT_PRODUCT'
    _connect(g,grey.inputs[0],source)
    grey.inputs[1].default_value = (.2126,.7152,.0722)
    tint = _mix(g,"Mute blue",grey.outputs['Value'],source,chroma,-498,421)
    sage = _mix(g,"Cool mineral grey",tint,(.959,1.17,.822,1.),green,-256,416,'MULTIPLY')
    iris = _scale(g,"Pigment density",sage,light,13,405)
    final = _mix(g,"Neutral / portrait",source,iris,finish,583,403)
    _connect(g,dst['Stroma'],final)


def _globe_grade(t, root, key):
    white = next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED')
    glass = next(n for n in t.nodes if n.type=='BSDF_GLASS')
    base = white.inputs['Base Color']
    base.links[0].from_node.location = (-1153,548)
    g,src,dst = _insert(t,"Aging and occlusion · "+key,"Tunic finish · "+key,
                        {"Sclera":base, "Cornea":glass.inputs['Color']},-597,565)
    finish = _slider(g,root,"Eye finish",327,891)
    value = _slider(g,root,"Sclera light",-519,660)
    vessels = _slider(g,root,"Capillaries",-969,1028)
    lid = _slider(g,root,"Lid shade",-203,-311)
    # These are sparse branching vascular beds in the local globe UVs.
    bed = _image_node(g,"Conjunctival bed",_image("Capillary_"+key,True),-1127,808)
    amount = _scalar(g,"MULTIPLY","Vessel density",vessels,bed,-761,887)
    amount.node.use_clamp=True
    pigment = _mix(g,"Haemoglobin",src["Sclera"],(.486,.077,.064,1.),
                   amount,-508,416,'MULTIPLY')
    tunic = _scale(g,"Scleral albedo",pigment,value,-269,426)
    # Trace from the external face, never from the inner iris under glass.
    # At any pose, the actual eyelids limit the open hemisphere.
    ao = _node(g,"AmbientOcclusion","Nearby geometry",-998,-125,Distance=.0041)
    ao.samples=8
    ao.only_local=False
    loss = _scalar(g,"SUBTRACT","Blocked sky",1.,ao.outputs["AO"],-734,-72)
    curve = _scalar(g,"POWER","Falloff",loss,.695,-510,-76)
    shade = _scalar(g,"MULTIPLY","Contact shade",curve,lid,-203,-49)
    occluded = _mix(g,"Warm tissue bounce",tunic,(.165,.066,.052,1.),
                    shade,91,422,'MULTIPLY')
    aperture = _mix(g,"Over the iris",src["Cornea"],(.154,.125,.114,1.),
                    shade,94,-64,'MULTIPLY')
    white_out = _mix(g,"Neutral / portrait",src["Sclera"],occluded,finish,589,552)
    glass_out = _mix(g,"Neutral / portrait",src["Cornea"],aperture,finish,589,122)
    _connect(g,dst["Sclera"],white_out)
    _connect(g,dst["Cornea"],glass_out)


def install(root, **settings):
    """Add or update the finish on one existing optical assembly in place."""
    if not root.get("globe_radius_mm"):
        raise ValueError("Expected an optical gaze pivot")
    for key in settings:
        if key not in CONTROLS:
            raise KeyError(key)
    for name,(initial,upper,helptext) in CONTROLS.items():
        if name not in root:
            root[name]=initial
            root.id_properties_ui(name).update(min=0.,max=upper,default=initial,
                                                precision=3,description=helptext)
        if name in settings:
            root[name]=min(upper,max(0.,float(settings[name])))
    globe = next(o for o in root.children if o.get("optical_surface"))
    iris = next(o for o in root.children if o.type=='MESH' and o.data.shape_keys
                and o.data.shape_keys.key_blocks.get("Pupil"))
    shell_tree = next(n.node_tree for n in globe.data.materials[0].node_tree.nodes
                      if n.type=='GROUP')
    if not shell_tree.get('optical_finish'):
        tunic = next(n.image for n in shell_tree.nodes if n.type=='TEX_IMAGE'
                     and n.label.startswith('Sclera'))
        key = "L" if "Tunic_L" in tunic.name else "R"
        _iris_grade(iris.data.materials[0].node_tree,root,key)
        _globe_grade(shell_tree,root,key)
        shell_tree['optical_finish']=1
        # A scene made before the finish may already contain a wet edge.
        # Cycles AO reads the whole support mesh as opaque, even its clear
        # portions. Exclude only this assembly's translucent wet overlay.
        for wet in bpy.data.objects:
            if not wet.get("lacrimal_v1"):
                continue
            if any(n.type=='OBJECT_INFO' and n.inputs["Object"].default_value==globe
                   for m in wet.modifiers if m.type=='NODES' and m.node_group
                   for n in m.node_group.nodes):
                wet.visible_shadow=False
    root.update_tag()
    return root
