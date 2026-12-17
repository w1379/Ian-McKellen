"""Pose-aware eyelid support for the procedural head. Blender 5.2, metres.

Call install(head, face, eyes) before topology-changing modifiers evaluate.
The actual rotating outer eye meshes are the ray targets. The head stays one
mesh, with all UVs, shape keys, materials and vertex groups untouched.
"""
import bpy
import numpy as np
from optics import front_mm


def _ease(v, start, end):
    t = np.clip((v-start)/(end-start), 0.,1.)
    return t*t*(3.-2.*t)


def _surface(root):
    meshes = [ob for ob in root.children if ob.type == 'MESH']
    for ob in meshes:
        if ob.get("optical_surface") or ob.name.startswith("Globe"):
            return ob
    raise ValueError("The gaze pivot must have its optical boundary as a child")


def _bindings(head, face, eyes):
    # Interpolate an entire stack of tarsal loops from its marginal footprint.
    # A per-vertex nearest-point wrap would flatten the overlapping hood.
    feat = np.asarray(face['feat'])
    verts = np.asarray(face['verts'])
    size = len(head.data.vertices)
    if len(feat) != size or len(verts) != size:
        raise ValueError("Contact data must correspond to the original head topology")
    reference = np.zeros(size, np.int32)
    opposing = np.zeros(size, np.int32)
    clearance = np.zeros(size, np.float32)
    cushion = np.full(size,-.006, np.float32)
    coupling = np.zeros(size, np.float32)
    influence = np.zeros(size, np.float32)
    inv = head.matrix_world.inverted_safe()
    for side in (-1,1):
        idx = np.flatnonzero((np.abs(feat[:,0]) == 1) & (verts[:,0]*side > 0.))
        rim = idx[feat[idx,1] == 0.]
        if not len(rim) or len(idx)%len(rim):
            raise ValueError("Incomplete palpebral loops")
        ref = np.tile(rim,len(idx)//len(rim))
        if np.max(np.abs(feat[ref,2]-feat[idx,2])) > .001:
            raise ValueError("Palpebral rings must share a parametric seam")
        partner = rim[(-np.arange(len(ref))) % len(rim)]
        if np.max(np.abs(feat[ref,2]-feat[partner,2])) > .02:
            raise ValueError("Opposite margins must have paired vertices")
        origin = np.array(inv @ eyes[side].matrix_world.translation)*[1e3,-1e3,1e3]
        p = verts[ref] - origin
        r = np.hypot(p[:,0],p[:,2])
        gap = p[:,1] - front_mm(r)
        k = feat[idx,1]
        # Follow the actual conjunctival rim with a common displacement.
        amp = _ease(k,-4.8,-.92) * _ease(k,11.82,9.74)
        amp *= _ease(np.abs(p[:,0]),11.48,9.6)
        amp *= _ease(gap,2.66,1.10)
        reference[idx] = ref
        opposing[idx] = partner
        clearance[idx] = np.clip(gap,.105,1.96)*.001
        # Keep both walls of the upper crease moving together, so a
        # closed, laterally turned eye cannot reverse the narrow fold.
        common = np.maximum(clearance[idx],clearance[partner])*1e3
        coupling[idx] = _ease(k,7.54,4.01)*_ease(common,1.17,.39)
        coupling[idx] *= _ease(np.abs(p[:,0]),11.34,9.1)
        influence[idx] = amp
        # A second, one-sided pressure limit on the draping outer skin.
        # The mucosal return must intersect the limbus to seal the opening.
        pad = .149 + .214*_ease(k,.02,.65) + .247*_ease(k,2.38,6.17)
        # Subdivision rounds a deeper canthal return into its leading
        # edge. Keep a little more reserve where that curvature is high.
        pad += .155*_ease(gap,.387,.817)*_ease(k,1.30,.19)
        cushion[idx] = np.where(k<0.,-.006,pad*.001)
    return reference, clearance, cushion, coupling, opposing, influence


def _graph(objects, names):
    group = bpy.data.node_groups.new("Optics · Tarsal support", 'GeometryNodeTree')
    group.interface.new_socket(name="Geometry",in_out='INPUT',socket_type='NodeSocketGeometry')
    group.interface.new_socket(name="Geometry",in_out='OUTPUT',socket_type='NodeSocketGeometry')
    def node(kind,label,x,y,width=164):
        n = group.nodes.new(kind)
        n.label,n.location,n.width = label,(x,y),width
        return n
    def link(output,n,key):
        group.links.new(output,n.inputs[key])
    def read(name,kind,label,x,y):
        n=node('GeometryNodeInputNamedAttribute',label,x,y,190)
        n.data_type=kind
        n.inputs['Name'].default_value=name
        return n.outputs['Attribute']
    def mathnode(op,label,a,b,x,y):
        n=node('ShaderNodeMath',label,x,y)
        n.operation=op
        for i,val in enumerate((a,b)):
            if isinstance(val,bpy.types.NodeSocket):
                link(val,n,i)
            elif val is not None:
                n.inputs[i].default_value=val
        return n.outputs[0]
    source = node('NodeGroupInput',"Posed head",-3880,1158)
    output = node('NodeGroupOutput',"Same topology",2390,1158)
    shells = node('GeometryNodeJoinGeometry',"Both shells",-1278,192)
    for j,ob in enumerate(objects):
        n=node('GeometryNodeObjectInfo',ob.name,-1547,263-335*j,190)
        n.transform_space='RELATIVE'
        n.inputs['Object'].default_value=ob
        n.inputs['As Instance'].default_value=False
        link(n.outputs['Geometry'],shells,'Geometry')
    ref = read(names[0],'INT',"Marginal vertex",-3830,663)
    pair = read(names[4],'INT',"Opposing vertex",-3830,361)
    p = node('GeometryNodeInputPosition',"",-3830,890)
    gap = read(names[1],'FLOAT',"Rest clearance · metres",-3830,72)
    def sample(index,field,kind,label,y):
        n=node('GeometryNodeSampleIndex',label,-3498,y,201)
        n.data_type=kind
        n.domain='POINT'
        link(source.outputs['Geometry'],n,'Geometry')
        link(field,n,'Value')
        link(index,n,'Index')
        return n.outputs[0]
    def vector(op,a,b,label,x,y):
        n=node('ShaderNodeVectorMath',label,x,y,191)
        n.operation=op
        link(a,n,0)
        link(b,n,'Scale' if op=='SCALE' else 1)
        return n.outputs[0]
    posed = sample(ref,p.outputs[0],'FLOAT_VECTOR',"This rim",925)
    partner = sample(pair,p.outputs[0],'FLOAT_VECTOR',"Opposite rim",556)
    pair_gap = sample(pair,gap,'FLOAT',"Opposite clearance",173)
    # Let the opposing margins share a support point over the final
    # fraction of closure. Each side retains its own sculpted thickness.
    chord = vector('SUBTRACT',partner,posed,"Interlid chord",-3170,658)
    axes = node("ShaderNodeSeparateXYZ","Vertical gap",-2928,574)
    link(chord,axes,0)
    width = mathnode('ABSOLUTE',"Aperture height",axes.outputs[2],None,-2691,526)
    share = node('ShaderNodeMapRange',"Share at closure",-2463,615,179)
    share.interpolation_type='SMOOTHSTEP'
    share.inputs['From Min'].default_value=.000207
    share.inputs['From Max'].default_value=.001136
    share.inputs['To Min'].default_value=.5
    share.inputs['To Max'].default_value=0.
    link(width,share,'Value')
    midway = vector('SCALE',chord,share.outputs[0],"Symmetric support",-2187,673)
    anchor = vector('ADD',posed,midway,"Margin sample",-1928,782)
    diff = mathnode('SUBTRACT',"Clearance span",pair_gap,gap,-2852,41)
    adj = mathnode('MULTIPLY',"Coupled offset",diff,share.outputs[0],-2184,175)
    rest = mathnode('ADD',"Joint clearance",gap,adj,-1944,178)
    def raycast(position,label,y,fallback):
        start = node('ShaderNodeVectorMath',"Start 3 mm forward",-1264,y-136,190)
        start.operation='ADD'
        start.inputs[1].default_value=(0.,-.003,0.)
        link(position,start,0)
        ray = node('GeometryNodeRaycast',label,-1008,y,210)
        ray.data_type='FLOAT'
        ray.inputs['Ray Direction'].default_value=(0.,1.,0.)
        ray.inputs['Ray Length'].default_value=.011
        link(shells.outputs[0],ray,'Target Geometry')
        link(start.outputs[0],ray,'Source Position')
        span = mathnode("SUBTRACT","Bare penetration",.003,ray.outputs["Hit Distance"],-733,y-224)
        valid = node("GeometryNodeSwitch","Ignore miss",-497,y-123,185)
        valid.input_type='FLOAT'
        link(ray.outputs["Is Hit"],valid,"Switch")
        valid.inputs["False"].default_value=fallback
        link(span,valid,"True")
        return valid.outputs[0]
    depth = raycast(p.outputs[0],"Individual outer skin",-125,-.006)
    margin = raycast(anchor,"Central lid edge",613,-.006)
    delta = mathnode('ADD',"Required support",rest,margin,11,390)
    limit = node('ShaderNodeClamp',"Travel stops",318,395)
    limit.inputs['Min'].default_value=-.00082
    limit.inputs['Max'].default_value=.00152
    link(delta,limit,'Value')
    magnitude = mathnode("ABSOLUTE","Magnitude",delta,None,317,94)
    noise = node('ShaderNodeMapRange',"Ignore tessellation noise",554,-11,197)
    noise.interpolation_type='SMOOTHSTEP'
    noise.inputs['From Min'].default_value=.0000036
    noise.inputs['From Max'].default_value=.000026
    link(magnitude,noise,'Value')
    spring = read(names[3],'FLOAT',"Tarsal coupling",554,414)
    fade = mathnode('MULTIPLY',"Smooth travel",spring,noise.outputs[0],810,137)
    signed = mathnode('MULTIPLY',"Supported loops",fade,limit.outputs[0],1038,426)
    pad = read(names[2],'FLOAT',"Skin cushion · metres",531,-438)
    outward = mathnode("ADD","Envelope",depth,pad,998,-226)
    floor = node('ShaderNodeMath',"Maintain skin thickness",1289,343,202)
    floor.operation='SMOOTH_MAX'
    floor.inputs[2].default_value=.000084
    link(signed,floor,0)
    link(outward,floor,1)
    strength = read(names[5],'FLOAT',"Editable lid mask",1229,-288)
    travel = mathnode('MULTIPLY',"Regional falloff",floor.outputs[0],strength,1555,347)
    vec = node("ShaderNodeVectorMath","Preserve silhouette",1783,343,185)
    vec.operation='SCALE'
    vec.inputs[0].default_value=(0.,-1.,0.)
    link(travel,vec,'Scale')
    deform = node("GeometryNodeSetPosition","Displace in Y only",2103,661,190)
    link(source.outputs['Geometry'],deform,'Geometry')
    link(strength,deform,'Selection')
    link(vec.outputs[0],deform,'Offset')
    link(deform.outputs[0],output,'Geometry')
    return group


def install(head,face,eyes):
    """Add one editable group and five point attributes. Returns the modifier."""
    for mod in head.modifiers:
        if mod.type == 'NODES' and mod.node_group and mod.node_group.get("eyelid_contact_v1"):
            return mod
    bpy.context.view_layer.update()
    shells = [_surface(eyes[k]) for k in (-1,1)]
    indices,clearance,cushion,coupling,opposing,weight = _bindings(head,face,eyes)
    names=[]
    for title,kind,values in (("Rim index",'INT',indices),
                              ("Rim clearance",'FLOAT',clearance),
                              ("Lid cushion",'FLOAT',cushion),
                              ("Lid coupling",'FLOAT',coupling),
                              ("Opposing rim",'INT',opposing)):
        attr = head.data.attributes.new(title,kind,'POINT')
        names.append(attr.name)
        attr.data.foreach_set("value",values)
    active = head.vertex_groups.active_index
    vg = head.vertex_groups.new(name="Optics · Tarsal falloff")
    bins = np.rint(weight*255).astype(np.uint8)
    for value in np.unique(bins):
        if value > 0:
            vg.add(np.flatnonzero(bins==value).tolist(),float(value)/255.,'REPLACE')
    head.vertex_groups.active_index=active
    group = _graph(shells,names+[vg.name])
    mod = head.modifiers.new("Optics · Eyelid contact",'NODES')
    mod.node_group=group
    group["eyelid_contact_v1"]=True
    first_sub = next((i for i,m in enumerate(head.modifiers)
                      if m.type in {'SUBSURF','MULTIRES','REMESH'}),0)
    head.modifiers.move(len(head.modifiers)-1,first_sub)
    return mod
