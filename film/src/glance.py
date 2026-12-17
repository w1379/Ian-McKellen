"""Optional q03 exterior eye treatment for a local copy of Magneto.blend.

Call install() once after the stage is built. Omit it for the portrait look.
Only optical materials are changed. There is no light, view-space texture,
emission, shape-key edit, driver replacement or camera dependency.
"""
import bpy


def _node(tree,label):
    return next(n for n in tree.nodes if n.label==label)


def _globe(root):
    """Use the actual materials on this eye, including localized Blender copies."""
    globe=next(o for o in root.children if o.get('optical_surface'))
    iris=next(o for o in root.children if o.type=='MESH' and o.data.shape_keys
              and o.data.shape_keys.key_blocks.get('Pupil'))
    lens=next(o for o in root.children if o.name.startswith('Lens ·'))
    interface=next(n.node_tree for n in globe.data.materials[0].node_tree.nodes if n.type=='GROUP')
    stroma=iris.data.materials[0].node_tree
    tunic=next(n.node_tree for n in interface.nodes if n.type=='GROUP'
               and n.node_tree.name.startswith('Tunic finish'))
    pigment=next(n.node_tree for n in stroma.nodes if n.type=='GROUP'
                 and n.node_tree.name.startswith('Iris pigment'))
    surface=_node(interface,'Precorneal film').node_tree

    # The lid and lashes already shade incident light in Cycles. Darkening
    # the glass again effectively paints the shadow onto the reflected sky.
    # Retain modest tissue occlusion on the opaque conjunctiva.
    _node(tunic,'Over the iris').inputs[2].default_value=(1.,1.,1.,1.)
    _node(tunic,'Warm tissue bounce').inputs[2].default_value=(.53,.43,.386,1.)
    _node(interface,'Anterior transmittance').inputs['Color'].default_value=(.967,.974,.977,1.)
    _node(interface,'Hydrated sclera').inputs[1].default_value=-.008
    white=_node(interface,'Sclera · shallow scattering')
    white.inputs['IOR'].default_value=1.337
    white.inputs['Specular IOR Level'].default_value=.5

    # Keep the existing fibre maps, lens curvature, optical axis and controls.
    # Remove the additional portrait pigment multiplier and retain age-related
    # backscatter through the physical pupil opening.
    _node(pigment,'Pigment depth').inputs['Scale'].default_value=1.
    _node(surface,'Optical ripple').inputs['Distance'].default_value=.000013
    _node(surface,'Microscopic spread').inputs[1].default_value=.012
    _node(surface,'Tear layer').inputs[1].default_value=.003
    crystal=lens.data.materials[0].node_tree
    _node(crystal,'Faint lens scatter').inputs['Color'].default_value=(.043,.042,.039,1.)
    _node(crystal,'Backscatter fraction').outputs[0].default_value=.304


def _tissue(wet):
    film,fold,lining=(m.node_tree for m in wet.data.materials)
    edge=_node(lining,'Wet free margin')
    edge.inputs['Coat Weight'].default_value=1.
    edge.inputs['Coat Roughness'].default_value=.044
    edge.inputs['Roughness'].default_value=.16
    edge.inputs['Subsurface Weight'].default_value=.51
    edge.inputs['Subsurface Scale'].default_value=.00032
    inner=_node(fold,'Moist conjunctiva')
    inner.inputs['Coat Weight'].default_value=.97
    inner.inputs['Roughness'].default_value=.204
    _node(fold,'Fine tissue').inputs['Distance'].default_value=.000023
    patch=_node(fold,'Patchy wetness')
    patch.inputs['To Min'].default_value=.051
    patch.inputs['To Max'].default_value=.1

    # The q03 menisci are closed meshes. Resolve both interfaces for viewing
    # rays, so a change of camera angle moves the refracted sliver of skin.
    # Direct lighting keeps the thin-film shadow approximation already used
    # by the globe. The original shader remains available in the material.
    if any(n.label=='Exterior tear film' for n in film.nodes):
        return
    out=next(n for n in film.nodes if n.type=='OUTPUT_MATERIAL')
    clear=_node(film,'Clear liquid')
    def make(kind,label,x,y):
        n=film.nodes.new('ShaderNode'+kind)
        n.label=label
        n.location=x,y
        return n
    water=make('BsdfGlass','Air to tears',-21,-301)
    water.inputs['IOR'].default_value=1.337
    water.inputs['Roughness'].default_value=.042
    rays=make('LightPath','Light connections',-682,-258)
    guard=make('Math','Diffuse or shadow',-384,-294)
    guard.operation='MAXIMUM'
    mix=make('MixShader','Exterior tear film',278,-180)
    out.location=565,-160
    link=film.links.new
    link(rays.outputs['Is Diffuse Ray'],guard.inputs[0])
    link(rays.outputs['Is Shadow Ray'],guard.inputs[1])
    link(guard.outputs[0],mix.inputs[0])
    link(water.outputs[0],mix.inputs[1])
    link(clear.outputs[0],mix.inputs[2])
    link(mix.outputs[0],out.inputs['Surface'])


def install():
    """Apply to the active q03 scene. Repeated calls keep one optical boundary."""
    objects=bpy.context.scene.objects
    eyes=[o for o in objects if o.get('globe_radius_mm')]
    wet=next((o for o in objects if o.get('lacrimal_detail')),None)
    if len(eyes)!=2 or wet is None:
        raise ValueError('glance.install() expects one q03 head with both Gaze pivots and tear meshes')
    for eye in eyes:
        _globe(eye)
    _tissue(wet)
    return wet
