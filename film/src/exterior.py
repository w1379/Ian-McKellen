"""The two units are related by a half-turn around the vertical.
Existing light fixtures, glass and masonry belong to the user's Edinburgh build.
"""
from pathlib import Path
from math import radians,pi
from mathutils import Vector
import bpy,sys
F=Path(__file__).resolve().parents[1]
import firmament
X,Y,Z=1.50,78.,61.836
def sun(s,reverse,watts=.67):
    source=bpy.data.lights.new('Last light   /   West','SUN')
    source.color=(1.,.756,.508);source.energy=watts
    source.angle=radians(17.8)
    lamp=bpy.data.objects.new(source.name,source)
    s.collection.objects.link(lamp)
    pos=Vector(firmament.facing(-48,14))
    if reverse:pos.x*=-1.;pos.y*=-1.
    lamp.location=(0.,3.,6.) if reverse else (0.,100.,118.)
    lamp.rotation_euler=(-pos).to_track_quat('-Z','Y').to_euler()
    return lamp
def ignite(mats):
    rules={'Waverley  /  Opal · lens':(11.6,(1.,.568,.218)),
           'Light  /  Warmroom':(3.42,(1.,.461,.182)),
           'Light  /  Lampglow':(12.8,(1.,.449,.156)),
           'Light  /  Lamplit':(6.37,(1.,.526,.194)),
           'Light  /  Linenroom':(1.37,(1.,.697,.485)),
           'Station  /  Lighting  ·  fluor':(4.74,(.771,.912,1.)),
           'Station  /  Lighting  ·  milky':(3.24,(1.,.756,.543)),
           'Station  /  Lighting  ·  signlit':(5.32,(1.,.616,.322)),
           'Station  /  Lighting  ·  warm':(8.462,(1.,.428,.171)),
           'Traffic  /  Dipped · optical':(21.4,(1.,.718,.496)),
           'Traffic  /  Hot · optical':(24.,(1.,.864,.714)),
           'Traffic  /  Tail · optical':(8.24,(1.,.047,.016)),
           'Traffic  /  Taxi · optical':(5.61,(1.,.457,.164)),
           'Waverley  /  Redlight · lens':(6.79,(1.,.031,.005))}
    for mat in mats:
        if not mat.node_tree:continue
        n=mat.name
        if n not in rules:continue
        strength,color=rules[n]
        p=next((v for v in mat.node_tree.nodes if v.type=='BSDF_PRINCIPLED'),None)
        if p is None:continue
        for param,value in (('Emission Strength',strength),('Emission Color',(*color,1.))):
            socket=p.inputs[param]
            for link in list(socket.links):mat.node_tree.links.remove(link)
            socket.default_value=value
def street(town,score):
    from staging import pose,action
    for car in list(town.all_objects):
        if not car.name.startswith('Axle  ·  '):continue
        key='street/'+car.name.split('·')[1].strip()+'/'
        if key+'rot' not in score:continue
        p,r=score[key+'xyz'],score[key+'rot']
        pose(car,score['frames'],p,r,'Rank    /    '+car.name)
        wheels=[w for w in car.children if w.name.startswith('Wheel ')]
        for w in wheels:
            turn=1. if w.location.x>0. else -1.
            action(w,'rotation_euler',0,score['frames'],turn*score[key+'wheel'],'Rolling    /    '+w.name,.003)
        print('Rank',car.name,len(wheels),flush=True)

def attach(s,score,unit,kind):
    path=F/'work'/'town'/'Reverse.blend'
    d=bpy.data
    with d.libraries.load(str(path),link=False)as (data_in,data_out):
        data_out.collections=['Edinburgh   /   Reverse']
    town=data_out.collections[0]
    if town is None:raise ValueError('Missing Edinburgh reverse set')
    holder=d.collections.new('10   /   Old Town')
    s.collection.children.link(holder)
    runner=d.objects.new('Location   /   Waverley Bridge',None)
    holder.objects.link(runner)
    runner.instance_type='COLLECTION';runner.instance_collection=town
    runner.location=(X,Y,-Z)
    runner.rotation_euler[2]=pi
    runner.empty_display_size=.21
    print('Location',len(town.all_objects),flush=True)
    ignite(d.materials)
    # The near pylon projects directly over the first look at the sky.
    # Keep the south sign and the real north entrance behind this corner.
    for ob in list(town.all_objects):
        if ob.name in ('North  ·  railway double arrows','North  ·  station standard'):
            ob.hide_render=True
            ob.hide_viewport=True
    street(town,score)
    sun(s,True,.501)
    north(s,True)
    if kind.startswith('haar-'):
        kind=kind[5:]
        box=haar(s,.000663)
        box.location.z=-Z
    firmament.build(s,True,kind.rstrip('!'),preview=kind.endswith('!'))
    return runner


def north(s,reverse):
    source=bpy.data.lights.new('North Sea return','SUN')
    source.color=(.609,.751,1.);source.energy=.501 if not reverse else .29
    source.angle=radians(47.)
    source.specular_factor=.37
    lamp=bpy.data.objects.new(source.name,source)
    s.collection.objects.link(lamp)
    pos=Vector(firmament.facing(138,32))
    if reverse:pos.x*=-1.;pos.y*=-1.
    lamp.location=(0.,3.,6.) if reverse else (20.,56.,106.)
    lamp.rotation_euler=(-pos).to_track_quat('-Z','Y').to_euler()
    return lamp
def haar(s,density=.00083):
    # The top of the sea-fret lies just above the Old Town windows. The planetary
    # view already has the upper-atmosphere part of the slant path in its own shader.
    fog=bpy.data.materials.new('Haar    /    River level')
    fog.use_nodes=True
    t=fog.node_tree;t.nodes.clear()
    vol=t.nodes.new('ShaderNodeVolumeScatter')
    vol.inputs['Density'].default_value=density
    vol.inputs['Color'].default_value=(.726,.824,.94,1.)
    vol.inputs['Anisotropy'].default_value=.22
    out=t.nodes.new('ShaderNodeOutputMaterial');out.location.x=295.
    t.links.new(vol.outputs[0],out.inputs['Volume'])
    f=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    mesh=bpy.data.meshes.new('Low layer    /    83 m')
    mesh.from_pydata([(x,y,z)for z in (27.,83.)for x,y in [(-620.,-604.),(620.,-604.),(620.,642.),(-620.,642.)]],[],f)
    mesh.materials.append(fog)
    fogbox=bpy.data.objects.new(mesh.name,mesh)
    s.collection.objects.link(fogbox);fogbox.display_type='WIRE'
    return fogbox
