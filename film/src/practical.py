"""Exterior light rig. Silver sky, a cool break behind the actor and reflected stone.
Power is editable in the Blender graph editor, including the cooling of the key under eclipse.
"""
from pathlib import Path
import bpy,math,numpy as np
import studio,cinematography
from staging import F,ROOT,action
from mathutils import Vector
def photographic(s):
    s.view_settings.view_transform='AgX'
    s.view_settings.look='AgX - Medium High Contrast'
    s.view_settings.exposure=.063
    s.view_settings.gamma=1.
    s.view_settings.use_curve_mapping=False
    s.render.film_transparent=False
    s.render.dither_intensity=.63
def proxy(s):
    w=bpy.data.worlds.new("Haar     /     On the bridge")
    w.use_nodes=True;s.world=w
    b=w.node_tree
    def node(type,x):
        n=b.nodes.new('ShaderNode'+type);n.location=(x,0)
        return n
    tc=node('TexCoord',-1400)
    ma=node('Mapping',-1180)
    env=node('TexEnvironment',-950)
    b.links.new(tc.outputs['Generated'],ma.inputs[0]);b.links.new(ma.outputs[0],env.inputs[0])
    ma.inputs['Rotation'].default_value=(0,0,1.2)
    env.image=bpy.data.images.load(str(F/'assets'/'sky'/'citrus_orchard_road_puresky_8k.hdr'))
    env.image.scale(3072,1536)
    bg=next(n for n in b.nodes if n.type=='BACKGROUND')
    b.links.new(env.outputs[0],bg.inputs['Color']);bg.inputs[1].default_value=.34

def cheek_felt(depth=2.74):
    """Taper the foam inside the felt along the jaw, leaving the welt attached.
    The 24 vertices in each ring run from the lower lip over to the hidden seam.
    Coordinates on these two pads are in helmet space, in metres.
    """
    obj=bpy.data.objects['17  ·  Temple pads']
    m=obj.data
    if obj.get("Felt / set") or depth<=0:return
    assert len(m.vertices)==2*94*24
    a=np.empty((len(m.vertices),3),np.float32)
    m.vertices.foreach_get('co',a.ravel())
    w=np.array([0,.14,.42,.68,.82,.882,.89,.88,.86,.88,.955,1.,.98,.87,.734,.534,.303,.135,.07,.03,0.,0.,0.,0.],np.float32)
    x,y,z=a.T
    def ramp(t):
        t=np.clip(t,0.,1.)
        return t*t*(3.-2.*t)
    delta=.001*depth*ramp((z+.083)/.011)*ramp((-.049-z)/.014)*np.tile(w,188)
    x-=np.sign(x)*.809*delta
    y+=.588*delta
    m.vertices.foreach_set('co',a.ravel())
    m.update()
    obj["Felt / set"]=depth

def expose(s,unit,score):
    """Scale the exterior. Maintain a linked family of narrow returns for the metal."""
    d=bpy.data
    for name,f in [('Last light   /   West',0.86),('North Sea return',.691)]:
        if name in d.objects:d.objects[name].data.energy*=f
    sky=s.world.node_tree.nodes.get('Haar')
    if sky:sky.inputs['Strength'].default_value*=.95
    cheek_felt(2.82)
    return setup(s,unit,score)

def setup(s,unit,score):
    rig=studio.collection('09   /   Blue hour on the bridge')
    # Keep every shutter clear of the lighting change at the reverse cuts.
    source_times=score['frames']
    guards=np.array([211.29,211.71,665.29,665.71,1279.29,1279.71])
    T=np.sort(np.r_[source_times,guards])
    sun,orbit,road=(np.interp(T,source_times,score['sky/'+key]) for key in ('sun','earth','city'))
    def ease(a,b):
        w=np.clip((T-a)/(b-a),0.,1.)
        return w*w*(3.-2.*w)
    # The reverse angle looks directly into a break in the clouds. Flag it back
    # and expose the opposite building in the lacquer, keeping eye light and
    # soft fill continuous. On the approach the actor walks out of shadow.
    screen=(ease(211.24,211.76)-ease(665.24,665.76))*(1.-.38*ease(494.,664.))
    screen+=ease(857.,1078.)-ease(1279.24,1279.76)
    def lamp(name,p,wh,watts,color,ratio,fade,gloss=True,disk=False,turn=0,at=(0,-3,-19)):
        pos=(np.asarray(p)-at)*ratio+at
        sizes=np.asarray(wh)*ratio
        watts*=ratio*ratio
        source=cinematography.lamp(rig,name,pos,at,sizes,watts,color,gloss,disk,turn)
        source.parent=unit
        action(source.data,'energy',None,T,watts*fade,'Light   /   '+source.name,0.)
        return source
    lamp('Window   /   stone',(258,306,212),(168,275),3.46*0.811,(1,0.895,0.782),
         1.68,(.91*sun+.07)*(1.-.069*screen),turn=9)
    west=.813*sun+.16
    lamp('Opening   /   west',(284,-152,84),(122,201),6.44*0.408,(0.64,0.778,0.958),
         1.248,west*(1.-.985*screen),True,True,8,(34,-29,8))
    lamp('Opening   /   parapet',(101,-310,132),(94,244),6.44*0.171,(0.672,0.802,1),
         1.527,west*screen,True,True,9,(34,-29,8))
    lamp('Reflection   /   slates',(274,-95,47),(85,273),6.44*.053,(.85,.878,1.),
         1.528,west*screen,True,True,7,(34,-29,8))
    lamp('Bounce   /   west',(273,-142,-167),(280,177),.89*0.323,(0.929,0.809,0.698),
         1.276,(.73*sun+.247)*(1.-.52*screen),False,True)
    lamp('Vault   /   burnished',(-43,-245,417),(378,175),1.17*.85,(.741,.859,1.),
         1.68,.97+orbit*.177,True,True,18)
    lamp('Arc   /   steel',(-295,-174,156),(151,279),1.64*0.995,(0.442,0.653,0.949),
         1.289,.968+orbit*.108,turn=-18)
    lamp('East   /   reflected',(-206,312,42),(272,343),.49*.609,(.739,.806,.922),
         1.46,road,False)
    lamp('Window   /   glass',(-128,429,108),(58,97),.37*.92,(.87,.948,1.),
         1.68,.98+orbit*.14,turn=-8)
    lamp('Lintel   /   glass',(-169,427,118),(13,83),.048*1.037,(.87,.948,1.),
         1.68,.98+orbit*.14,turn=-8)
    lamp('Street   /   bounce',(136,167,-289),(330,282),.202*0.487,(0.869,0.721,0.632),
         1.68,road*(1.-.23*screen),False)
    lamp('Return   /   second Earth',(-106,637,466),(362,244),2.213*.48,(.498,.761,1.),
         1.89,.014+orbit*.988,True,True,-7)
    return rig
