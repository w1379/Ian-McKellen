"""South across Waverley Bridge. A deliberate lift in a single 8.3 second take."""
from pathlib import Path
import sys,math,time
from math import radians as r,sin,cos
import bpy
F=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(F/'src'),str(F.parent/'src')]
import location,first_unit,practical,firmament,exterior
s=bpy.context.scene;d=bpy.data
def camera(s,cam=None,version='south'):
    if not cam:cam=location.camera(s,'E    /    The ring')
    else:
        cam.animation_data_clear()
        cam.data.animation_data_clear()
    c=cam.data
    c.dof.use_dof=True;c.dof.aperture_fstop=8.0;c.dof.aperture_blades=9
    c.dof.aperture_ratio=1.125;c.dof.aperture_rotation=.14
    # A small forward drift keeps the two foreground lamp standards moving against the roofs.
    for i in range(836,1096):
        t=(i-841)/30.;u=t/8.3
        def smooth(x):
            y=min(1,max(0,x))
            return y*y*(3.-2.*y)
        def ease(k):
            return (1.-math.exp(-k*u))/(1.-math.exp(-k))
        walk=.39*u+.61*ease(1.39)
        # Carry traverse through the cut; gravity arrests the tilt over the far crown.
        x=1.181+.207*walk+.021*sin(.84*t)
        y=78.936+1.784*walk
        z=61.899+.709*walk+.013*sin(1.35*t-.61)
        yaw=1.517+.716*walk+.044*sin(1.084*t)
        pitch=11.256+13.57*ease(2.53)+1.209*u+.055*sin(.887*t+1.1)-.022*sin(.96*t+1.1)
        angle=.493*(1.-smooth(u))-.29*ease(1.52)+.049*sin(t*1.463)
        focal=25.36
        if version in ('rise','underpass'):
            x=1.705+.092*walk+.028*sin(.84*t)
            y=79.863+1.162*walk
            z=61.832+.537*walk+.014*sin(1.22*t-.69)
            focal=24.69
            yaw=1.751+.61*walk+.047*sin(1.084*t)
            pitch=6.932+17.93*ease(2.67)+1.309*u+.056*sin(.887*t+1.1)-.022*sin(.96*t+1.1)
            if version=='underpass':
                x=1.504+.317*walk+.028*sin(.84*t)
                y=80.871+.868*walk
                focal=23.946
                pitch=2.48+22.57*ease(3.27)+1.415*u+.034*sin(.887*t+1.1)
                angle=-.451*(1.-smooth(u))+.31*ease(1.52)+.049*sin(t*1.463)
        if version=='south':
            x=1.178+.104*walk+.024*sin(.82*t)
            y=80.401+.944*walk
            z=61.827+.561*walk+.015*sin(1.22*t-.69)
            focal=24.26
            yaw=1.516+.694*walk+.056*sin(1.084*t)
            # Reveal the stone and the bottom edge first. Arrive on the whole
            # circumference as the room tone thins.
            pitch=4.512+20.297*ease(3.07)+1.531*u+.071*sin(.887*t+1.1)
            angle=.421*(1.-smooth(u))-.203*ease(1.52)+.054*sin(t*1.463)
        location.aim(cam,(x,y,z),yaw,pitch,focal)
        cam.rotation_euler[1]=r(angle)
        for k in ['location','rotation_euler']:cam.keyframe_insert(data_path=k,frame=i)
        c.dof.focus_distance=21.+133.*smooth((t-.22)/3.1)
        c.keyframe_insert(data_path='dof.focus_distance',frame=i)
    return cam
def build(s,a):
    location.simplify(s)
    s.name='02     /     Incursion   ·   From the bridge'
    s.frame_start=841;s.frame_end=1089;s.frame_step=1
    s.compositing_node_group=None
    for c in s.collection.children:
        if c.name in ('14','15','16','10'):
            c.hide_render=True;c.hide_viewport=True
        elif c.name in ('05','06','12'):
            c.hide_render=False;c.hide_viewport=False
    # Keep No. 6 in front of the railway formation. Exclude only the separate
    # uphill wing for the original sightline to the high street in both shots.
    front=d.collections['6 · Cockburn Street']
    front.hide_render=front.hide_viewport=False
    uphill=d.collections['Warriston’s Close · north wing']
    uphill.hide_render=uphill.hide_viewport=True
    for ob in list(s.objects):
        if ob.type=='LIGHT' and ob.data.type=='SUN':ob.hide_render=True;ob.hide_viewport=True
    for c in ['Sleepers','Cast iron','Lattices','Permanent way','Ballast','Brambles','Ivy','Retaining walls.001',
        'Platforms 8 and 9','Theatre under the bridge','Platform level','Platform colonnade','7 steel spans']:
        coll=d.collections.get(c)
        if coll:coll.hide_render=True;coll.hide_viewport=True
    exterior.ignite(d.materials)
    exterior.sun(s,False,.725)
    exterior.north(s,False)
    exterior.haar(s)
    practical.photographic(s)
    kind=a.city or 'silver'
    firmament.build(s,False,kind.rstrip('!'),preview=kind.endswith('!'))
    cam=camera(s,version=a.stamp or 'south')
    s.frame_set(841)
    s.camera=cam
    s.timeline_markers.new('E   /   The Iron Ring',frame=841).camera=cam
    bpy.context.view_layer.update()
def populate(s):
    import firth
    if not any(c.name.startswith('17    /    A turn') for c in s.collection.children):firth.build(s)
def main():
    a=first_unit.parse()
    if a.build:build(s,a)
    elif a.stamp:camera(s,s.camera,a.stamp)
    if a.build or a.stamp:populate(s)
    first_unit.optics(s,a)
    if a.save:first_unit.write(s,a.save,a.pack)
    first_unit.render(s,a)
if __name__=='__main__':main()
