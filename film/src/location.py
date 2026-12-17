"""Edinburgh unit. 1 unit == 1 metre. East of the bridge is negative X."""
from pathlib import Path
import argparse,sys,math,time,bpy
from mathutils import Vector
from math import radians as deg,sin,cos
ROOT=Path(__file__).resolve().parents[1]
s=bpy.context.scene
def optics(scn,backend='OPTIX',card_id=None):
    pref=bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type=backend
    pref.refresh_devices()
    for v in pref.devices:v.use=v.type==backend and (card_id is None or card_id==v.id)
    assert any(v.use for v in pref.devices)
    scn.render.engine='CYCLES';scn.cycles.device='GPU'
    scn.cycles.use_denoising=True
    scn.cycles.adaptive_threshold=.014
    scn.cycles.denoising_prefilter='ACCURATE'
    scn.cycles.use_denoising=True
    scn.cycles.max_bounces=5
    scn.cycles.diffuse_bounces=2
    scn.cycles.glossy_bounces=3
    scn.cycles.transmission_bounces=4
    scn.cycles.sample_clamp_indirect=5
    r=scn.render
    r.use_persistent_data=True
    r.fps=30;r.fps_base=1
    r.use_sequencer=False;r.use_compositing=False
    r.use_motion_blur=False
    r.resolution_percentage=100
    r.use_border=False;r.use_crop_to_border=False
    r.image_settings.media_type='IMAGE'
def facing(yaw,pitch):
    a=deg(yaw);b=deg(pitch)
    return Vector((sin(a)*cos(b),cos(a)*cos(b),sin(b)))
def camera(scn,name="Ascension"):
    d=bpy.data.cameras.new(name)
    c=bpy.data.objects.new(name,d)
    scn.collection.objects.link(c)
    scn.camera=c
    c.data.clip_end=1200
    c.data.clip_start=.025
    c.data.sensor_fit='HORIZONTAL';c.data.sensor_width=36
    c.data.dof.use_dof=False
    return c
def aim(c,xyz,yaw,pitch,lens):
    c.rotation_euler=(deg(90+pitch),0,-deg(yaw))
    c.location=xyz;c.data.lens=lens;c.data.shift_x=0;c.data.shift_y=0
def simplify(scn,scout=False):
    for c in list(bpy.data.scenes):
        if c!=scn:bpy.data.scenes.remove(c)
    scn.name='THE CROSSING     /     Old Town'
    for o in list(scn.timeline_markers):scn.timeline_markers.remove(o)
    for c in scn.collection.children:
        if c.name in ['14','00'] or scout and c.name in ['10','12','16','05']:
            c.hide_render=True;c.hide_viewport=True
    bpy.context.view_layer.update()
def skycam(scn):
    cam=camera(scn,'Skyline   /   ground glass')
    choices=[
    (-6.9,126,61.44,3,30,22),
    (-6.9,135,61.44,6,34,19),
    (8.5,130,61.50,0,31,21),
    (7.3,146,61.54,-5,36,18),
    (-6.9,155,61.60,8,39,16),
    (-5.9,168,61.83,11,44,16),
    (-3.0,115,61.5,4,29,24),
    (-4,99,61.65,3,27,24),
    (1.5,78,61.89,2,24,27),
    (-2,54,62.94,4,23,30),
    (-32,189,61.02,-5,40,15),
    (13,174,63,-19,52,15),
    (-7.2,128,61.45,159,5,32),
    (8.8,139,61.52,192,5,32),
    (-8,130,61.53,-165,4,38),
    (8.4,146,61.6,-148,6,38),
    ]
    return cam,choices
def execute():
    p=argparse.ArgumentParser()
    p.add_argument('--w',type=int,default=800)
    p.add_argument('--spp',type=int,default=6)
    p.add_argument('--choices',type=int,nargs='+',default=[])
    p.add_argument('--name',default='scout')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    optics(s);simplify(s,False)
    cam,choices=skycam(s)
    s.render.resolution_x=a.w;s.render.resolution_y=2*round(a.w*67/320)
    s.cycles.samples=a.spp
    s.cycles.adaptive_min_samples=2
    s.render.image_settings.file_format='PNG';s.render.image_settings.color_depth='8';s.render.image_settings.color_mode='RGB'
    folder=ROOT/'work'/'town'/a.name
    folder.mkdir(parents=True,exist_ok=True)
    for i in a.choices or range(len(choices)):
        x,y,z,yaw,pitch,lens=choices[i]
        aim(cam,(x,y,z),yaw,pitch,lens)
        start=time.monotonic()
        s.render.filepath=str(folder/('%02d.png'%i))
        bpy.ops.render.render(write_still=True)
        print('SCOUT',i,choices[i],time.monotonic()-start,flush=True)
if __name__=='__main__':execute()
