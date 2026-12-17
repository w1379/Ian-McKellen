"""First unit build and quick dailies. Launch through Blender with the q03 file as input."""
from pathlib import Path
import os,sys,argparse,json,math,time
from datetime import datetime,timezone
import bpy
F=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(F/'src'),str(F.parent/'src')]
import location
from editlist import W
s=bpy.context.scene
d=bpy.data
def parse():
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='A01')
    p.add_argument('--build',action='store_true')
    p.add_argument('--city',default='')
    p.add_argument('--no-fuzz',action='store_true')
    p.add_argument('--mist',action='store_true')
    p.add_argument('--save',default='')
    p.add_argument('--pack',action='store_true')
    p.add_argument('--profile',choices=['fast','daily','look','final'],default='look')
    p.add_argument('--width',type=int,default=0)
    p.add_argument('--samples',type=int,default=0)
    p.add_argument('--threshold',type=float,default=0.)
    p.add_argument('--sub',type=int,default=-1)
    p.add_argument('--format',choices=['PNG','TIFF','OPEN_EXR','JPEG'],default='')
    p.add_argument('--frames',nargs='*',type=int,default=[])
    p.add_argument('--span',nargs=3,type=int,metavar=['START','END','STEP'])
    p.add_argument('--skip',action='store_true')
    p.add_argument('--no-blur',action='store_true')
    p.add_argument('--shutter',type=float,default=.463)
    p.add_argument('--animate',action='store_true')
    p.add_argument('--no-denoise',action='store_true')
    p.add_argument('--stamp',default='')
    return p.parse_args(sys.argv[sys.argv.index('--')+1:])
def optics(s,a):
    location.optics(s)
    width,spp,adaptive,base,sd,mb,fmt={
     'fast':(560,4,.09,2,0,False,'JPEG'),
     'daily':(800,12,.041,4,0,False,'PNG'),
     'look':(1280,28,.019,7,1,False,'PNG'),
     'final':(W,104,.010,10,2,True,'OPEN_EXR')}[a.profile]
    width=a.width or width
    spp=a.samples or spp
    sd=a.sub if a.sub>=0 else sd
    fmt=a.format or fmt
    r=s.render;c=s.cycles
    r.resolution_x=width;r.resolution_y=round(width*67/160)
    r.use_motion_blur=mb and not a.no_blur
    r.motion_blur_shutter=a.shutter
    r.use_overwrite=not a.skip;r.use_placeholder=False
    c.use_adaptive_sampling=True
    c.adaptive_threshold=a.threshold or adaptive
    c.adaptive_min_samples=min(spp,base)
    c.use_animated_seed=False
    c.sample_clamp_direct=18.
    c.samples=spp
    c.use_denoising=not a.no_denoise
    if hasattr(c,'denoising_use_gpu'):c.denoising_use_gpu=True
    if a.profile=='fast':
        c.max_bounces=3;c.diffuse_bounces=1;c.glossy_bounces=2;c.transmission_bounces=3
        c.sample_clamp_direct=10.
        r.use_simplify=True
        r.simplify_subdivision_render=1
        if hasattr(c,'texture_limit_render'):c.texture_limit_render='2048'
    else:
        r.use_simplify=False
    r.image_settings.file_format=fmt
    r.image_settings.color_mode='RGB'
    r.image_settings.color_depth='8' if fmt in ('JPEG','PNG') else '16'
    if fmt=='OPEN_EXR':r.image_settings.exr_codec='PIZ'
    if fmt=='JPEG':r.image_settings.quality=96
    if fmt=='PNG':r.image_settings.compression=6
    face=d.objects.get('Ian   |   face')
    if face:
        face.modifiers['Limit surface'].render_levels=sd
        for o in list(s.objects):
            if o.get('oral_part') in ('vestibule','recess'):
                for mod in o.modifiers:
                    if mod.type=='SUBSURF' and mod.name.startswith('Smooth wet'):mod.render_levels=sd
def tune(s,a):
    if a.profile in ('fast','daily'):
        f=d.objects.get('Ian   |   face')
        if f and a.profile=='fast':
            for m in f.modifiers:
                if m.type=='DISPLACE':m.show_render=False
        for o in s.objects:
            if o.type=='CURVES' and (o.name.startswith('30  ·  Nap') or (a.profile=='fast' and 'Vellus' in o.name)):
                o.hide_render=True
def write(s,name,pack=False):
    if not name:return
    p=F/name
    p.parent.mkdir(parents=True,exist_ok=True)
    s.render.filepath='//Frames/Unit_'
    s.frame_set(s.frame_start)
    if pack:bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(p),check_existing=False,compress=True)
    print('WRITE',name,p.stat().st_size,flush=True)
def render(s,a,folder=None):
    shots=list(a.frames)
    if a.span:
        start,end,stride=a.span
        shots.extend(list(range(start,end+1,stride)))
    if not shots:return
    folder=folder or F/'work'/'screen'/a.name
    folder.mkdir(parents=True,exist_ok=True)
    def record(scene,*args):
        i=scene.frame_current
        print('FRAME',i,'CAM',scene.camera.name,'TIME',round(time.monotonic()-start[0],3),
              'UTC',datetime.now(timezone.utc).isoformat(),flush=True)
        start[0]=time.monotonic()
    start=[time.monotonic()]
    bpy.app.handlers.render_write.append(record)
    print('RENDER',folder,shots[:8],len(shots),flush=True)
    s.render.filepath=str(folder/'f####')
    if a.animate:
        assert a.span and len(a.frames)==0
        s.frame_start,s.frame_end,s.frame_step=a.span
        s.frame_set(s.frame_start)
        bpy.ops.render.render(animation=True)
    else:
        for i in shots:
            path=folder/('f%04d'%i+s.render.file_extension)
            if a.skip and path.is_file() and path.stat().st_size>0:continue
            s.frame_set(i)
            s.render.filepath=str(path)
            bpy.ops.render.render(write_still=True)
    bpy.app.handlers.render_write.remove(record)
def build(s,a):
    import staging,practical
    score=staging.channels()
    unit=staging.init(score,not a.no_fuzz,damp=True)
    practical.photographic(s)
    if a.city:
        import exterior
        exterior.attach(s,score,unit,a.city)
    else:practical.proxy(s)
    practical.expose(s,unit,score)
    s.frame_set(2);s.frame_set(1)
def main():
    a=parse()
    if a.build:build(s,a)
    optics(s,a)
    if a.save:write(s,a.save,a.pack)
    tune(s,a)
    render(s,a)
if __name__=='__main__':main()
