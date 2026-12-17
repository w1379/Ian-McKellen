"""Photograph the actual Devourer 01 set, in its own space.
The 3D meshes, rigging, shadow, cable network, Earth and atmosphere are
left in the artist's camera-negative scene, not redrawn or remeshed.
"""
from pathlib import Path
from math import radians,atan2,sin,cos,degrees
from mathutils import Vector,Quaternion,Matrix
import sys,os,bpy,numpy as np,json,time,argparse
F=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(F/'src'))
import location
D=bpy.data
OUT=F/'work'/'captive'
def log(*v):print(*v,flush=True)
def parse():
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='Original')
    p.add_argument('--width',type=int,default=1736)
    p.add_argument('--height',type=int,default=1296)
    p.add_argument('--samples',type=int,default=21)
    p.add_argument('--threshold',type=float,default=.011)
    p.add_argument('--poses',type=int,nargs='+',default=[0,1,2,3,4,5])
    p.add_argument('--save',default='')
    p.add_argument('--shoot',action='store_true')
    p.add_argument('--camera',default='Air01')
    p.add_argument('--version',default='West')
    p.add_argument('--light',default='')
    p.add_argument('--animate',action='store_true')
    p.add_argument('--blur',action='store_true')
    p.add_argument('--skip',action='store_true')
    p.add_argument('--frames',nargs='*',type=int,default=[])
    p.add_argument('--span',nargs=3,type=int)
    p.add_argument('--reopen',action='store_true')
    return p.parse_args(sys.argv[sys.argv.index('--')+1:])
def occupy():
    s=D.scenes['01  |  Photographs']
    bpy.context.window.scene=s
    log('SCENE',s.name,s.frame_current,'CAM',s.camera.name,len(s.objects))
    orig=D.objects['01  |  The Captive Earth']
    log('CAMERA 01',orig.data.lens,orig.data.sensor_width,orig.location,orig.rotation_quaternion)
    log('OCIO',s.view_settings.exposure,s.view_settings.view_transform,s.view_settings.look,
        'transmission',s.cycles.transmission_bounces,'transparent',s.cycles.transparent_max_bounces)
    for c in s.collection.children:log('SET',c.name,len(c.all_objects),c.hide_render)
    for ob in s.objects:
        if ob.type=='LIGHT' and not ob.hide_render:log('LIGHT',ob.name,ob.data.type,ob.data.energy)
    cam=D.objects.new('Incursion    /    Sky optical axis',orig.data.copy())
    s.collection.objects.link(cam)
    for m in list(s.timeline_markers):s.timeline_markers.remove(m)
    cam.rotation_mode='QUATERNION'
    cam.data.dof.use_dof=False
    cam.data.clip_end=20000.
    cam.data.sensor_width=36.
    cam.data.sensor_fit='HORIZONTAL'
    s.camera=cam
    return s,cam
def prepare(s,a):
    trans=s.cycles.transmission_bounces;tr=s.cycles.transparent_max_bounces
    location.optics(s)
    if s.world and hasattr(s.world,'cycles'):
        s.world.cycles.sampling_method='MANUAL'
        s.world.cycles.sample_map_resolution=512
    s.render.film_transparent=True
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_mode='RGBA'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.exr_codec='PIZ'
    s.render.resolution_x=a.width;s.render.resolution_y=a.height
    s.cycles.samples=a.samples
    s.cycles.use_animated_seed=False
    s.cycles.use_adaptive_sampling=True
    s.cycles.adaptive_min_samples=min(24,a.samples)
    s.cycles.adaptive_threshold=a.threshold
    s.cycles.transmission_bounces=max(trans,4)
    s.cycles.transparent_max_bounces=max(tr,16)
    s.cycles.sample_clamp_direct=84.
    s.cycles.sample_clamp_indirect=9.
    # Several million small emitters are spread across the ring. The sun
    # carries the key; mesh area sampling preserves the original lights.
    s.cycles.use_light_tree=False
    s.compositing_node_group=None
def orientation(az,el,bank):
    yaw=radians(az);pitch=radians(el)
    source=Vector((cos(pitch)*sin(yaw),-cos(pitch)*cos(yaw),sin(pitch)))
    q=(-source).to_track_quat('-Z','Y')@Quaternion((0,0,1),radians(bank))
    return source,q

tests=[
    # Bearing, elevation, bank, distance (Mm), sensor divided by lens.
    (10.366,37.074,-14,104.48,.598),
    (10.366,27.4,-9.5,93.,.652),
    (10.366,21.28,-13.,87.,.712),
    (12.3,17.1,-8.1,79.,.793),
    (17.88,29.5,-11.7,61.,1.105),
    (11.8,24.,-4.,54.,1.29),
    (11.,38.,-17.,119.,.511),
    (17.,42.,-8.61,116.,.535),
    (-8.,32.,-16.3,111.,.563),
    (25.,29.,16.,114.,.546),
    (7., 47.,-22.,119.,.522),
]
def test(s,cam,a):
    OUT.mkdir(parents=True,exist_ok=True)
    for index in a.poses:
        az,el,roll,distance,scale=tests[index]
        out=OUT/(a.name+str(index).zfill(2)+'.exr')
        source,q=orientation(az,el,roll)
        cam.location=distance*source
        cam.rotation_quaternion=q
        cam.data.lens=36./scale
        s.render.filepath=str(out)
        log('BLOCK',index,list(cam.location),list(cam.rotation_quaternion),scale)
        t=time.monotonic()
        bpy.ops.render.render(write_still=True)
        log('REC',index,time.monotonic()-t)
def axes(az,el):
    a=radians(az);b=radians(el)
    return Matrix(((cos(a),-sin(a),0.),(-sin(a)*sin(b),-cos(a)*sin(b),cos(b)),
                   (-sin(a)*cos(b),-cos(a)*cos(b),-sin(b))))
def path(version,t):
    # The near wall of the approaching ring moves faster
    # across our field of view than the far factories and the Earth's limb.
    u=t/8.3
    if version=='Forth':
        # At first the planet is picked up as the brightest thing under the
        # high cloud. As it approaches, optical expansion overtakes the tilt.
        return (14.367-4.126*u,38.216+.943*u,-15.81-1.086*u,
                139.84-12.52*u-4.725*u*u,1.699-.792*u,26.391+.573*u)
    if version=='West':
        return (16.36-4.52*u,23.86+.658*u,-5.114-1.365*u,55.76-3.613*u,
                2.413-.561*u,29.468+.281*u)
    if version=='Basin':
        return (14.96-4.89*u,28.58+.728*u,-7.14-1.571*u,58.804-3.318*u,
                2.421-.212*u,28.875+.354*u)
    if version=='North':
        return (15.613-5.23*u,30.78+.95*u,-11.32-2.405*u,59.987-3.365*u,
                2.787-.291*u,27.814+.38*u)
    if version=='Skerry':
        return (15.54-5.18*u,30.23+.784*u,-10.658-1.437*u,58.97-3.667*u,
                2.136-.513*u,27.821+.256*u)
    if version=='Wick':
        return (16.051-5.751*u,27.33+.814*u,-10.318-2.512*u,51.48-3.15*u,
                3.124-.393*u,26.413+.314*u)
    if version=='Amber':
        return (7.42+4.42*u,26.36-1.176*u,-6.473-.237*u,57.06-4.131*u,
                1.631+.337*u,29.368+.117*u)
    if version=='Threshold':
        return (14.975-4.334*u,22.385+1.648*u,-7.311+1.87*u,51.781-3.151*u,
                1.456+.096*u,29.025+.523*u)
    raise ValueError(version)
def match(s,cam,a):
    film=json.loads((OUT/('camera_'+a.camera+'.json')).read_text('utf8'))
    cam.data.dof.use_dof=False
    cam.data.animation_data_clear();cam.animation_data_clear()
    rows=[];banks={}
    def bank(key,i):
        if key in banks:return banks[key]
        c=cam if len(banks)==0 else D.objects.new('Incursion    /    The long glass',cam.data.copy())
        if c!=cam:
            s.collection.objects.link(c)
            c.data.animation_data_clear()
            c.rotation_mode='QUATERNION'
        s.timeline_markers.new(key,frame=max(841,i)).camera=c
        banks[key]=[c,None]
        return banks[key]
    for key,record in film.items():
        i=int(key); t=(i-841.)/30.
        bearing,latitude,bank_angle,distance,az,el=path(a.version,t)
        direction,axis=orientation(bearing,latitude,bank_angle)
        cm=axis.to_matrix()@axes(az,el)
        row=[i,bearing,latitude,bank_angle,distance,az,el]
        for order,item in enumerate([record,record.get('also')]):
            if not item:continue
            name=item.get('cam','E   /   The ring')
            c,old=bank(name,i)
            base=Matrix(item['m'])
            # Both units use the same gate. A one-metre crane move is one
            # millionth of an orbital unit and must not tow the Earth along.
            c.location=distance*direction+cm@(base.translation-Vector((1.5,78.,61.836)))*1.e-6
            att=(cm@base.to_3x3()).to_quaternion()
            if old is not None:att.make_compatible(old)
            banks[name][1]=att
            c.rotation_quaternion=att
            c.data.lens=item['f']
            c.keyframe_insert(data_path='location',frame=i)
            c.keyframe_insert(data_path='rotation_quaternion',frame=i)
            c.data.keyframe_insert(data_path='lens',frame=i)
            if order==0:row.extend([*c.location,*att,c.data.lens])
        rows.append(row)
    # Overlapping handles on both cameras ensure a real shutter at a cut.
    for k in s.timeline_markers:
        for i,rec in film.items():
            if rec.get('cam')==k.name:
                k.frame=max(841,int(i))
                break
    s.name='03     /     The captive Earth'
    s.frame_start=841;s.frame_end=1089;s.frame_step=1
    s.frame_set(841)
    (OUT/('trajectory_'+a.name+'.json')).write_text(json.dumps(rows),'utf8')
def shoot(s,cam,a):
    folder=F/'work'/'screen'/a.name;folder.mkdir(parents=True,exist_ok=True)
    r=s.render
    r.use_overwrite=not a.skip
    r.use_motion_blur=a.blur
    r.motion_blur_shutter=.463
    r.filepath='//Frames/Sky_'
    if a.save:
        for k in list(D.scenes):
            if k!=s:D.scenes.remove(k)
        bpy.context.preferences.filepaths.save_version=0
        s.frame_set(841)
        bpy.ops.file.pack_all()
        target=F/a.save;target.parent.mkdir(parents=True,exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(target),check_existing=False,compress=True)
        log('PACK',target,target.stat().st_size)
    mark=[time.monotonic()]
    def record(scene,*_):
        log('FRAME',scene.frame_current,'TIME',round(time.monotonic()-mark[0],3),time.strftime('%H:%M:%S'))
        mark[0]=time.monotonic()
    bpy.app.handlers.render_write.append(record)
    if a.animate:
        s.frame_start,s.frame_end,s.frame_step=a.span
        r.filepath=str(folder/'f####')
        s.frame_set(s.frame_start)
        bpy.ops.render.render(animation=True)
    else:
        for i in a.frames:
            s.frame_set(i)
            r.filepath=str(folder/('f%04d.exr'%i))
            if not a.skip or not Path(r.filepath).is_file():bpy.ops.render.render(write_still=True)
    bpy.app.handlers.render_write.remove(record)
def main():
    a=parse()
    if a.reopen:
        s=bpy.context.scene;cam=s.camera
    else:s,cam=occupy()
    prepare(s,a)
    if not a.reopen and a.light:
        import transit
        transit.preset(s,a.light)
    if not a.shoot:return test(s,cam,a)
    if not a.reopen:match(s,cam,a)
    shoot(s,cam,a)
if __name__=='__main__':main()
