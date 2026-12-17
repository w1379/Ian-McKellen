"""Independent packed scene readback. No scene changes are saved."""
from pathlib import Path
import sys,bpy,math,json,argparse
F=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(F/'src'))
from editlist import W,H,FPS
s=bpy.context.scene;d=bpy.data
def street_sightlines(frame,cam):
    """Read back the actual front of the set, also catching disabled parents."""
    from mathutils import Vector
    rays={841:[(1310,459,'Six  ·'),(1347,480,'Six  ·'),(1228,465,'Warriston’s Close · 98')],
          975:[(1330,795,None)],1089:[(1270,864,None)]}
    hits=[]
    dg=bpy.context.evaluated_depsgraph_get()
    for x,y,expected in rays.get(frame,[]):
        direction=cam.matrix_world.to_3x3()@Vector((x-W/2,H/2-y,-cam.data.lens*W/cam.data.sensor_width)).normalized()
        hit,_,_,_,obj,_=s.ray_cast(dg,cam.matrix_world.translation,direction,distance=cam.data.clip_end)
        name=obj.name if hit else None
        if (hit if expected is None else not hit or not name.startswith(expected)):
            raise RuntimeError(('Waverley sightline',frame,x,y,expected,name))
        if hit and obj.hide_render:raise RuntimeError(('Hidden facade',name))
        hits.append((x,y,name))
    return hits
def read(frames):
    miss=[];outside=[];packed=0
    for item in list(d.libraries)+list(d.sounds)+list(d.images)+list(d.movieclips)+list(d.fonts)+list(d.volumes):
        if isinstance(item,bpy.types.Image) and item.source in {'VIEWER','GENERATED'}:continue
        if getattr(item,'packed_file',None):
            packed+=1
            continue
        path=getattr(item,'filepath','')
        if not path or path.startswith('<builtin>'):continue
        disk=Path(bpy.path.abspath(path))
        if not disk.exists():miss.append([type(item).__name__,item.name,item.users])
        else:outside.append([type(item).__name__,item.name,item.users])
    r=s.render
    data=dict(scene=s.name,sets=[k.name for k in d.scenes],objects=len(s.objects),meshes=len(d.meshes),
      textures=len(d.images),packed=packed,unstaged=outside,missing=miss,materials=len(d.materials),actions=len(d.actions),
      scripts=[t.name for t in d.texts if t.use_module],texts=[t.name for t in d.texts],
      markers=[(k.name,k.frame) for k in s.timeline_markers if k.camera],
      resolution=(r.resolution_x,r.resolution_y,r.resolution_percentage),fps=r.fps/r.fps_base,
      range=(s.frame_start,s.frame_end),motion=r.use_motion_blur,shutter=r.motion_blur_shutter,
      colour=(s.view_settings.view_transform,s.view_settings.look,s.view_settings.exposure),samples=s.cycles.samples,
      threshold=s.cycles.adaptive_threshold,shots={},drivers={})
    print('INVENTORY',json.dumps(data,ensure_ascii=False)[:1680],flush=True)
    roots=[]
    for pool in [d.objects,d.meshes,d.cameras,d.curves,d.materials,d.lights,d.shape_keys,d.node_groups,d.worlds]:
        for db in pool:
            for item in [db,getattr(db,'node_tree',None)]:
                if item and item.animation_data and item.animation_data.drivers:roots.append(item)
    for i in frames:
        s.frame_set(i)
        bpy.context.view_layer.update()
        assert s.camera
        m=s.camera.matrix_world
        assert all(math.isfinite(q)for p in m for q in p)
        data['shots'][i]=dict(camera=s.camera.name,lens=round(s.camera.data.lens,3),location=list(m.translation))
        if Path(d.filepath).name=='02_Waverley.blend' and i in (841,975,1089):
            for col in ('05','06','12','6 · Cockburn Street'):
                if d.collections[col].hide_render:raise RuntimeError(('Hidden on Waverley',col))
            data['shots'][i]['sightlines']=street_sightlines(i,s.camera)
        drivers=[(block.name,f.data_path,f.array_index)for block in roots for f in block.animation_data.drivers if not f.is_valid]
        data['drivers'][i]=len(drivers)
        print('CAM',i,s.camera.name,'bad drivers',len(drivers),drivers[:3],flush=True)
    return data
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',default=Path(d.filepath).stem)
    p.add_argument('--frames',nargs='+',type=int,default=[])
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    out=read(a.frames)
    folder=F/'work'/'qc'/'Sets';folder.mkdir(parents=True,exist_ok=True)
    (folder/(a.name+'.json')).write_text(json.dumps(out,ensure_ascii=False,indent=2),'utf8')
    if Path(d.filepath).name in {'01_Erik.blend','02_Waverley.blend','03_Orbit.blend'}:
        assert tuple(out['resolution'])==(W,H,100) and out['fps']==FPS and out['motion']
    if any(out['drivers'].values()) or out['missing'] or out['unstaged'] or out['scripts']:
        raise RuntimeError('Check set report')
    print('SET OK',flush=True)
