"""Blender evaluation on the native head in actor space. Includes wet seams."""
import bpy,json,argparse,sys,os,time
from pathlib import Path
import numpy as np
F=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(F/'src'),str(F.parent/'src')]
import staging,vermilion,dentition_check as dc
p=argparse.ArgumentParser()
p.add_argument('--name',default='S')
p.add_argument('--frames',type=int,nargs='*')
p.add_argument('--sd',type=int,default=1)
p.add_argument('--deep',action='store_true')
p.add_argument('--off',action='store_true')
a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
s=bpy.context.scene
d=bpy.data.objects
s.frame_start=1;s.frame_end=1431
s.frame_set(1)
staging.controls.set_pose('rest',extra={})
vermilion.install()
staging.face(staging.channels())
head,up,down=[d[n] for n in ['Ian   |   face','Maxilla  |  rest','Mandible  |  hinge']]
for obj in s.objects:
    if obj.type=='CURVES':obj.hide_viewport=True
    if obj==head or obj.get('oral_part') in ('vestibule','recess'):
        for mod in obj.modifiers:
            if mod.type=='SUBSURF':mod.levels=a.sd
k=head.data.shape_keys.key_blocks['Cover']
k.mute=a.off
out={}
for i in a.frames:
    start=time.monotonic()
    s.frame_set(i)
    metrics=dc.inspect(head,up,down,deep=a.deep)
    metrics['cover']=float(k.value)
    metrics['seal']=float(head.data.shape_keys.key_blocks['Seal'].value)
    metrics['jaw']=float(head.data.shape_keys.key_blocks['JawOpen'].value)
    metrics['f']=float(head.data.shape_keys.key_blocks['Labiodental'].value)
    out[i]=metrics
    print('Check',i,'Gap',round(metrics['lip_mid_mm'],3),'F',round(metrics['f'],3),metrics.get('contacts'),metrics.get('warnings'),metrics.get('seam_max_mm'),round(time.monotonic()-start,2),flush=True)
(F/'work'/'acting'/(a.name+'.json')).write_text(json.dumps(out,indent=1),'utf8')
