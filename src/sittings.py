"""Render individual, independent pose checks from an already saved scene."""
from pathlib import Path
import sys,bpy,argparse,math,os
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
import studio as st
import poses
import controls
def set_lights(mode):
    stage=next(c for c in bpy.data.collections if c.name.endswith('|  Light'))
    for o in list(stage.objects):bpy.data.objects.remove(o,do_unlink=True)
    st.lamps(stage,mode)
def cam(k):
    o=bpy.data.objects.get(k)
    if o and o.type=='CAMERA':return o
    c=next(c for c in bpy.data.collections if c.name.endswith('|  Camera'))
    return st.camera(k,c)
def report(k):
    h=bpy.data.objects['Ian   |   face']
    t=h.data.shape_keys.key_blocks
    exp=poses.resolve(poses.poses[k])
    err=max(abs(v-t[n].value) for n,v in exp.items())
    bad=[]
    for id in list(bpy.data.objects)+list(bpy.data.shape_keys)+list(bpy.data.node_groups):
        if id.animation_data:
            for fc in id.animation_data.drivers:
                if not fc.driver.is_valid or not fc.driver.is_simple_expression and fc.driver.type=='SCRIPTED':
                    bad.append((id.name,fc.data_path))
    print('Check',k,'key error',err,'invalid or non-simple',bad[:6],flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--poses',nargs='+',default=list(poses.poses))
    p.add_argument('--views',nargs='+',default=['face'])
    p.add_argument('--w',type=int,default=720)
    p.add_argument('--samples',type=int,default=16)
    p.add_argument('--out',default='check')
    p.add_argument('--light',default='')
    p.add_argument('--save',default='')
    p.add_argument('--adjust',default='')
    p.add_argument('--dry',action='store_true')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    st.gpu()
    if a.light:set_lights(a.light)
    st.SCN.cycles.samples=a.samples
    st.SCN.render.use_persistent_data=True
    print('SCENE',bpy.data.filepath,'packed',[(i.name,len(i.packed_files)) for i in bpy.data.images],flush=True)
    for m in a.poses:
        if a.adjust:
            adjust={k:float(v) for k,v in (pair.split('=') for pair in a.adjust.split(','))}
            controls.set_pose(m,extra=adjust)
        else:
            controls.set_pose(m)
            report(m)
        if a.dry: continue
        for n in a.views:
            path=st.ROOT/'review'/f'{a.out}_{m}_{n}.png'
            c=cam(n)
            if a.light:
                import cinematography as film
                c.data.dof.use_dof=False
                film.dress(c,a.light,n)
            st.render(c,n,a.w,path)
    if a.save:
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(st.ROOT/a.save),compress=True)
if __name__=='__main__':main()
