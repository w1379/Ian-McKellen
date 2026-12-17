"""City / orbit two-scale photography. Store the actual sensor and guest-to-street matrices."""
import bpy,numpy as np,sys,json,math
from pathlib import Path
F=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(F/'src'),str(F.parent/'src')]
import first_unit
s=bpy.context.scene
def record(s,tag):
    records={}
    for i in range(840,1092):
        s.frame_set(i)
        c=s.camera
        records[i]={'m':np.array(c.matrix_world).tolist(),'f':c.data.lens,'cam':c.name}
        from passage import CUT
        if CUT-3<=i<=CUT+2:
            other=[o for o in s.objects if o.type=='CAMERA' and o!=c and o.name[:2] in ('E1','E2')]
            if other:
                o=other[-1];records[i]['also']={'m':np.array(o.matrix_world).tolist(),'f':o.data.lens,'cam':o.name}
    folder=F/'work'/'captive'
    folder.mkdir(exist_ok=True,parents=True)
    (folder/('camera_'+tag+'.json')).write_text(json.dumps(records),'utf8')
def transparency(s):
    s.render.image_settings.file_format='OPEN_EXR'
    s.render.image_settings.color_mode='RGBA'
    s.render.image_settings.color_depth='16'
    s.render.image_settings.exr_codec='PIZ'
    s.render.film_transparent=True
def mist_pass(s):
    # Derive integrated transmittance at the ray-sampled geometry and
    # the top of the sea fret. Avoid sampling the sky alpha as a volume.
    obj=bpy.data.objects.get('Low layer    /    83 m')
    if obj:obj.hide_render=True;obj.hide_viewport=True
    s.world.mist_settings.start=0.
    s.world.mist_settings.depth=462.
    s.world.mist_settings.falloff='LINEAR'
    s.view_layers[0].use_pass_mist=True
    s.render.image_settings.media_type='MULTI_LAYER_IMAGE'
    s.render.image_settings.exr_codec='PIZ'
    s.render.image_settings.color_depth='16'
def main():
    a=first_unit.parse()
    if a.build or (a.stamp and a.stamp!='crossing'):
        import second_unit
    if a.build:second_unit.build(s,a)
    elif a.stamp and a.stamp!='crossing':second_unit.camera(s,s.camera,a.stamp)
    if a.stamp=='crossing':
        import passage
        passage.camera(s)
    # Complete sets already carry the flock and the long camera.
    # Reopening them on a render node needs no head construction modules.
    if not any(c.name.startswith('17    /    A turn') for c in s.collection.children):
        import second_unit
        second_unit.populate(s)
    first_unit.optics(s,a)
    transparency(s)
    if a.mist:mist_pass(s)
    record(s,a.name)
    s.frame_set(841)
    if a.save:first_unit.write(s,a.save,a.pack)
    first_unit.render(s,a)
if __name__=='__main__':main()
