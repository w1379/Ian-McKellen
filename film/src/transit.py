"""Camera variations in the user's Captive Earth set. No replacement geo.
The globe's geography, cloud shells and all near-surface stations share one affine
transform. Tethers shorten progressively toward the winches on the inner wall.
"""
import bpy
from pathlib import Path
import numpy as np
from mathutils import Vector
def land(s,scale,rise,steel,day):
    data=bpy.data
    scene_earth=next(x for x in s.collection.children if x.name.startswith('EARTH |'))
    stations=next(x for x in s.collection.children if x.name.startswith('03 | Harvest'))
    root=data.objects['Earth | Geographic orientation']
    shift=Vector((0.,0.,rise))
    def bend(pts):
        p=pts.astype(float)
        w=np.clip((np.linalg.norm(p,axis=-1)-6.59)/(14.8-6.59),0.,1.)
        w=w+.24*(w*w*(3.-2.*w)-w)
        return p+(1.-w[...,None])*((scale-1.)*p+np.array(shift))
    root.scale*=scale
    root.location+=shift
    # Latitude and longitude remain registered to the city, faults and clouds.
    for obj in list(stations.all_objects):
        if obj.parent:continue
        if obj.type=='CURVE':
            for spline in obj.data.splines:
                if spline.type=='BEZIER':
                    for k in ['co','handle_left','handle_right']:
                        a=spline.bezier_points
                        x=np.empty((len(a),3),np.float32);a.foreach_get(k,x.ravel())
                        a.foreach_set(k,np.ascontiguousarray(bend(x),np.float32).ravel())
                else:
                    a=spline.points
                    x=np.empty((len(a),4),np.float32);a.foreach_get('co',x.ravel())
                    x[:,:3]=bend(x[:,:3])
                    a.foreach_set('co',x.ravel())
            obj.data.update_tag()
        elif obj.type=='EMPTY' and obj.animation_data:
            # The historical freighters follow the original paths at the time
            # of exposure. Resample the authored key coordinates in the new span.
            act=obj.animation_data.action
            if act is None:continue
            curves=act.layers[0].strips[0].channelbag(obj.animation_data.action_slot).fcurves
            loc=[a for a in curves if a.data_path=='location']
            if len(loc)==3:
                loc.sort(key=lambda c:c.array_index)
                times=sorted({k.co[0] for c in loc for k in c.keyframe_points})
                positions=bend(np.array([[c.evaluate(t) for c in loc] for t in times]))
                for i,c in enumerate(loc):
                    c.keyframe_points.clear()
                    c.keyframe_points.add(len(times))
                    c.keyframe_points.foreach_set('co',np.stack((times,positions[:,i]),axis=1).astype('f').ravel())
                    for k in c.keyframe_points:k.interpolation='LINEAR'
                    c.update()
        elif (obj.type=='MESH' and obj.name.startswith(('Terrestrial concessions','Satellite coastal'))) or obj.type=='EMPTY':
            obj.location=obj.location*scale+shift
            obj.scale*=scale
    sun=next(o for o in s.objects if o.type=='LIGHT' and o.data.type=='SUN' and not o.hide_render)
    energy=sun.data.energy
    # An oblique return on the facing hemisphere. The ship and its inhabited
    # terraces keep their own practical lights, in a penumbra.
    sun.data.energy=energy*steel
    key=sun.copy()
    key.data=sun.data.copy()
    key.data.energy=energy*(day-steel)
    key.name='Oblique sun   /   Africa'
    sun.users_collection[0].objects.link(key)
    key.light_linking.receiver_collection=scene_earth
    print('Latitude',scale,rise,steel,day,'receivers',len(scene_earth.all_objects),flush=True)
    bpy.context.view_layer.update()
def preset(s,name):
    # Diameter, out-of-plane displacement (Mm), key on metal, key on Earth
    choices={'Dawn':(1.42,.64,.278,1.46),'Umbra':(1.577,.79,.116,1.284),
             'Slate':(1.284,.213,.343,1.48),'Winter':(1.47,1.16,.179,1.28)}
    if name:land(s,*choices[name])
