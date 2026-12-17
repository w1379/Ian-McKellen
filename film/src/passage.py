"""Two related sightings. Waverley Bridge and its continuation into Market St."""
import bpy,math
from math import sin,cos,radians as R
import location
CUT=975
def wide(t):
    u=t/((CUT-841)/30)
    # Inherit the tilt from the last look. Bring it to rest before the cut.
    ease=1.-(1.-min(1.,u))**2.35
    wind=.72*u+.28*ease
    x=2.293-.351*wind+.016*sin(1.124*t)
    y=95.66+1.417*wind
    z=61.776+.235*wind+.013*sin(t*1.71)
    yaw=-2.71-1.91*ease-.18*u+.045*sin(t*1.71)
    pitch=1.371+17.79*ease+1.022*wind+.073*sin(1.52*t)
    roll=.414*(1.-ease)-.243*wind+.033*cos(t*1.7)
    return (x,y,z),yaw,pitch,roll,22.7
def scope(t):
    u=t/((1090-CUT)/30.)
    x=-1.794+.526*u+.011*sin(t*1.131)
    y=163.551+1.137*u
    z=61.815+.286*u+.013*sin(t*1.492-.24)
    yaw=-.221+.828*u-.048*sin(1.091*t+.053)
    pitch=26.944+1.167*u+.057*sin(.966*t+.471)
    roll=-.192+.24*u-.036*cos(t*1.573)
    return (x,y,z),yaw,pitch,roll,56.1
def camera(s):
    for m in list(s.timeline_markers):s.timeline_markers.remove(m)
    for label,first,last,fn,fstop in [('E1    /    From the station',841,CUT-1,wide,7.36),
                                      ('E2    /    The second Atlantic',CUT,1089,scope,5.135)]:
        cam=location.camera(s,label)
        c=cam.data
        c.dof.use_dof=True;c.dof.aperture_fstop=fstop
        c.dof.aperture_blades=9;c.dof.aperture_ratio=1.125;c.dof.aperture_rotation=.14
        c.dof.focus_distance=178.
        for i in range(first-4,last+5):
            t=(i-first)/30.
            pos,yaw,pitch,roll,lens=fn(t)
            location.aim(cam,pos,yaw,pitch,lens)
            cam.rotation_euler[1]=R(roll)
            for k in ['location','rotation_euler']:cam.keyframe_insert(data_path=k,frame=i)
            if first==841:
                c.dof.focus_distance=24.+148.*min(1.,max(0.,t/2.91))**1.47
                c.keyframe_insert(data_path='dof.focus_distance',frame=i)
        s.timeline_markers.new(label,frame=first).camera=cam
        if first==841:s.camera=cam
    s.frame_set(842);s.frame_set(841)
    return s.camera
