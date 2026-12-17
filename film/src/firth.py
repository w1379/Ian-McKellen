"""A loose flight under the west end of the ring. All distances in metres.
Local forward -Y. A loft around the keel and a two-part wing with flexing
primaries. Joint samples are interpolated in the bird's own reference frame.
"""
from pathlib import Path
import sys,math
from math import sin,cos,atan2,pi,sqrt
import numpy as np
import bpy
from mathutils import Vector,Matrix
from staging import action

def clamp(x):return np.minimum(1.,np.maximum(0.,x))
def ease(x):
    q=clamp(x)
    return q*q*(3.-2.*q)
def satin(title,a):
    m=bpy.data.materials.new('Forth    /    '+title)
    m.diffuse_color=(*a,1.)
    m.use_nodes=True
    p=next(v for v in m.node_tree.nodes if v.type=='BSDF_PRINCIPLED')
    p.inputs['Base Color'].default_value=m.diffuse_color
    p.inputs['Roughness'].default_value=.68
    return m

class Gull:
    def __init__(self):
        self.v=[];self.f=[];self.m=[]
    def face(self,verts,shade):
        self.f.append(tuple(verts));self.m.append(shade)
    def trunk(self):
        # sternum, neck, crown, upper mandible
        a=[(.289,.014,.002,.005),(.199,.017,.034,.021),(.096,.002,.061,.059),
           (.029,-.003,.067,.082),(-.078,-.001,.059,.064),(-.141,.012,.036,.037),
           (-.183,.034,.034,.034),(-.212,.039,.033,.032),(-.233,.036,.018,.014),
           (-.271,.029,.009,.009),(-.284,.021,.0008,.003)]
        n=14
        for j,(y,z,w,h) in enumerate(a):
            b=len(self.v)
            for i in range(n):
                t=2*pi*i/n
                self.v.append((w*cos(t),y,z+h*sin(t)))
                k=(i+1)%n
                if j:self.face([b+i-n,b+k-n,b+k,b+i],3 if j>8 else (1 if j<6 and i<n//2 else 0))
        for j in range(-3,4):
            s=j/3.
            b=len(self.v)
            self.v.extend([(s*.027,.137,.015),(s*.102,.278-.02*s*s,.021-.011*s*s),
                           (s*.093,.297-.019*s*s,.014-.018*s*s)])
            if j>-3:
                self.face((b-3,b,b+1,b-2),1)
                self.face((b-2,b+1,b+2,b-1),0)
    def wing(self,side,theta,glide):
        # Distal extension lags the beat, especially on the recovery stroke.
        upstroke=.5+.5*cos(theta-.11)
        rise=.15 if glide else .116+.748*sin(theta)
        hand=-.116 if glide else -.088+.63*sin(theta-.826)-.531*upstroke
        rotate=.067 if glide else .27*cos(theta+.2)
        reach=.079 if glide else .081+.205*upstroke
        def station(t):
            a=min(1.,t/.455);b=max(0.,(t-.455)/.545)
            # The elbow is tucked behind the leading edge, the wrist reaches
            # forward and the tips sweep back in a shallow arc.
            u=.03+.277*cos(rise)*a+.348*cos(hand)*b
            z=.019+.277*sin(rise)*a+.348*sin(hand)*b
            z+=.021*sin(pi*a)-.025*b*b
            y=-.024-.041*a+.027*sin(pi*a)+.39*reach*b+.080*b*b
            chord=.176+.014*sin(pi*a)-.023*a-.098*b**1.4
            return np.array((u*side,y,z)),chord
        def point(t,c,h):
            p,length=station(t)
            pitch=rotate*(.26+.74*t)
            v=length*c
            return tuple(p+np.array((0.,cos(pitch)*v,sin(pitch)*v+length*h)))
        knots=[0.,.081,.178,.279,.372,.455,.525,.605,.682,.771,.845]
        profile=[(-.472,.009),(-.321,.079),(-.056,.083),(.28,.052),(.57,-.015),(.188,-.017),(-.303,-.019)]
        n=len(profile)
        for k,t in enumerate(knots):
            b=len(self.v)
            for j,(x,z) in enumerate(profile):
                self.v.append(point(t,x,z))
                if k:
                    h=(j+1)%n
                    seq=[b+j-n,b+j,b+h,b+h-n]
                    self.face(seq if side==1 else seq[::-1],2 if k>=9 and j<5 else (1 if j<4 else 0))
        # Outer primaries separate during the upstroke.
        spread=.158+.168*upstroke if not glide else .134
        for j in range(8):
            b=len(self.v);s=j/7.
            root=.685-.083*s
            tip=1.-.025*s-.175*s*s
            x=-.42+.886*s
            end=x+spread*s*1.81
            p=point(root,x-.1,.006)
            q=point(root,x+.131,.009)
            r=point(tip,end+.172,-.048-spread*.44)
            t=point(tip+.01,end-.038,-.029-spread*.41)
            self.v.extend([p,q,r,t])
            seq=[b,b+1,b+2,b+3]
            self.face(seq if side==1 else seq[::-1],2 if j<6 else 1)
    def pose(self,theta=0.,glide=False):
        self.trunk()
        for side in [-1,1]:self.wing(side,theta,glide)
        return np.array(self.v,np.float32)

def bird(scene,coll,materials,index,formation,bank):
    x0,y0,z0,delay,scale=formation
    label='Firth    /    '+str(index+1).zfill(2)
    mesh=bpy.data.meshes.new(label)
    v,faces,colours,poses=bank
    mesh.from_pydata(v.tolist(),[],faces)
    for m in materials:mesh.materials.append(m)
    mesh.polygons.foreach_set('material_index',np.array(colours,np.int32))
    mesh.polygons.foreach_set('use_smooth',np.ones(len(faces),bool))
    mesh.update()
    actor=bpy.data.objects.new(label,mesh)
    coll.objects.link(actor)
    actor.scale=(scale,)*3
    actor.rotation_mode='QUATERNION'
    actor.shape_key_add(name='Glide',from_mix=False)
    rng=np.random.default_rng(119+index*413)
    frames=np.arange(836.,1095.,.25)
    t=(frames-841.)/30.;u=t-delay
    start=rng.uniform(-pi,pi)
    speed=rng.uniform(2.49,3.21)
    phase=start+2*pi*speed*(t+.026*np.sin(3.13*t+start))
    # Mixed beats and glides. A downstroke remains continuous across the transition.
    gate0=1.-ease((t-1.36-rng.uniform(-.32,.86))/.536)
    gate1=ease((t-2.64-rng.uniform(-.34,.69))/.393)*(1.-ease((t-3.51-rng.uniform(-.24,1.21))/.629))
    gate2=ease((t-5.43-rng.uniform(-.53,.71))/.37)
    power=np.maximum(np.maximum(gate0,gate1),gate2)
    flight='Beats    /    '+label
    for i,pt in enumerate(poses):
        key=actor.shape_key_add(name='Beat   %02d'%(i+1),from_mix=False)
        key.data.foreach_set('co',pt.ravel())
        q=(phase*len(poses)/(2*pi)-i+.5*len(poses))%len(poses)-.5*len(poses)
        weight=power*np.maximum(0.,1.-abs(q))
        action(mesh.shape_keys,key.path_from_id('value'),None,frames,weight,flight,.0013)
    actor.active_shape_key_index=0
    # Follow the roof line, then turn towards the open valley on the west side.
    a=.48*sin(.91*index)
    x=15.8+x0-(10.965+.44*a)*u-1.413*np.sin(1.012*u+start)
    y=156.4+y0-(4.247+.422*a)*u-1.57*np.sin(.978*u+.53)
    z=75.8+z0+10.412*ease((u+.922)/4.96)+.521*np.sin(1.173*u+start)+1.93*a*ease(u/3.712)
    z-=.53*np.maximum(0.,u-4.25)**2
    center=np.stack((x,y,z),axis=1)
    forward=np.gradient(center,axis=0)
    fore=np.linalg.norm(forward,axis=1)
    forward=forward/fore[:,None]
    bank=.196*np.sin(t*2.07+start)+.491*np.sin(1.18*t+start*.1+.423)+.085
    pos=center.copy()
    pos[:,2]-=.031*power*np.sin(phase-.23)
    quats=[];last=None
    for row,twist,ph,flap in zip(forward,bank,phase,power):
        rot=Vector(row).to_track_quat('-Y','Z').to_matrix()@Matrix.Rotation(twist,3,'Y')@Matrix.Rotation(-.042-.035*flap*cos(ph),3,'X')
        q=rot.to_quaternion()
        if last:q.make_compatible(last)
        quats.append(tuple(q))
        last=q
    for axis in range(3):
        action(actor,'location',axis,frames,pos[:,axis],label,.00072)
    for axis in range(4):
        action(actor,'rotation_quaternion',axis,frames,np.array(quats)[:,axis],label,.00055)
    return actor

def build(s):
    coll=bpy.data.collections.new('17    /    A turn above the parapet')
    s.collection.children.link(coll)
    mats=[satin(k,v) for k,v in [('Ventral',(.463,.452,.437)),('Mantle',(.182,.206,.231)),('Outer primaries',(.029,.032,.037)),('Bill',(.484,.255,.056))]]
    g=Gull()
    rest=g.pose(glide=True)
    poses=[Gull().pose(k*2*pi/16.) for k in range(16)]
    bank=(rest,g.f,g.m,poses)
    formation=[(-2.7,-1.3,1.32,-.238,.954),(.36,-5.9,-2.91,-.178,.863),
        (2.12,2.48,.851,-.142,.912),(-.221,-.76,-.31,.33,.987),
        (4.52,2.67,2.27,.23,.891),(3.98,-2.91,-1.23,.731,.963),
        (6.09,4.29,.983,1.175,.856)]
    for i,formation_i in enumerate(formation):
        bird(s,coll,mats,i,formation_i,bank)
    print('FIRTH',len(coll.objects),flush=True)
    return coll
