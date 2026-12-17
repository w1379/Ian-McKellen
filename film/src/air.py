"""Linear optical join of the three 3D units. Natively resolution-independent.
The GPU march is in local kilometres, the orbital camera is in megametres.
The shooting projection is pulled from the city camera on every frame.
"""
from pathlib import Path
import numpy as np,cv2 as cv,moderngl as gl
from math import cos,sin,radians
import json,argparse,time,OpenEXR
from colour import readexr,writeexr,transform,bytes_
F=Path(__file__).resolve().parents[1]
O=F/'work'/'captive'
def axes(az,el):
    a=radians(az);b=radians(el)
    return np.array([[cos(a),-sin(a),0.],[-sin(a)*sin(b),-cos(a)*sin(b),cos(b)],
                     [sin(a)*cos(b),cos(a)*cos(b),sin(b)]])
def ref(i,scale=1.,angle=29.65):
    return ('Master01_%02d.exr'%i,[.598,.652,.712,.793,1.105,1.29][i]*scale,2.12,angle)
def log(*s):print(*s,flush=True)
def meridian(p,db):
    with OpenEXR.File(str(p)) as f:
        if len(f.parts)==1:return f.channels()['RGBA'].pixels
        rgb=f.channels(0)['ViewLayer.Combined'].pixels.astype('f')
        m=next(iter(f.channels(1).values())).pixels.astype('f')
    # Mist is the sum of all ray lengths, divided by the sample count.
    # A miss contributes 1.0. Remove this term before reconstructing metres.
    a=rgb[:,:,3]
    depth=np.clip(462.*(1.-(1.-m)/np.maximum(.00001,a)),0.,462.)
    h,w=a.shape
    M=np.asarray(db['m'],dtype='f')
    u=(np.arange(w,dtype='f')+.5-w*.5)*(36./db['f']/w)
    v=(h*.5-.5-np.arange(h,dtype='f')[:,None])*(36./db['f']/w)
    z=(u*M[2,0]+v*M[2,1]-M[2,2])/np.sqrt(1.+u*u+v*v)
    top=np.minimum(570.,(83.-M[2,3])/np.maximum(.0001,z))
    # On cloudy days incoming overhead light is blue. Below the roof line
    # the sea fret is shaded by the valley walls. All distances in metres.
    beta=.00078
    fac=np.exp(-np.minimum(depth,top)*beta)
    back=np.exp(-top*beta)
    albedo=np.asarray([.085,.1,.123],dtype='f')
    sky=np.asarray([.117,.134,.168],dtype='f')
    ret=albedo+(np.clip((z+.052)*3.,0.,1.)**1.5)[:,:,None]*(sky-albedo)
    front=1.-(a*fac+(1.-a)*back)
    rgb[:,:,:3]*=fac[:,:,None]
    rgb[:,:,:3]+=front[:,:,None]*ret
    rgb[:,:,3]=1.-(1.-a)*back
    return rgb
class Weather:
    def __init__(self,params,preview=True):
        self.ctx=c=gl.create_standalone_context(require=430)
        self.shader=c.compute_shader((F/'src'/'air.glsl').read_text('utf8'))
        self.preview=preview
        self.source=[None]*6
        for i,file in enumerate(['citrus_orchard_road','industrial_sunset']):
            sky=F/'assets'/'sky'/(file+'_puresky_8k.hdr')
            data=cv.imread(str(sky),-1)
            if preview:data=cv.resize(data,(3072,1536),interpolation=cv.INTER_AREA)
            self.map(data[:,:,::-1],i+2,True)
            del data
        rng=np.random.default_rng(4831)
        tex=rng.integers(0,256,(128,128,128,4),dtype='uint8')
        self.source[4]=c.texture3d((128,128,128),4,tex.tobytes(),dtype='f1')
        self.source[4].filter=(gl.LINEAR,gl.LINEAR)
        self.set(rag=0.,cirrus=0.,push=0.,warm=1.)
        self.set(**params)
    def map(self,x,k,wrap=False):
        if self.source[k] is not None:self.source[k].release()
        y=np.ascontiguousarray(x,dtype=np.float16)
        t=self.ctx.texture((y.shape[1],y.shape[0]),y.shape[2],y.tobytes(),dtype='f2')
        t.repeat_x=wrap;t.repeat_y=False;t.filter=(gl.LINEAR,gl.LINEAR)
        self.source[k]=t
    def set(self,**kw):
        for k,val in kw.items():
            if k not in self.shader:raise KeyError(k)
            if isinstance(val,np.ndarray):self.shader[k].write(np.ascontiguousarray(val.T,np.float32).tobytes())
            else:self.shader[k].value=val
    def guest(self,p):
        x=readexr(p,'RGBA')
        x[x[...,3]<=0.,:3]=0.
        self.map(x,1)
        self.set(gateRatio=x.shape[1]/x.shape[0])
    def town(self,k,i):
        p=F/'work'/'screen'/k/('f%04d.exr'%i)
        db=json.loads((O/f'camera_{k}.json').read_text('utf8'))[str(i)]
        z=meridian(p,db)
        self.map(z,0)
        self.aperture(db,z.shape[1],z.shape[0],i)
    def aperture(self,db,w,h,i):
        self.size=(w,h)
        if self.source[5] is None or self.source[5].size!=self.size:
            if self.source[5] is not None:self.source[5].release()
            self.source[5]=self.ctx.texture(self.size,4,dtype='f4')
        m=np.array(db['m'])
        self.set(time=(i-1035.)/30.,camera=m[:3,:3],eye=tuple(m[:3,3]*.001),gate=36./db['f'])
    def expose(self):
        target=self.source[5]
        for k in range(5):self.source[k].use(location=k)
        target.bind_to_image(0,read=False,write=True)
        w,h=target.size
        for y in range(0,h,144):
            self.set(offsetY=y)
            self.shader.run(group_x=(w+7)//8,group_y=(min(h-y,144)+7)//8)
            self.ctx.memory_barrier()
        return np.frombuffer(target.read(),np.float32).reshape(h,w,4)[:,:,:3].copy()
    def close(self):
        for t in self.source:
            if t is not None:t.release()
        self.ctx.release()
def params(a):
    return dict(solar=a.solar,wet=a.wet,airScale=a.air,eclipse=a.eclipse,cloudstep=1./a.layers,seed=a.seed,
                directPlate=int(a.direct),shadow=a.shadow,silver=a.silver)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='Cloud')
    p.add_argument('--city',default='Air01')
    p.add_argument('--frames',type=int,nargs='+',default=[1089])
    p.add_argument('--poses',type=int,nargs='+',default=[0,1,2,3,4,5])
    p.add_argument('--size',type=float,default=1.)
    p.add_argument('--altitude',type=float,default=29.65)
    p.add_argument('--yaw',type=float,default=2.12)
    p.add_argument('--solar',type=float,default=2.336)
    p.add_argument('--air',type=float,default=.695)
    p.add_argument('--wet',type=float,default=1.)
    p.add_argument('--eclipse',type=float,default=.812)
    p.add_argument('--layers',type=int,default=46)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--shadow',type=float,default=.82)
    p.add_argument('--silver',type=float,default=1.)
    p.add_argument('--direct',action='store_true')
    p.add_argument('--linear',action='store_true')
    a=p.parse_args()
    d=F/'work'/'screen'/a.name;d.mkdir(exist_ok=True,parents=True)
    w=Weather(params(a))
    for j in a.poses:
        f,size,az,el=ref(j,a.size,a.altitude)
        w.guest(O/f)
        w.set(span=size,sight=axes(a.yaw,el))
        for i in a.frames:
            w.town(a.city,i)
            now=time.monotonic()
            x=w.expose()
            assert np.isfinite(x).all()
            log(j,i,round(time.monotonic()-now,2),x.shape)
            dest=d/('b%02d_f%04d'%(j,i))
            if a.linear:writeexr(dest.with_suffix('.exr'),x)
            cv.imwrite(str(dest.with_suffix('.png')),bytes_(transform(x))[...,::-1],[16,2])
    w.close()
if __name__=='__main__':main()
