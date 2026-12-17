"""Screen-space motion at the coronal suture, cheek guard, collar and sternum.
Also fits translation-invariant inter-marker distances to detect cervical sliding.
"""
from pathlib import Path
import json,sys,numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
F=Path(__file__).resolve().parents[1]
P=F/'work'/'acting'
def R(x):return Rotation.from_euler('xyz',x).as_matrix()
def move(t,A,p):return t+A@np.asarray(p)
def diff(x,axis=0,sigma=25):
    return x-gaussian_filter1d(x,sigma,mode='reflect',axis=axis)
def compute(path,code='C',a=402,b=630,lens=None,unit=640):
    data=dict(np.load(path))
    if lens is None:
        lens=next(r['lens'] for r in json.loads(str(data['shots'])) if r['code']==code)
    cam='camera/'+code+'/'
    def read(k):
        ns=data[cam+'frames'] if k.startswith('camera') else data['frames']
        return data[k][(ns>=a)&(ns<=b)]
    H=R(read('head_rot'));D=R(read('dress_rot'))
    t=read('head');l=read('dress')
    view=R(read(cam+'rot')).transpose(0,2,1)
    def project(p):
        ray=np.einsum('ijk,ik->ij',view,p-read(cam+'position'))
        return -unit*lens/36*ray[:,:2]/ray[:,2:]*[1.,-1.]+[unit/2.,unit*67/320.]
    eye=project(move(t,H,[0.,.004,0.]))
    tip=project(move(t,H,[.0,.051,-.099]))
    hinge=project(move(t,H,[.0,.083,-.043]))
    throat=project(move(l,D,[.0,.102,-.139]))
    button=project(move(l,D,[0.,.016,-.174]))
    guard=project(move(t,H,[-.034,-.015,-.103]))
    pin=project(move(l,D,[-.148,-.04,-.21]))
    top=project(move(t,H,[0,-.019,.044]))
    pivot=move(t,H,[.0,.082,-.043])
    axis=move(l,D,[.0,.102,-.139])
    c1dist=np.linalg.norm(pivot-axis,axis=1)
    c1drift=np.einsum('ijk,ik->ij',D.transpose(0,2,1),pivot-axis)
    return dict(frame=np.arange(a,b+.1,.5),forehead=top,eyes=eye,guard=guard,tip=tip,atlas=hinge,spine=throat,pin=pin,button=button,
                vertical=c1dist*1e3,local=c1drift*1e3)
def compare(d):
    for proxy in ['forehead','eyes','guard','tip','atlas','spine','button','pin']:
        e=diff(d[proxy],0,31)
        # Excursion from the local mean and inter-marker correlation at the step frequency.
        v=diff(d['button'],0,31)
        print(proxy,'RMS',np.round(np.std(e,0),2),'vs clasp',np.round(np.std(v-e,0),2),'r',
              np.round([np.corrcoef(v[:,j],e[:,j])[0,1]for j in range(2)],2))
    print('c1-c7 distance',np.percentile(d['vertical'],[0,50,100]).round(3),'motion in torso coordinates',
           np.std(diff(d['local'],0,31),0).round(2))
if __name__=='__main__':
    for path in sys.argv[1:] or ['score']:
        for k,a,b in [('C',403,629),('A',5,211),('B',220,342)]:
            print(path,k);compare(compute(P/(path+'.npz'),k,a,b))
