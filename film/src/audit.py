"""Continuity audit on every picture. Flow only for measurement.
Look for missing exposures, hold frames, clumps of abruptly clipped texture,
illumination jumps and local changes after accounting for camera movement.
"""
import numpy as np,cv2 as cv,sys,time,json,argparse
from pathlib import Path
F=Path(__file__).resolve().parents[1]
cv.setNumThreads(2)
RANGES=[(1,211),(212,343),(344,665),(666,840),(841,974),(975,1089),(1090,1279),(1280,1431),(1432,1500)]
def track(cache,name,sets=RANGES,save=True):
    table={}
    engine=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    engine.setFinestScale(1)
    report=F/'work'/'qc';report.mkdir(parents=True,exist_ok=True)
    for a,b in sets:
        rec={}
        for i in range(a,b+1):
            raw=cache(i)
            if raw is None:raise FileNotFoundError(i)
            if raw.ndim==3:raw=cv.cvtColor(raw,cv.COLOR_BGR2GRAY)
            if raw.shape[1]!=800:
                raw=cv.resize(raw,(800,335),interpolation=cv.INTER_AREA)
            x=raw[7:327,8:792].copy()
            if i==a:
                h,w=x.shape
                yv,xv=np.mgrid[0:h,0:w].astype('f')
            else:
                f=engine.calc(x,prev,None)
                fit=cv.remap(prev,xv+f[:,:,0],yv+f[:,:,1],cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
                d=x.astype(np.float32)-fit
                err=np.abs(d)
                delta=cv.absdiff(x,prev)
                tile=cv.resize(err,(w//16,h//16),interpolation=cv.INTER_AREA)
                ty,tx=np.unravel_index(tile.argmax(),tile.shape)
                dark=(x<14)&(fit>38)
                new=cv.resize(dark.astype('f'),(w//16,h//16),interpolation=cv.INTER_AREA)
                rec[i]=[round(float(j),4) for j in [err.mean(),np.sqrt((err*err).mean()),np.mean(err>40.),tile[ty,tx],new.max(),d.mean(),delta.mean(),abs(f[:,:,0]).mean(),abs(f[:,:,1]).mean(),16*tx+16,16*ty+15]]
            prev=x
        table[str(a)]=rec
        big=max(rec,key=lambda i:rec[i][3])
        large=max(rec,key=lambda i:rec[i][0])
        dark=max(rec,key=lambda i:rec[i][4])
        hold=[i for i,v in rec.items()if v[6]==0.]
        print(a,b,'local',big,round(rec[big][3],2),rec[big][-2:],'dark',dark,round(rec[dark][4],2),'whole',large,round(rec[large][0],3),'holds',len(hold),flush=True)
        if save:(report/(name+'.json')).write_text(json.dumps(table),'utf8')
    return table
def read(path):
    root=Path(path)
    if root.is_file():
        cap=cv.VideoCapture(str(root))
        old=[-1]
        def get(i):
            if old[0]!=i-1:cap.set(cv.CAP_PROP_POS_FRAMES,i-1)
            ok,x=cap.read();old[0]=i
            if not ok:raise ValueError('Video error at '+str(i))
            return x
        return get
    if not root.is_dir():root=F/'work'/'screen'/path
    def get(i):
        p=root/('f%04d.jpg'%i)
        if not p.is_file():p=p.with_suffix('.png')
        return cv.imread(str(p),cv.IMREAD_GRAYSCALE)
    return get
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path')
    p.add_argument('--name',default='Scout')
    p.add_argument('--only',nargs='+',type=int)
    a=p.parse_args()
    track(read(a.path),a.name,[s for j,s in enumerate(RANGES) if not a.only or j in a.only])
