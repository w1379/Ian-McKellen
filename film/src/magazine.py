"""Shoot one or several frame ranges in bounded, restartable batches.

Frame numbers are inclusive, 1 is time 0. Calls Blender as a console application.
Each batch is checked by decoding all output planes before accepting it. Existing
valid frames are kept. Give a new negative a different name when changing a shot.
"""
from pathlib import Path
import argparse,os,sys,subprocess,json,time
from datetime import datetime,timezone
import numpy as np,OpenEXR
from editlist import W
F=Path(__file__).resolve().parents[1]
D=F/'work'/'screen'
START=datetime.now(timezone.utc)
def log(*v):
    print(datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ'),*v,flush=True)
def validate(p,mode,w):
    h=round(w*67/160)
    if p.stat().st_size<2048:raise ValueError('Incomplete image')
    with OpenEXR.File(str(p)) as ex:
        b=ex.channels()
        name={'actor':'RGB','street':'ViewLayer.Combined','orbital':'RGBA','weather':'RGB'}[mode]
        rgb=b[name].pixels
        assert rgb.shape==(h,w,3 if name=='RGB'else 4),(p,rgb.shape)
        assert np.isfinite(rgb).all(),'Non-finite values'
        if mode=='street':
            assert len(ex.parts)>=2
            mist=next(iter(ex.channels(1).values())).pixels
            assert mist.shape==(h,w) and np.isfinite(mist).all()
        # The overhead plate may be largely out of view early in the tilt.
        x=rgb[::6,::6,:3].astype(np.float32)
        green=x[:,:,1]
        if mode!='orbital' or int(p.stem[1:])>=940:
            if np.max(green)<.00025 or np.std(green)<.00007:raise ValueError('Blank print')
        return [round(float(k),7) for k in (*x.mean((0,1)),green.std(),green.max())]
def groups(items,cap):
    v=[]
    for i in items:
        if v and (v[-1]!=i-1 or len(v)>=cap):
            yield v
            v=[]
        v.append(i)
    if v:yield v
def span(key):
    lo,sep,hi=key.partition('-')
    x,y=int(lo),int(hi or lo)
    if not (1<=x<=y<=1431):raise ValueError(key)
    return range(x,y+1)
def execute(a,batch,record,attempt):
    i,j=batch[0],batch[-1]
    t0=time.monotonic()
    suffix=f'{i:04d}_{j:04d}_{attempt}'
    unit={'actor':'first_unit','street':'strata','orbital':'empire','weather':'incursion'}[a.mode]
    run=['--name',a.name,'--span',str(i),str(j),'1','--skip']
    if a.mode=='weather':
        run+=['--space',a.space,'--move',a.move,'--city',a.city,'--lenses',str(a.lens),'--linear','--full','--steps',str(a.steps)]
        prog=[sys.executable,str(F/'src'/(unit+'.py'))]
    else:
        src=F/a.blend
        if not src.is_file():raise FileNotFoundError(src)
        run+=['--animate','--width',str(a.width),'--samples',str(a.samples)]
        if a.mode in ('actor','street'):
            run+=['--profile','final','--threshold',str(a.threshold),'--sub',str(a.sub),'--shutter',str(a.shutter)]
            if a.mode=='street':run.append('--mist')
            if a.no_blur:run.append('--no-blur')
        else:run+=['--shoot','--reopen','--threshold',str(a.threshold),'--height',str(round(a.width*67/160)),'--blur']
        prog=[os.environ.get('BLENDER_BIN','blender'),'-b','--factory-startup','--disable-autoexec','-t',str(a.threads),
          '--python-exit-code','1',str(src),'-P',str(F/'src'/(unit+'.py')),'--']
    path=record/(suffix+'.log')
    log('RUN',a.name,suffix)
    with path.open('w',encoding='utf8') as f:
        proc=subprocess.Popen(prog+run,cwd=F,env=dict(os.environ,PYTHONUTF8='1'),
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace')
        try:
            for line in proc.stdout:
                f.write(line);f.flush()
                if line.startswith(('FRAME ','INC ','Error:','Exception:','Traceback')):log(a.name,line.rstrip())
            code=proc.wait()
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    elapsed=time.monotonic()-t0
    log('END',suffix,'exit',code,'wall',round(elapsed,1),'file',path.name)
    if code:
        log(path.read_text('utf8')[-1200:])
    return code
def verify(a,ids,record):
    keep={}
    wait=[]
    root=D/a.name
    for i in ids:
        p=root/f'f{i:04d}.exr'
        if not p.exists():
            wait.append(i)
            continue
        try:
            keep[i]=validate(p,a.mode,a.width)
        except Exception as exc:
            if a.readonly:raise
            log('RETAIN DAMAGED FRAME',p.name,str(exc))
            bad=record/f'bad_{i}_{time.time_ns()}.exr'
            p.rename(bad)
            wait.append(i)
    return keep,wait
def run(a):
    assert a.name and Path(a.name).name==a.name and a.name not in ('.','..')
    assert a.cap>0 and a.width>0
    ids=[]
    for x in a.ranges:ids.extend(list(span(x)))
    if len(set(ids))!=len(ids):raise ValueError('Overlapping ranges')
    if a.mode in ('orbital','weather','street') and not all(841<=i<=1089 for i in ids):raise ValueError(ids)
    if a.mode=='actor' and any(841<=i<=1089 for i in ids):raise ValueError(ids)
    record=F/'work'/'qc'/a.name/START.strftime('%m%d_%H%M%S')
    record.mkdir(exist_ok=True,parents=True)
    (record/'plan.json').write_text(json.dumps(vars(a),indent=1),'utf8')
    good,pending=verify(a,ids,record)
    log('READY',a.name,len(ids),'existing',len(good),'pending',len(pending),'record',record)
    if a.readonly and pending:raise FileNotFoundError(pending)
    def note():
        (record/'valid.json').write_text(json.dumps(good,indent=1,sort_keys=True),'utf8')
    note()
    for take in range(a.retries+1):
        errors=0;holes=[]
        for batch in groups(pending,a.cap):
            status=execute(a,batch,record,take)
            accepted,missing=verify(a,batch,record)
            good.update(accepted);holes+=missing
            note()
            elapsed=(datetime.now(timezone.utc)-START).total_seconds()
            log('CHECKED',a.name,len(good),'/',len(ids),'elapsed',round(elapsed,2),'missing',len(missing))
            if status!=0 and not accepted:
                errors+=1
                if errors>=2:raise RuntimeError('Consecutive failures, check '+str(record))
            else:errors=0
        pending=holes
        if not pending:break
        log('RECOVER',pending[:8])
    if pending:raise RuntimeError(pending)
    log('VERIFIED',a.name,len(ids),record)
def args():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['actor','street','orbital','weather'])
    p.add_argument('name')
    p.add_argument('ranges',nargs='+')
    p.add_argument('--blend')
    p.add_argument('--no-blur',action='store_true')
    p.add_argument('--readonly',action='store_true')
    for k,v in dict(width=W,samples=144,sub=1,cap=96,threads=10,retries=2,steps=176,lens=14).items():
        p.add_argument('--'+k,type=int,default=v)
    for k in ['city','space','move']:p.add_argument('--'+k,default='')
    p.add_argument('--threshold',type=float,default=.0086)
    p.add_argument('--shutter',type=float,default=.463)
    return p.parse_args()
if __name__=='__main__':run(args())
