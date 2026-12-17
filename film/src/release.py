"""The Iron Ring – restartable small-batch photography from three packed sets.
A shot can be requested by code. E1 and E2 each have a street, space and
atmosphere pass. A matching camera record beside the scenes is required.
Use a new --roll after editing a set to keep the previous negatives intact.
"""
from pathlib import Path
import os,sys,argparse,json,subprocess,time,shutil
from datetime import datetime,timezone
from editlist import CUT,F,LAST
from magazine import span,log
SRC=F/'src'; WORK=F/'work'
# film / masters / Project is also usable as a source of edited .blend files
DEST=F/'masters'
UNITS={'actor':'01_Erik.blend','street':'02_Waverley.blend','orbital':'03_Orbit.blend'}
COORD='trajectory_Sea10.json'
DEFAULTS={
    'A':(1,148,.0084),'B':(1,138,.0088),'C':(1,146,.0085),
    'D':(1,150,.0083),'F':(1,146,.0085),'G':(1,152,.0082)}
STREET=(1,106,.0097)
ORBIT=640
ORBIT_THRESHOLD=.0032
def unit_names(roll):
    return dict(actor='Lead'+roll,street='StreetFinal'+roll,orbital='OrbitFinal'+roll,weather='AirFinal'+roll)
def inputs(project,roll):
    target=WORK/'captive';target.mkdir(exist_ok=True,parents=True)
    record=target/('trajectory_Unit'+roll+'.json')
    orig=project/'Data'/COORD
    if not orig.is_file():raise FileNotFoundError(orig)
    poses=json.loads(orig.read_text('utf8'))
    assert {x[0]for x in poses}>=set(range(841,1090))
    if record.resolve()!=orig.resolve():shutil.copyfile(orig,record)
    # A complete street negative copied from another machine can pass every
    # verification without rerunning strata.record(). Restore its sensor map.
    camera=target/('camera_'+unit_names(roll)['street']+'.json')
    if not camera.exists():
        shutil.copyfile(project/'Data'/'camera_Forth05.json',camera)
def batch(mode,tag,ranges,a,shot,paths):
    args=[sys.executable,'-u',str(SRC/'magazine.py'),mode,tag,*ranges]
    if mode in UNITS:
        src=paths[mode]
        args.extend(['--blend',str(src),'--threads',str(a.threads),'--cap',str(a.cap)])
    if mode in ('actor','street'):
        sub,samples,th=DEFAULTS[shot] if mode=='actor' else STREET
        if mode=='actor':
            sub=sub if a.sub is None else a.sub
            samples=a.samples or samples
            th=a.threshold or th
        args.extend(['--sub',str(sub),'--samples',str(samples),'--threshold',str(th)])
    elif mode=='orbital':
        args+=['--samples',str(ORBIT),'--threshold',str(ORBIT_THRESHOLD)]
    else:
        names=unit_names(a.roll)
        args+=['--city',names['street'],'--space',names['orbital'],'--move','Unit'+a.roll,
               '--steps','176','--lens','14','--cap','249']
    if a.readonly:args.append('--readonly')
    return args
def action(a):
    if not a.roll.replace('_','').isalnum() and a.roll:raise ValueError('Use a short alphanumeric roll name.')
    dest=a.dest.resolve()
    project=(a.project or dest/'Project').resolve()
    paths={k:project/v for k,v in UNITS.items()}
    if a.actor:paths['actor']=a.actor.resolve()
    tags=unit_names(a.roll)
    units={row[0]:row for row in CUT}
    wanted=list(units) if 'all' in a.shots else a.shots
    if a.frames and len(wanted)!=1:raise ValueError('Give a single shot when rendering individual frames.')
    if any(code in ('E1','E2')for code in wanted) and not a.readonly:inputs(project,a.roll)
    jobs=[]
    for code in wanted:
        _,_,lo,hi,_,unit=units[code]
        if a.frames:
            for field in a.frames:
                if not all(lo<=i<=hi for i in span(field)):raise ValueError((field,lo,hi))
        ranges=a.frames or [str(lo)+'-'+str(hi)]
        modules=['actor'] if unit=='Waverley' else [] if unit=='Black' else ['street','orbital','weather']
        jobs.append((code,[batch(m,tags[m],ranges,a,code,paths) for m in modules]))
    record=WORK/'qc'/('Production'+a.roll)/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    record.mkdir(exist_ok=True,parents=True)
    (record/'plan.json').write_text(json.dumps(jobs,indent=2),'utf8')
    tic=time.monotonic()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',PYTHONUTF8='1')
    develop=None
    def finish():
        if develop is not None:
            process,code,path=develop
            status=process.wait()
            if status:
                log(path.read_text('utf8',errors='replace')[-1500:])
                raise RuntimeError('Print failed for '+code)
            log('COMPLETED PRINT',code)
    try:
        for code,steps in jobs:
            log('START',code,'roll',a.roll or 'original','log',record)
            for args in steps:
                log('CAMERA',code,' '.join(args[3:]))
                if a.list:continue
                subprocess.run(args,check=True,cwd=F,env=env)
            log('WRAP',code,'elapsed',round(time.monotonic()-tic,1))
            if a.prints and not (a.frames or a.list):
                finish()
                develop=None
                path=record/(code+'_Print.log')
                args=[sys.executable,'-u',str(SRC/'printing.py'),'--shots',code,
                    '--lead',tags['actor'],'--sky',tags['weather'],'--dest',str(dest)]
                with path.open('w',encoding='utf8') as fp:
                    p=subprocess.Popen(args,cwd=F,env=env,stdout=fp,stderr=subprocess.STDOUT)
                develop=(p,code,path)
                log('PRINTING',code,'to',path)
    finally:finish()
    log('FINISHED',','.join(wanted),'total seconds',round(time.monotonic()-tic,1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--shots',nargs='+',default=['all'],choices=['all']+[q[0]for q in CUT])
    p.add_argument('--frames',nargs='+',help='frame numbers or ranges within one selected shot')
    p.add_argument('--project',type=Path)
    p.add_argument('--actor',type=Path)
    p.add_argument('--dest',type=Path,default=DEST)
    p.add_argument('--roll',default='')
    p.add_argument('--threads',type=int,default=10)
    p.add_argument('--cap',type=int,default=112)
    p.add_argument('--sub',type=int)
    p.add_argument('--threshold',type=float)
    p.add_argument('--samples',type=int)
    p.add_argument('--prints',action='store_true')
    p.add_argument('--list',action='store_true')
    p.add_argument('--readonly',action='store_true')
    action(p.parse_args())
