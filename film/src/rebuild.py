"""Offline reconstruction in a fresh extraction, using Blender 5.2 and CPython 3.12.
No part of this script starts a network connection or a remote session.
"""
from pathlib import Path
import shutil,sys,subprocess,os,argparse,time
F=Path(__file__).resolve().parents[1]
ROOT=F.parent
from editlist import W,H
WORK=F/'work'; SRC=F/'src'; MASTER=F/'masters'
PROJECT=MASTER/'Project'
HEAD=ROOT/'deliver'/'Magneto.blend'
CITY=ROOT/'inputs'/'Waverley.blend'
SPACE=ROOT/'inputs'/'Devourer.blend'

def call(*args,cwd=F):
    cmd=list(map(str,args))
    print('START',*cmd,flush=True)
    tic=time.monotonic()
    subprocess.run(cmd,cwd=cwd,check=True)
    print('DONE',round(time.monotonic()-tic,2),'s',flush=True)
def py(module,*args):
    call(sys.executable,'-u',SRC/(module+'.py'),*args)
def blender(module,base,*args):
    p=[os.environ.get('BLENDER_BIN','blender'),'-b','--factory-startup','--disable-autoexec','-t','10','--python-exit-code','1']
    if base:
        if not base.is_file():raise FileNotFoundError(base)
        p.append(base)
    call(*p,'-P',SRC/(module+'.py'),'--',*args)
def head():
    call(sys.executable,ROOT/'build.py','model','--blender',os.environ.get('BLENDER_BIN','blender'),cwd=ROOT)
def sound():
    for script in ['dialogue','breath','foley']:py(script)
    py('foley_verify',WORK/'sound')
    py('mix','--out','work/M03','--link','wide')
    py('printing','--stems')
def score():
    if not (WORK/'sound'/'Cues.json').is_file():py('foley')
    py('cervical')
    py('block')
    data=PROJECT/'Data';data.mkdir(parents=True,exist_ok=True)
    for k in ['score.npz','shots.json']:shutil.copy2(WORK/'acting'/k,data/k)
def location():
    (WORK/'town').mkdir(exist_ok=True,parents=True)
    blender('distances',CITY)
    blender('empire',SPACE,'--name','Dawn_','--light','Dawn','--width',1392,'--height',1044,'--samples',17,'--poses',6)
def orbit():
    from release import ORBIT,ORBIT_THRESHOLD
    data=PROJECT/'Data'
    data.mkdir(exist_ok=True,parents=True)
    blender('strata',CITY,'--build','--name','Forth05','--city','silver','--stamp','crossing','--mist',
            '--profile','final','--width',W,'--samples',106,'--threshold',.0097,
            '--save','work/town/Forth05.blend','--pack')
    blender('empire',SPACE,'--shoot','--name','Sea10','--width',W,'--height',H,'--samples',ORBIT,'--threshold',ORBIT_THRESHOLD,
            '--camera','Forth05','--version','Forth','--light','Dawn','--blur','--save','work/captive/Sea10.blend')
    for k in ['camera_Forth05.json','trajectory_Sea10.json']:shutil.copy2(WORK/'captive'/k,data/k)
    for source,dest in [('town/Forth05.blend','02_Waverley.blend'),('captive/Sea10.blend','03_Orbit.blend')]:
        blender('present',WORK/source,'--output',PROJECT/dest)
def portrait():
    from release import DEFAULTS
    n,samples,level=DEFAULTS['A']
    blender('first_unit',HEAD,'--build','--name','Set','--city','silver','--profile','final',
            '--samples',samples,'--threshold',level,'--sub',n,'--pack','--save','work/acting/Performance.blend')
    blender('present',WORK/'acting'/'Performance.blend','--output',PROJECT/'01_Erik.blend')
def validate():
    for filename,frames in [('01_Erik',[1,106,274,354,554,710,794,1090,1252,1364,1431]),
                            ('02_Waverley',[841,958,974,975,1089]),('03_Orbit',[841,958,974,975,1089])]:
        blender('check_set',PROJECT/(filename+'.blend'),'--frames',*frames)
def smoke():
    for shot,frame in [('A',1),('E2',975)]:
        py('release','--shots',shot,'--frames',frame,'--roll','Proof')
    for unit,frame,v in [('LeadProof',1,6),('AirFinalProof',975,5)]:
        py('negative','--tag',unit,'--versions',v,'--frames',frame,'--out','Proof')
def render():
    py('release','--shots','all','--prints')
def printout():
    py('printing','--shots','all','--stems','--assemble','--web')
def edit():
    blender('cutting',None,'--root',PROJECT)
    blender('cutting',PROJECT/'Cut.blend','--check',WORK/'qc'/'Edit','--frames',1,212,344,666,841,975,1090,1280,1432,'--mix')
def verify():
    py('conform')
STEPS=dict(head=head,sound=sound,score=score,location=location,orbit=orbit,portrait=portrait,validate=validate,
           smoke=smoke,render=render,printout=printout,edit=edit,verify=verify)
STAGES=['sound','score','location','orbit','portrait','validate']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('actions',choices=['all','sets']+list(STEPS),nargs='+')
    p.add_argument('--blender',default=os.environ.get('BLENDER_BIN') or shutil.which('blender'))
    a=p.parse_args()
    if a.blender:
        os.environ['BLENDER_BIN']=a.blender
        os.environ['PATH']=str(Path(a.blender).resolve().parent)+os.pathsep+os.environ['PATH']
    os.environ.update(PYTHONUTF8='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='3')
    for k in ['town','acting','sound','captive','screen']:(WORK/k).mkdir(exist_ok=True,parents=True)
    for k in a.actions:
        for step in STAGES+['render','printout','edit','verify'] if k=='all' else STAGES if k=='sets' else [k]:
            STEPS[step]()
if __name__=='__main__':main()
