"""Regenerate the head in a clean project directory with Python 3.12."""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys,time

ROOT=Path(__file__).resolve().parent
KEYS='rest resolve wrath regard wry joy still grief vowelA vowelO vowelI vowelL laugh study sun garden listen defiance'.split()
POV='crown vigil witness close sight portrait helmet face frontal side profile back detail board garden warm'.split()
COLOR='01_Crown 02_Listen 03_Resolve 04_Study 05_Gaze 06_Neutral 11_Smile 12_Reverie 13_Laugh 14_Speech 15_Blend'.split()
GRAY='07_Clay 08_Front 09_Profile 10_Reverse'.split()
APP=ROOT/'deliver'/'Magneto.blend'
PROOF=ROOT/'deliver'/'Sculpt.blend'
BASE=ROOT/'work'/'q01.blend'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',nargs='?',default='model',choices=['model','all','head','maps','assemble','publish','verify','check','render'])
    p.add_argument('--blender',default=os.environ.get('BLENDER_BIN') or os.environ.get('BLENDER') or shutil.which('blender'))
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--sheets',nargs='+',choices=COLOR+GRAY,help='Optional selection for render')
    p.add_argument('--draft',action='store_true',help='Write small diagnostic stills to review/')
    p.add_argument('--fresh-eyes',action='store_true',help='Regenerate procedural ocular maps, even if present')
    cfg=p.parse_args()
    for sub in ('work','review','deliver'):(ROOT/sub).mkdir(parents=True,exist_ok=True)
    env=dict(os.environ)
    for key in ('SNAP','SUB','STAGE','PITCH','RAW','DRY','ONLY','FIT_TISSUE','CACHE_PORTRAIT','RELIGHT','MEASURE'):
        env.pop(key,None)
    def execute(command,additional=None):
        print('>',subprocess.list2cmdline(list(map(str,command))),flush=True)
        subprocess.run(command,cwd=ROOT,env={**env,**(additional or {})},check=True)
    def run(py,*args):
        execute([sys.executable,ROOT/'src'/(py+'.py'),*args])
    def blender(script,file=None,*args,extra=None):
        if not cfg.blender:raise SystemExit('Set --blender to the path of Blender 5.2.5.')
        if file is not None and not file.exists():raise FileNotFoundError(file)
        cmd=[cfg.blender,'-b','--factory-startup','--disable-autoexec','-t',str(cfg.threads),'--python-exit-code','1']
        if file:cmd.append(file)
        execute(cmd+['-P',ROOT/'src'/(script+'.py'),'--',*args],extra)
    def head():
        for f in ('measured','pairs','oblique'):
            if not (ROOT/'src'/(f+'.npz')).exists():raise FileNotFoundError(f+'.npz')
        run('sculpt')
        run('atlas_check')
        run('expressions')
        run('fibres','brow','lash','beard','fuzz','nape')
    def maps():
        for name in ('chroma.npz','micro.npz'):
            if not (ROOT/'src'/name).is_file():raise FileNotFoundError(name)
        if cfg.fresh_eyes or len(list((ROOT/'src'/'optics_maps').glob('*.png')))!=10:
            run('optics_bake')
        run('epidermis','6144','skinF')
    def assemble():
        blender('studio',None,'--eye','--tear','--skin','skinF','--radius','.96','--bump','.79',
             '--sss','.925','--exposure','.821','--groom','groom','--helm','--rig','--sub','2','--bind',
             '--save','work/q01.blend','--light','forge','--pose','defiance','--views',*POV,'--samples','180','--w','2460')
    def publish():
        blender('publish',BASE)
        blender('publish',BASE,'--clay')
    def verify():
        for item in (APP,PROOF):blender('readback',item,'--released','--weights-only')
    def check():
        verify()
        blender('check_mesh',None,'--intermediate')
        blender('test_forms',None,'--all','--pairs')
        blender('surface_check',APP,'--deep','--strict','--level','2','--poses',*KEYS,'grimace','pinch','strain_1')
        blender('contact_check',APP,extra=dict(EXACT='1',SEAL='1',SUB='2',BLINKGRID='1',STAGE='audit'))
        rows=json.loads((ROOT/'work'/'ocular_audit.json').read_text())
        for k,r in rows.items():
            assert not r['driver'] and not r['head']['self'] and not r['head']['folds'],k
            assert not any(x['folds']+x['self'] for x in r['wet']),k
            for v in r['exact'].values():
                assert not (v['skin'] or v['skin_iris'] or v['iris'] or v['filmcross'] or v['lining'][-1]),k
                assert not any(case[1] for case in v['film']),k
                assert not any(e[2] for e in v['seal'].values()),k
        blender('dentition_check',APP,'--suite','all','--deep','--level','1','--strict','--output','work/dental.json')
        blender('dentition_check',APP,'--suite','portrait','--deep','--level','2','--strict',
            '--only','defiance','joy','laugh','vowelA','vowelL','vowelO','--output','work/dental2.json')
        blender('helm_check',APP,'--strict','--brows','--level','2')
        blender('lashes_check',APP,'--strict',*KEYS,'close15','close34','close56','close70','close84','close91','close96')
    def render():
        selected=cfg.sheets or COLOR+GRAY
        flags=['--proof','--out','review'] if cfg.draft else []
        for path,items in [(APP,COLOR),(PROOF,GRAY)]:
            choose=[name for name in selected if name in items]
            for i in range(0,len(choose),5):blender('plates',path,*choose[i:i+5],*flags)
    def model():
        head()
        maps()
        assemble()
        publish()
        verify()
    def all_steps():
        model()
        render()
    jobs={step.__name__:step for step in (model,head,maps,assemble,publish,verify,check,render)}
    jobs['all']=all_steps
    start=time.monotonic()
    jobs[cfg.task]()
    print('Completed',cfg.task,'in',round(time.monotonic()-start,1),'s',flush=True)
if __name__=='__main__':main()
