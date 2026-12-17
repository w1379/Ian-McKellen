"""50.000 seconds. Ten synchronous 24-bit stereo stems. WAVs begin at frame one.
The default 0 dB sum in a fresh timeline is the approved near-field mix.
"""
from pathlib import Path
import numpy as np,soundfile as sf,json,math,argparse
from scipy import signal
from scipy.interpolate import PchipInterpolator
import pyloudnorm as pyln
F=Path(__file__).resolve().parents[1]
SR=48000
LENGTH=2400000
T=np.arange(LENGTH)/SR
STEMS=['Erik','Charles','Breath','Boots','Cloak','Street','Runoff','Pressure','Steel','Tail']
def loud(y):return pyln.Meter(SR).integrated_loudness(y)
def db(x):return 20.*np.log10(np.maximum(1.e-12,x))
def lin(x):return 10.**(x/20.)
def ride(points):
    if isinstance(points,(int,float)):return lin(points)
    a,b=np.array(points).T
    return lin(PchipInterpolator(a,b)(T.clip(a[0],a[-1])))[:,None]
def peak(y):
    pk=0
    for j in range(0,len(y),SR*10):
        a=signal.resample_poly(y[max(j-124,0):j+SR*10+124],4,1,axis=0,window=('kaiser',9.6))
        pk=max(pk,float(np.max(np.abs(a[520:-520]))))
    return db(pk)
def get(k,link='wide'):
    if k=='Charles' and link!='room':
        from receiver import charles
        return charles(F/'work'/'lines',link)
    p=F/'work'/('lines' if k in STEMS[:3] else 'sound')/(k+'.wav')
    x,r=sf.read(p)
    assert r==SR and x.shape==(LENGTH,2)
    return x
LEVELS={
    'Erik':0.,'Charles':[(0.,.19),(19.,.19),(20.89,-.38),(21.29,-.44),(21.64,.06),(41.13,.16)],'Breath':0.,
    'Boots':[(.0,-.52),(7.,-.34),(17.5,-.28),(21.,-.08),(22.5,-.85)],
    'Street':[(.0,-.35),(9.,-.24),(15.,-.08),(23.,.0),(25.,.41),(27.,0.)],
    'Steel':[(0.,0.),(40.,0.),(44.,.48),(46.2,1.74),(47.7,2.48)],'Pressure':.0,
    'Tail':[(0.,0.),(47.184,-2.63),(47.87,-2.73),(48.92,-1.15),(49.8,-.46)]
}
def assemble(out,levels=LEVELS,target=-18.65,ceiling=-1.63,link='wide'):
    out.mkdir(exist_ok=True,parents=True)
    y=np.zeros((LENGTH,2))
    for k in STEMS:
        x=get(k,link)
        x*=ride(levels.get(k,0.))
        y+=x
    l0=loud(y);p0=peak(y)
    gain=min(ceiling-p0,target-l0)
    print('Sum',round(l0,3),'peak',round(p0,3),'gain',round(gain,3),flush=True)
    paths=[]
    y[:]=0
    for k in STEMS:
        x=get(k,link)
        x*=ride(levels.get(k,0.))*lin(gain)
        file=out/(k+'.wav')
        assert np.max(np.abs(x))<1.
        x=np.rint(x*8388608.)/8388608.
        sf.write(file,x,SR,subtype='PCM_24')
        y+=x
        paths.append(dict(name=k,loudness=float(loud(x)),peak=float(db(np.max(abs(x))))))
    l=loud(y);p=peak(y)
    assert p<=ceiling+.004
    sf.write(out/'Master.wav',y,SR,subtype='PCM_24')
    windows=np.array([np.std(v) for v in np.split(y,50)])
    print('Result',round(l,3),'LUFS',round(p,3),'dBTP','width',np.corrcoef(y.T)[1,0].round(3))
    j=dict(charles=link,duration=50,sample_rate=48000,levels=levels,gain_db=gain,loudness_LUFS=l,true_peak_dBTP=p,
           tracks=paths,rms_1s_dbfs=list(np.round(db(windows),2)))
    (out/'Session.json').write_text(json.dumps(j,indent=2,ensure_ascii=False),'utf8')
    return j
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='work/mix')
    ap.add_argument('--target',type=float,default=-18.65)
    ap.add_argument('--link',choices=['room','wide','line'],default='wide')
    a=ap.parse_args()
    assemble(F/a.out,target=a.target,link=a.link)
