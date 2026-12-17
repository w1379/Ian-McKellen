"""Breath takes on the same chest and throat cues as kinetics.breath.
Raw recordings are the character voice auditions. No programmes or interviews enter this cut.
"""
from dialogue import F,A,OUT,SR,sample,amp,db,room,filters,source,smoothpower
import numpy as np
from scipy import signal as sp
from fractions import Fraction
import json,sys,shutil,soundfile as sf
# take, in, out, start time, playback speed, active dBFS, taper in/out, low cut
AIR=[
    (10,.004,.371,2.451,.904,-44.1,.082,.064,162.),
    (18,2.34,2.951,3.891,1.065,-43.4,.112,.084,146.),
    (2,1.603,2.414,7.688,.974,-45.2,.197,.138,182.),
    (15,.21,.97,12.911,1.03,-43.2,.101,.202,133.),
    (2,1.728,2.445,16.181,.995,-44.3,.159,.191,140.),
    (18,2.346,2.975,20.173,.92,-49.6,.117,.113,126.),
    (14,.913,1.747,22.988,1.151,-39.8,.151,.235,133.),
    (14,2.266,3.038,25.053,.861,-47.91,.267,.271,172.),
    (2,1.515,2.463,36.205,1.115,-43.28,.164,.158,146.),
    (10,.0,.389,44.706,1.006,-47.8,.128,.155,184.),
]
def render(events= AIR):
    mono=np.zeros(SR*50)
    record=[]
    for k,i,e,u,spd,target,attack,release,hp in events:
        s='air/%02d'%k
        path=source(s)
        if '--stage' in sys.argv and path!=A/(s+'.wav'):
            (A/'air').mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,A/(s+'.wav'))
        x,r=sf.read(path)
        assert r==SR
        f=Fraction(1/spd).limit_denominator(500)
        x=sp.resample_poly(x[sample(i):sample(e)],f.numerator,f.denominator)
        x=filters(x,'E')
        x=sp.sosfilt(sp.butter(3,[hp,10300.],btype='bandpass',output='sos',fs=SR),x)
        t=np.arange(len(x))/SR
        x*=np.sin(np.minimum(1.,t/attack)*np.pi*.5)**2*np.sin(np.minimum(1.,t[::-1]/release)*np.pi*.5)**2
        x*=amp(target-db(np.percentile(smoothpower(x,.102),85.)))
        a=sample(u)
        mono[a:a+len(x)]+=x
        record.append(dict(file=s,start=a,stop=a+len(x),db=target))
    OUT.mkdir(exist_ok=True,parents=True)
    sf.write(OUT/'Breath.wav',room(mono,'E'),SR,subtype='PCM_24')
    (OUT/'inspiration.json').write_text(json.dumps(record,indent=1),'utf8')
if __name__=='__main__':render()
