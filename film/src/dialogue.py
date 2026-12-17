"""48k performance edit. Original VoxCPM voices. Negative gain trims are relative to each line's speech level.
Times in the record book always refer to sound on the master, the first Blender frame being 00:00.000.
"""
from pathlib import Path
import numpy as np
from scipy import signal as sp, ndimage as nd
from fractions import Fraction
import json,sys,math,shutil
import soundfile as sf
import pyloudnorm as pyln

F=Path(__file__).resolve().parents[1]
A=F/'source_audio'
OUT=F/'work'/'lines'
SR=48000
rng=np.random.default_rng(9186)
mix_len=50.
cue=json.loads((A/'Cue.json').read_text('utf8'))
def sample(t):return round(t*SR)
def amp(db):return 10.**(db/20.)
def db(x):return 20*np.log10(np.maximum(x,1e-9))
def source(name):
    rel=name+'.wav'
    p=A/rel
    return p if p.is_file() else F/'work'/'voice'/rel
# in, out, the first syllable within the trimmed take, placement, playback speed, gain, leading/trailing taper
takes=[
('C0','study/b02',0.,3.14,.092,.267,1.021,  .42,.042,.15),
('E1','take/1a',.00,4.14,.045,3.04,.987, .0,.013,.105),
('C2','take/2b',.00,1.708,.13,7.18,.969,  .5,.025,.11),
('E3','alts/3g',.01,4.87,.18,8.69,1.025, -.6,.09,.57),
('C3','alts/ch1',1.77,3.245,1.88,10.56,.952, -4.9,.15,.23),
('C4','alts/4d',.29,3.625,.65,13.714,.986, .2,.22,.16),
('C4b','fright/p17',.993,2.866,1.286,14.445,.966, .16,.08,.155),
('E5','read/5j',.01,3.17,.175,17.17,.947, .1,.082,.19),
('C6','study/b60',.14,1.65,.37,20.96,.984, -.7,.11,.24),
('E7','read/7j',.00,5.11,.15,37.24,.979, .2,.044,.09),
('C8','alts/8d',.27,1.43,.54,43.02,.926, -.3,.126,.12),
('E9','read/9j',.00,1.586,.09,45.32,.977, -.91,.031,.11),
]
def filters(x,kind):
    eq=[(2,65,'highpass'),(2,15700,'lowpass')] if kind=='E' else [(2,106,'highpass'),(2,10000,'lowpass')]
    sos=np.concatenate([sp.butter(n,f,btype=ty,fs=SR,output='sos')for n,f,ty in eq])
    y=sp.sosfilt(sos,x)
    # presence and warmth. A very small independent sibilant detector isolates sharp consonants.
    def bell(x,f,q,g):
        b,a=sp.iirpeak(f,q,fs=SR)
        return x+sp.lfilter(b,a,x)*(amp(g)-1.)
    if kind=='E':
        y=bell(bell(bell(y,214,.77,1.92),840,1.43,-.84),3270,.94,1.42)
    else:
        y=bell(bell(bell(y,218,.65,.36),1450,1.2,1.37),3575,.8,.59)
    return y
def smoothpower(x,width):
    return np.sqrt(np.maximum(0,nd.uniform_filter1d(x*x,sample(width))))
def pre(x,kind):
    y=filters(x,kind)
    ref=np.percentile(smoothpower(y,.045),87.5)+1.e-8
    y *= .118/ref
    sib=sp.sosfilt(sp.butter(2,5300,btype='highpass',fs=SR,output='sos'),y)
    y-=sib*np.clip((smoothpower(sib,.024)-.032)*7,0,.43)
    powdb=db(smoothpower(y,.07))
    # gently attenuate the digital floor during rests
    gate=nd.uniform_filter1d(np.interp(powdb,[-87,-67,-54,-44,-30],[-25,-15,-4,-.3,0]),sample(.071))
    comp=-.42*np.maximum(0,powdb+20.)
    y *=amp(comp+gate)
    return y
def take(record):
    name,file,i,end,on,t,spd,vol,tin,tout=record
    x,r=sf.read(source(file))
    assert r==SR and x.ndim==1
    x=x[sample(i):sample(end)].astype('float64')
    frac=Fraction(1/spd).limit_denominator(1600)
    y=sp.resample_poly(x,frac.numerator,frac.denominator,window=('kaiser',8.0))
    y=pre(y,name[0])
    a=np.arange(len(y))/SR
    y*=np.sin(np.minimum(1.,a/tin)*np.pi*.5)**2*np.sin(np.minimum(1.,a[::-1]/tout)*np.pi*.5)**2
    loud=pyln.Meter(SR,block_size=min(.30,len(y)/SR-.01)).integrated_loudness(y)
    gain=min((-21.8 if name[0]=='E'else -22.7)-loud,-3-db(np.max(abs(y))))+vol
    y*=amp(gain)
    if name=='C4':
        # Keep the exact original delivery and dynamics of the name; the second thought
        # comes in, in one breath, from a different take of the same voice.
        y=y[:sample((1.325-i)/spd)]
        y[-sample(.109):]*=np.linspace(1.,0.,sample(.109))**2
    off=sample(t-(on-i)/spd)
    return y,off
def room(dry,name):
    # Scrape, early wall arrivals and a shaped diffuse tail. The voice in his head is a little wider.
    erik=name=='E'
    tt=.49 if erik else .802
    length=sample(tt*1.32)
    ir=np.zeros((length,2))
    t=np.arange(length)/SR
    for ch in range(2):
        rng=np.random.default_rng(ch+45+(50 if erik else 0))
        if erik: times=[.0097,.043,.067,.099,.135,.216,.285]
        else: times=[.014,.022,.036,.053,.101,.143,.191]
        for k,u in enumerate(times):
            i=sample(u+rng.uniform(-.0035,.004))
            ir[i,ch]=rng.choice((-1.,1.))*amp(-28.5-k*.95 if erik else -24.5-k*1.62)
        tail=rng.normal(size=length)*np.minimum(1,np.maximum(0,t-.018)/.027)*np.exp(-t*6.91/tt)
        tail=sp.sosfilt(sp.butter(3,[155,5520 if erik else 4400],btype='bandpass',fs=SR,output='sos'),tail)
        ir[:,ch] += tail*amp(-25.6 if erik else -20.75)/np.linalg.norm(tail)
    ir=sp.sosfilt(sp.butter(2,7430,btype='lowpass',fs=SR,output='sos'),ir,axis=0)
    wet=sp.oaconvolve(dry[:,None],ir,axes=0)[:len(dry)]
    stereo=dry[:,None]*np.array([[1.008,.993]if erik else[.966,1.02]])+wet
    if not erik:
        # Very quiet lateral reflections, retaining the dry phantom centre on mono downmix.
        d=sp.sosfilt(sp.butter(2,[420,5070],btype='bandpass',fs=SR,output='sos'),dry)
        stereo[:,0]+=np.roll(d,sample(.0082))*.063
        stereo[:,1]+=np.roll(d,sample(.0093))*.066
    return stereo
def edit(events,folder=OUT):
    folder.mkdir(parents=True,exist_ok=True)
    mono={c:np.zeros(sample(mix_len)) for c in 'EC'}
    record={}
    for line in events:
        n=line[0];x,t=take(line)
        mono[n[0]][t:t+len(x)] += x
        sf.write(folder/(n+'.wav'),x,SR,subtype='PCM_24')
        record[n]=dict(take=line[1],start_sample=t,n=len(x),start=t/SR,end=(t+len(x))/SR)
        print(n,line[1],round(t/SR,3),round((t+len(x))/SR,3),'Peak',round(db(abs(x).max()),2))
    (folder/'edit.json').write_text(json.dumps(record,indent=2),'utf8')
    out=np.zeros((sample(mix_len),2))
    for lab,name in zip('EC',['Erik','Charles']):
        mix=room(mono[lab],lab)
        out+=mix
        sf.write(folder/(name+'.wav'),mix,SR,subtype='PCM_24')
    sf.write(folder/'Dialogue.wav',out,SR,subtype='PCM_24')
    print('Stereo dialogue',pyln.Meter(SR).integrated_loudness(out),db(abs(out).max()))
def release():
    for line in takes:
        dest=A/(line[1]+'.wav');sourcefile=source(line[1]);dest.parent.mkdir(parents=True,exist_ok=True)
        if dest!=sourcefile:shutil.copyfile(sourcefile,dest)
if __name__=='__main__':
    if '--stage'in sys.argv:release()
    edit(takes)
