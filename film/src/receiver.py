"""Near-ear telephone processing for the edited Charles performance.

Use charles(F/'work'/'lines', 'wide') in mix.get before level automation.
The original dry events, their integer offsets, their lengths and the other
stems are left untouched. Codec input and output stay in local memory.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import ndimage as nd
from scipy import signal as sp


FILM = Path(__file__).resolve().parents[1]
RATE = 48_000
LENGTH = 50 * RATE


@dataclass(frozen=True)
class Link:
    rate: int
    encoder: str
    bitrate: int
    delay: int           # compensated encoder + decoder filterbank delay at 48 kHz
    mic_hp: float
    speaker_hp: float
    speaker_lp: float
    speech_level: float
    drive: float
    pan: float
    speaker_eq: tuple


LINKS = {
    'wide': Link(16_000,'libvo_amrwbenc',19_850,285,191.,143.,6070.,-.26,1.66,.143,
                 ((310.,.85,-.39),(575.,1.48,.80),(1100.,1.15,2.21),
                  (1660.,1.53,-1.30),(2440.,1.11,3.18),
                  (3490.,3.71,-2.43),(4750.,1.18,1.38))),
    'line': Link(8_000,'libopencore_amrnb',12_200,240,265.,187.,3510.,-.39,2.01,.184,
                 ((453.,1.08,.79),(966.,1.19,1.79),(1570.,1.96,-1.15),
                  (2180.,1.32,2.78),(2740.,1.74,1.29),(3260.,2.11,-1.02))),
}


def _gain(db):
    return np.power(10., db / 20.)


def _db(a):
    return 20.*np.log10(np.maximum(a, 1.e-10))


def _ms(t):
    return round(RATE * t / 1000.)


def _delay(x,n):
    v=np.zeros_like(x)
    if 0<n<len(v):
        v[n:]=x[:-n]
    return v


def _filter(x,freq,kind,order=2):
    sos=sp.butter(order, freq, btype=kind, fs=RATE, output='sos')
    return sp.sosfiltfilt(sos,x)


def _eq(x,sections):
    # Time-symmetric parametric sections, with half the desired dB per pass.
    sos=[]
    for f,q,db in sections:
        if abs(db)<1.e-8:
            continue
        angle=2.*np.pi*f/RATE
        a=10.**(db/80.)
        w=np.sin(angle)/(2.*q)
        c=-2.*np.cos(angle)
        b=np.array([1.+w*a,c,1.-w*a,1.+w/a,c,1.-w/a])
        sos.append(b/b[3])
    return sp.sosfiltfilt(np.array(sos),x) if sos else x.copy()


def _smooth(x,ms):
    return nd.uniform_filter1d(x,max(1,_ms(ms)|1),mode='nearest')


def _rms(x,ms):
    return np.sqrt(np.maximum(_smooth(x*x,ms),0.))


def _room(x):
    # A few very quiet mono arrivals at the remote microphone.
    bounced=_filter(x,(215.,5320.),'bandpass')
    return (x+.041*_delay(bounced,147)-.029*_delay(bounced,274)
            +.023*_delay(bounced,428)-.014*_delay(bounced,687))


def _microphone(x,model):
    x=_filter(_room(x),model.mic_hp,'highpass')
    x=_eq(x,((265.,.85,-1.43),(740.,1.09,-.68),(1450.,.96,.93),(3350.,2.18,-.75)))
    # Speech riding happens on the call, before the existing dramatic rides.
    e=_rms(x,32.)
    ref=max(1.e-6,float(np.percentile(e,94.)))
    x=x*min(4.,.153/ref)
    e=_db(_rms(x,24.))
    above=np.maximum(e+22.,0.)
    reduction=_smooth(_smooth(np.minimum(4.9,above*.41),11.),8.)
    x=x*_gain(-reduction)
    # Smooth high consonants while preserving breaths and quieter consonants.
    sib=_filter(x,3350. if model.rate==16_000 else 2750.,'highpass')
    hi=_db(_rms(sib,13.))
    hiss=np.clip((hi-e+9.)/7.,0.,1.)*np.clip((hi+40.)/15.,0.,1.)
    x-=sib*(1.-_gain(-2.8*_smooth(hiss,8.)))
    return .79*np.tanh(x/.79)


def _ffmpeg(data, options):
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    result=subprocess.run(
        ['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-threads','1',
         *options,'pipe:1'], input=data,capture_output=True,creationflags=flags)
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf8','replace'))
    return result.stdout


def _network(clips,model):
    """One local AMR pass. Silence barriers isolate edits and absorb filter padding."""
    step=RATE//model.rate
    guard=RATE//5
    frame=RATE//50
    arrays=[]
    cuts=[]
    cursor=0
    for x in clips:
        pads=guard+(-len(x))%frame
        arrays.append(np.pad(x,(guard,pads)))
        cuts.append((cursor+guard, len(x)))
        cursor+=guard+len(x)+pads
    input_audio=np.concatenate(arrays)
    q=sp.resample_poly(input_audio,1,step,window=('kaiser',9.1))
    pcm=np.rint(32768.*np.clip(q,-.999,.999)).astype('<i2').tobytes()
    io=['-ac','1','-ar',str(model.rate)]
    bits=_ffmpeg(pcm,['-f','s16le',*io,'-i','pipe:0','-c:a',model.encoder,
                      '-b:a',str(model.bitrate),'-f','amr'])
    decoder='amrwb' if model.rate==16_000 else 'amrnb'
    audio=_ffmpeg(bits,['-f','amr','-c:a',decoder,'-i','pipe:0',*io,'-f','s16le'])
    decoded=np.frombuffer(audio,dtype='<i2').astype(np.float64)/32768.
    stream=sp.resample_poly(decoded, step, 1, window=('kaiser',9.1))
    if len(stream)<cuts[-1][0]+cuts[-1][1]+model.delay:
        raise RuntimeError('Incomplete AMR decode')
    return [stream[i+model.delay:i+model.delay+n].copy() for i,n in cuts]


def _speaker(x,model,body,presence):
    x=_filter(x,model.speaker_hp,'highpass',1)
    x=_eq(x,model.speaker_eq+((362.,.91,body),(2480.,1.13,presence)))
    # Compact driver and acoustic port. The direct arrival always stays put.
    x=x+.065*_delay(x,9)-.052*_delay(x,21)+.032*_delay(x,61)-.017*_delay(x,139)
    x=.73*x+.27*np.tanh(x*model.drive)/model.drive
    return _filter(x,model.speaker_lp,'lowpass',4)


def _ears(x,pan):
    # Most of the positional cue lives in the upper mids. The far ear gets
    # a little less presence. The mono sum has no inter-channel comb filter.
    upper=_filter(x,1270.,'highpass',1)
    side=pan*(.44*x+.36*upper+.105*(x-_delay(x,7)))
    return np.column_stack((x-side,x+side))


def _tame_peaks(x):
    # Linked, centered gain control. This never moves the clip boundaries.
    env=nd.maximum_filter1d(np.max(np.abs(x),axis=1),_ms(9.)|1)
    g=np.minimum(1.,.526/np.maximum(env,1.e-10))
    return x*_smooth(_smooth(g,4.),2.)[:,None]


def _events(folder):
    record=json.loads((folder/'edit.json').read_text('utf8'))
    result=[]
    for name,d in record.items():
        if not name.startswith('C'):
            continue
        start=int(d['start_sample'])
        x,sr=sf.read(folder/(name+'.wav'),dtype='float64')
        if sr!=RATE or x.ndim!=1 or len(x)!=d['n'] or start<0 or start+len(x)>LENGTH:
            raise ValueError('Invalid 48 kHz dialogue edit: '+name)
        result.append((name,start,x))
    if not result:
        raise ValueError('No Charles edits in '+str(folder))
    return sorted(result,key=lambda a:a[1])


def charles(folder=FILM/'work'/'lines', preset='wide', *, pan=None, trim_db=0.,
            body_db=0., presence_db=0.):
    """Return a fresh 50 s float64 stereo array before the existing fader.

    Presets are 'wide' and 'line'. Positive pan moves toward the right ear.
    body_db and presence_db control the receiver at 362 Hz and 2.48 kHz.
    """
    model=LINKS[preset]
    if pan is None:
        pan=model.pan
    if abs(pan)>1.:
        raise ValueError('pan should stay within [-1, 1]')
    events=_events(Path(folder))
    captured=[_microphone(x,model) for _,_,x in events]
    received=_network(captured,model)
    meter=pyln.Meter(RATE,block_size=.30)
    out=np.zeros((LENGTH,2),np.float64)
    for (name,start,dry),signal in zip(events,received):
        if len(signal)!=len(dry):
            raise RuntimeError('Codec changed the edit length: '+name)
        y=_speaker(signal,model,body_db,presence_db)
        n=_ms(4.3)
        ramp=np.sin(np.linspace(0.,np.pi*.5,n))**2
        y[:n]*=ramp
        y[-n:]*=ramp[::-1]
        y=_ears(y,pan)
        # One level match per spoken edit retains relative delivery and breaths.
        target=meter.integrated_loudness(dry)+10.*np.log10(2.)+model.speech_level
        y*=_gain(target-meter.integrated_loudness(y))
        y=_tame_peaks(y)
        out[start:start+len(y)]+=y
    out*=_gain(trim_db)
    return out
