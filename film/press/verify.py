"""Decode the delivery copies and check cadence, the two gates, letters and sound."""
from pathlib import Path
from fractions import Fraction
import argparse, hashlib, json, subprocess
import numpy as np
import cv2 as cv
import soundfile as sf
from scipy.signal import correlate
import editions, titles
from takes import CUT, N
from editlist import BLACK, LAST

W, H = 960, 402
SAMPLES = (LAST + N) * 1600
FF = ['ffmpeg','-nostdin','-v','error','-xerror','-filter_threads','2','-threads','3']
DOWNSAMPLE = f'scale={W}:{H}:flags=area,format=gray'
cv.setNumThreads(2)

def decoded(cmd, count):
    with subprocess.Popen(cmd+['-fps_mode','passthrough','-threads','1','-f','rawvideo','-pix_fmt','gray','-'],
                          stdout=subprocess.PIPE,cwd=editions.HERE) as proc:
        for i in range(count):
            raw=proc.stdout.read(W*H)
            if len(raw)!=W*H:
                raise ValueError(f'Decoder ended at {i}/{count}')
            yield np.frombuffer(raw,'u1').reshape(H,W)
        if proc.stdout.read(1) or proc.wait():
            raise ValueError('Wrong decoded length or decoder failure')

def captions(platform,w,h):
    titles.write(platform)
    expected={}
    for a,b,_ in titles.cues(platform):
        for i in (a,(a+b)//2,b-1):
            expected[i]=(a,b)
    keep=sorted(expected)
    select='+'.join(f'eq(n,{i})' for i in keep)
    source=f'color=black:size={w}x{h}:rate=30:duration=62.5'
    vf=f"select='{select}',ass=filename=../work/Press/Titles/{platform}.ass:fontsdir=type/ttf,"+DOWNSAMPLE
    masks={}
    for i,frame in zip(keep,decoded(FF+['-f','lavfi','-i',source,'-vf',vf],len(keep)),strict=True):
        y,x=np.where(frame[H*3//4:]>150)
        y+=H*3//4
        if len(y)<20 or x.min()<W*.05 or x.max()>W*.95 or y.max()>H*.963:
            raise ValueError(('Caption safe area',platform,i,len(y)))
        masks[i]=y,x
    return masks

def packet_rate(movie):
    raw=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_packets',
        '-show_entries','packet=pts,duration,size','-of','json',str(movie)])
    tick=Fraction(editions.inspect(movie)['streams'][0]['time_base'])
    units=sorted((int(r['pts']),int(r['duration']),int(r['size'])) for r in json.loads(raw)['packets'])
    assert len(units)==LAST+N
    assert all(p*tick*30==i and d*tick*30==1 for i,(p,d,_) in enumerate(units))
    data=np.array([size for _,_,size in units])
    return round(np.max(np.convolve(data,np.ones(30),'valid'))*8/1e6,3)

def compare_sound(movie,reference):
    out=subprocess.check_output(FF+['-i',str(movie),'-map','0:a:0','-ac','2','-ar','48000','-f','f32le','-'])
    sound=np.frombuffer(out,'<f4').reshape(-1,2)
    assert 0<=len(sound)-SAMPLES<1024
    sound=sound[:SAMPLES]
    shifts=[]
    for t in (0.3,3.1,5.0,7.3,9.0,14.8,17.2,21.,25.,30.,35.,37.1,41.,43.,45.3,46.3,48.,
              50.4,51.3,53.,54.5,56.,58.,60.1,61.2,61.69):
        k=int(t*48000)
        a=reference[k:k+32000,:].mean(1)
        b=sound[k-3200:k+35200,:].mean(1)
        shifts.append(int(np.argmax(correlate(b,a,'valid',method='fft'))-3200))
    if max(map(abs,shifts))>2:
        raise ValueError(('Audio lag',shifts))
    return shifts

def screen(movie,platform,w,h,clay):
    masks=captions(platform,w,h)
    plan=[(i,x) for _,a,b,x in CUT for i in range(a,b+1)]
    offsets=dict(plan)
    ref={}
    left=[];right=[];ink=[];black=[];prev=None
    # Omit the labels and dialogue area from the geometric comparison.
    sy=slice(55,312)
    cmd=FF+['-i',str(movie),'-map','0:v:0','-vf',DOWNSAMPLE]
    for step,frame in enumerate(decoded(cmd,LAST+N)):
        idx=step+1
        if step in masks:
            val=float(frame[masks[step]].mean())
            if val<137:raise ValueError(('Missing type',platform,idx,val))
            ink.append(val)
        if idx in offsets:
            cols=round(offsets[idx]*W/2560)
            ref[idx]=frame[sy,cols:cols+W//2].copy()
        if idx<BLACK or LAST+9<=idx<=LAST+N-12:
            if prev is not None and np.array_equal(prev,frame):raise ValueError(('Hold',idx))
        if BLACK<=idx<=LAST:
            black.append(float(frame.mean()))
        if LAST+9<=idx<=LAST+N-12:
            f,_=plan[step-LAST]
            cp=cv.imread(str(clay/f'{f:04d}.png'),cv.IMREAD_GRAYSCALE)
            if cp is None or cp.shape!=(1072,1280):
                raise ValueError(('Clay shape',f))
            model=cv.resize(cp,(W//2,H),interpolation=cv.INTER_AREA)
            left.append(cv.absdiff(frame[sy,:W//2],ref[f]).mean())
            right.append(cv.absdiff(frame[sy,W//2:],model[sy]).mean())
        prev=frame
    assert len(black)==69 and max(black)<1 and float(prev.mean())<1
    if max(left)>4 or max(right)>4:
        raise ValueError(('Paired exposure mismatch',max(left),max(right)))
    return dict(decoded=LAST+N,black_frames=len(black),caption_samples=len(ink),
                minimum_caption_luma=round(min(ink),2),pair_samples=len(left),
                peak_mean_abs_difference=[round(float(max(v)),3) for v in (left,right)])

def compare_crop(movie, master):
    """Check Y, Cb and Cr against the ProRes source for every left exposure.

    Both are expanded to planar 8-bit before cropping, independently of the
    production filters. Compare inside the frame, clear of labels and dialogue.
    """
    width, height = 240, 201
    def read(path, seek, start, x, w, h, count):
        vf = (f'trim=start_frame={start}:end_frame={start+count},format=yuv444p,'
              f'crop={w}:{h}:{x}:0,scale={width}:{height}:flags=area,format=yuv444p')
        cmd=FF+['-ss',str(seek),'-i',str(path),'-map','0:v:0','-vf',vf,'-fps_mode','passthrough',
                '-threads','1','-f','rawvideo','-pix_fmt','yuv444p','-']
        pixels=subprocess.check_output(cmd)
        return np.frombuffer(pixels,'u1').reshape(count,3,height,width)[:,:,27:-44,:]
    info=editions.inspect(movie)['streams'][0]
    delivery=read(movie,LAST//30,0,0,info['width']//2,info['height'],N)
    maxima={}
    offset=0
    for name,a,b,x in CUT:
        sec,skip=divmod(a-1,30)
        n=b-a+1
        target=read(master,sec,skip,x,1280,1072,n)
        for k in range(n):
            i=k+offset
            fade=min(1.,i/6,(N-1-i)/10)
            black=np.array([16,128,128],np.float32)[:,None,None]
            expected=black+fade*(target[k]-black)
            err=np.abs(expected-delivery[i]).mean((1,2))
            if err[0]>4 or max(err[1:])>2.5:
                raise ValueError(('Luma or chroma mismatch',name,a+k,'delivery frame',LAST+i+1,err.tolist()))
            maxima[name]=np.maximum(maxima.get(name,np.zeros(3)),err)
        offset+=n
    assert offset==N
    return dict(colour_frames=offset,peak_mean_error_Y_Cb_Cr={k:v.round(3).tolist() for k,v in maxima.items()})

def check(platform,source,dest,clay,room):
    filename,w,h,*_=editions.EDITIONS[platform]
    movie=dest/platform/filename
    editions.validate(movie,w,h)
    with movie.open('rb') as src:
        sha=hashlib.file_digest(src,'sha256').hexdigest()
    rate=packet_rate(movie)
    if platform=='X' and rate>=25:
        raise ValueError('Peak one-second rate exceeds the delivery target')
    a,sr=sf.read(source/'Project/Sound/Master.wav',dtype='float32')
    b,sb=sf.read(room,dtype='float32')
    assert sr==sb==48000 and len(a)+len(b)==SAMPLES
    shifts=compare_sound(movie,np.concatenate((a,b)))
    colours=compare_crop(movie,source/'The_Iron_Ring_HQ.mov')
    result=screen(movie,platform,w,h,clay)
    result.update(colours)
    result.update(bytes=movie.stat().st_size,sha256=sha,peak_video_Mbps=float(rate),
                  audio_lag_samples=shifts,samples=SAMPLES)
    print(platform,result,flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=editions.FILM/'masters')
    p.add_argument('--dest',type=Path,default=editions.FILM/'share')
    p.add_argument('--clay',type=Path,default=editions.MEDIA/'Clay')
    p.add_argument('--room',type=Path,default=editions.MEDIA/'Sound/room.wav')
    a=p.parse_args()
    checks={k:check(k,a.source.resolve(),a.dest.resolve(),a.clay.resolve(),a.room)
            for k in editions.EDITIONS}
    (a.dest/'Verification.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
