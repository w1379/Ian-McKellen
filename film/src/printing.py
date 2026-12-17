"""Photochemical trim, edit media and masters. Frame 1 is sample 0.

Real EXR pictures through 1431. The only generated picture is the black tail.
Each shot is graded at floating-point precision, dithered directly to a 10-bit
Rec.709 ProRes plate and stream copied to the PCM master, without a second
picture encode. The web version includes optional subtitle tracks.
"""
from pathlib import Path
import argparse, subprocess, shutil, os, json, time, hashlib
from functools import partial
import numpy as np, soundfile as sf
import cv2 as cv
from editlist import F, CUT, LAST, BASE, BLACK, TITLE, FPS, RATE, stamp, make
from negative import D, look, readexr
cv.setNumThreads(2)
from editlist import W,H
OUT=F/'masters'
lead='Lead'
sky='AirFinal'
BANDS=['Erik','Charles','Breath','Boots','Cloak','Street','Runoff','Pressure','Steel','Tail']
COLOR=['-color_range','tv','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709']
FF=['ffmpeg','-hide_banner','-v','error','-nostdin','-y','-filter_threads','2']
PRORES=['-vf','format=gbrp16le,zscale=min=gbr:m=bt709:rin=full:r=limited:cin=center:c=left:d=error_diffusion,format=yuv422p10le',
         '-c:v','prores_ks','-profile:v','hq','-quant_mat','hq','-pix_fmt','yuv422p10le','-threads:v','4',
         '-fps_mode','passthrough','-video_track_timescale','30000']+COLOR
MOV=BASE+'_HQ.mov'
MP4=BASE+'.mp4'
VIEW_CRF=12
log=partial(print,flush=True)
def platepath(dest,code):
    return dest/'Project'/'Picture'/(code+'.mov')
def probe(p):
    args=['ffprobe','-v','error','-of','json','-show_streams','-show_format',str(p)]
    return json.loads(subprocess.check_output(args))
def verified(p,n,kind='shot'):
    db=probe(p)
    streams=db['streams']
    v=next(q for q in streams if q['codec_type']=='video')
    assert (v['width'],v['height'])==(W,H),p
    assert (v['avg_frame_rate'],v['r_frame_rate'])==('30/1','30/1'),p
    assert int(v['nb_frames'])==n,(p,v['nb_frames'],n)
    assert abs(float(v['start_time']))<.0001 and abs(float(v['duration'])-n/FPS)<.0001
    assert all(v.get(k,'')=='bt709' for k in ['color_space','color_primaries','color_transfer']),(p,v)
    if kind=='web':
        assert v['codec_name']=='h264' and v['pix_fmt']=='yuv420p' and v['color_range']=='tv'
        subs=[s for s in streams if s['codec_type']=='subtitle']
        assert len(subs)==2 and all(s['codec_name']=='mov_text' and not s['disposition']['default'] for s in subs)
    else:
        assert v['codec_name']=='prores' and v['profile']=='HQ' and v['pix_fmt']=='yuv422p10le'
    bands=[s for s in streams if s['codec_type']=='audio']
    if kind!='shot':
        assert len(bands)==1
        s=bands[0]
        assert s['codec_name']==('aac' if kind=='web' else 'pcm_s24le')
        assert int(s['sample_rate'])==RATE and int(s['channels'])==2
        assert abs(float(s['start_time']))<.0001 and abs(float(s['duration'])-n/FPS)<.002,(p,s)
    else:assert not bands
    return db
def image_path(i,actor=lead,atmosphere=sky):
    return D/(atmosphere if 841<=i<=1089 else actor)/f'f{i:04d}.exr'
def picture(i,actor=lead,atmosphere=sky):
    if i>=BLACK:
        return np.zeros((H,W,3),np.uint16)
    p=image_path(i,actor,atmosphere)
    x=readexr(p)
    assert x.shape==(H,W,3) and np.isfinite(x).all(),(p,x.shape)
    z=look(x,i,5 if 841<=i<=1089 else 6)
    assert z.shape==(H,W,3) and np.isfinite(z).all() and np.max(z)>.03,i
    return np.ascontiguousarray(z*65535.+.5,dtype='<u2')
def signature(ids,actor,atmosphere):
    files=[Path(__file__).with_name(k) for k in ['negative.py','printing.py','colour.py']]
    h=hashlib.sha256(b''.join(p.read_bytes() for p in files))
    for i in ids:
        if i>=BLACK:h.update(str(i).encode());continue
        p=image_path(i,actor,atmosphere)
        st=p.stat()
        h.update(f'{p.parent.name}/{p.name} {st.st_size} {st.st_mtime_ns}\n'.encode())
    return h.hexdigest()
def make_plate(target,ids,label,actor=lead,atmosphere=sky,overwrite=False):
    target.parent.mkdir(exist_ok=True,parents=True)
    ids=list(ids);n=len(ids)
    sig=signature(ids,actor,atmosphere)
    qa=F/'work'/'qc'/'FilmOut'/hashlib.sha1(str(target.parent).encode()).hexdigest()[:8]
    qa.mkdir(parents=True,exist_ok=True)
    receipt=qa/(target.stem+'.json')
    if not overwrite and target.exists() and receipt.is_file():
        old=json.loads(receipt.read_text('utf8'))
        if old.get('control')==sig and target.stat().st_size==old.get('size'):
            verified(target,n)
            log('REUSE',target.name,n)
            return
    tmp=target.with_suffix('.partial.mov')
    cmd=FF+['-f','rawvideo','-pix_fmt','rgb48le','-s',f'{W}x{H}','-framerate',str(FPS),'-i','pipe:0',
           '-an']+PRORES+['-metadata','title='+label,'-movflags','+write_colr',str(tmp)]
    tic=time.monotonic()
    samples=[]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            for j,i in enumerate(ids):
                frame=picture(i,actor,atmosphere)
                if j%10==0 or j==n-1:log('PRINT',target.name,j+1,'/',n,'source',i,'sec',round(time.monotonic()-tic,2))
                v=frame[::9,::9,1].astype('f')/65535.
                samples.append([i,*np.round([v.mean(),v.std(),v.max()],6).astype(float).tolist()])
                proc.stdin.write(memoryview(frame).cast('B'))
        finally:proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError(str(tmp))
    verified(tmp,n)
    os.replace(tmp,target)
    receipt.write_text(json.dumps({'control':sig,'size':target.stat().st_size,'lumaG':samples},indent=1),'utf8')
    log('VERIFIED',target.name,n,round(time.monotonic()-tic,1),'seconds')
def stems(dest,mix='M03'):
    src=F/'work'/mix
    target=dest/'Project'/'Sound'
    target.mkdir(parents=True,exist_ok=True)
    m=np.zeros((LAST*(RATE//FPS),2),'f8')
    for name in BANDS+['Master']:
        p=src/(name+'.wav')
        x,sr=sf.read(p)
        assert x.shape==m.shape and sr==RATE and sf.info(p).subtype=='PCM_24',p
        if name=='Master':
            err=np.max(abs(x-m))
            assert err<.000002,(p,err)
            assert np.max(abs(x))<=1
            log('AUDIO',sr,len(x),'residual',err)
        else:m+=x
        shutil.copy2(p,target/p.name)
    shutil.copy2(src/'Session.json',target/'Session.json')
    make(dest/'Captions')
def assemble(dest):
    dest.mkdir(exist_ok=True,parents=True)
    pictures=dest/'Project'/'Picture'
    for code,_,a,b,*_ in CUT:verified(platepath(dest,code),b-a+1)
    playlist=pictures/'Edit.ffconcat'
    playlist.write_text('ffconcat version 1.0\n'+''.join(f"file '{code}.mov'\n" for code,*_ in CUT),'ascii')
    target=dest/MOV
    tmp=dest/(BASE+'.assembling.mov')
    args=FF+['-f','concat','-safe','1','-i',str(playlist),'-i',str(dest/'Project'/'Sound'/'Master.wav'),
             '-map','0:v:0','-map','1:a:0','-map_metadata','-1','-c:v','copy','-c:a','pcm_s24le',
             '-metadata','title='+TITLE,'-metadata:s:a:0','language=eng','-timecode','00:00:00:00',
             '-movflags','+faststart+write_colr','-video_track_timescale','30000']+COLOR+[str(tmp)]
    subprocess.run(args,check=True)
    verified(tmp,LAST,'master')
    os.replace(tmp,target);log('MASTER',target,target.stat().st_size)
def optional_captions(path):
    """Clear track_enabled on the two text tracks, preserving in_movie.
    Some mov muxers enable the first subtitle even when all dispositions
    are unset. Never touch packet data, sizes or media offsets.
    """
    def boxes(f,start,stop):
        i=start
        while i+8<=stop:
            f.seek(i)
            size=int.from_bytes(f.read(4),'big')
            name=f.read(4)
            header=8
            if size==1:
                size=int.from_bytes(f.read(8),'big')
                header=16
            if size==0:size=stop-i
            if size<header or i+size>stop:raise ValueError('Invalid MP4 box')
            yield name,i+header,i+size
            i+=size
        if i!=stop:raise ValueError('Partial MP4 box')
    changed=[]
    with path.open('r+b') as f:
        find=lambda key,a,b:next((i,j) for k,i,j in boxes(f,a,b) if k==key)
        movie=find(b'moov',0,path.stat().st_size)
        for name,lo,hi in boxes(f,*movie):
            if name!=b'trak':continue
            media=find(b'mdia',lo,hi)
            hd,_=find(b'hdlr',*media)
            f.seek(hd+8)
            if f.read(4) not in (b'text',b'sbtl',b'subt'):continue
            tk,_=find(b'tkhd',lo,hi)
            f.seek(tk+3);v=f.read(1)[0]
            changed.append((tk+3,v&254))
        if len(changed)!=2:raise RuntimeError('Expected two MP4 text tracks.')
        for pos,value in changed:
            f.seek(pos);f.write(bytes([value]))
def web(dest,quality=VIEW_CRF):
    target=dest/MP4;tmp=dest/(BASE+'.assembling.mp4')
    args=FF+['-threads','4','-i',str(dest/MOV)]
    for lang in ['en','zh-Hans']:
        args+=['-sub_charenc','UTF-8','-i',str(dest/'Captions'/(BASE+'.'+lang+'.srt'))]
    args+=['-map','0:v:0','-map','0:a:0','-map','1:s:0','-map','2:s:0','-map_metadata','-1',
        '-vf','zscale=min=bt709:m=bt709:rin=limited:r=limited:cin=left:c=left:d=error_diffusion,format=yuv420p',
        '-c:v','libx264','-profile:v','high','-preset','slow','-crf',str(quality),
        '-threads:v','7','-x264-params','aq-mode=3:aq-strength=0.88:qcomp=0.68:deblock=-1,-1:keyint=60:min-keyint=12',
        '-force_key_frames',','.join(f'{(r[2]-1)/FPS:.6f}' for r in CUT[1:]),
        '-c:a','aac','-b:a','320k','-ar','48000','-c:s','mov_text',
        '-disposition:s:0','0','-disposition:s:1','0','-metadata','title='+TITLE,
        '-metadata:s:a:0','language=eng','-metadata:s:s:0','language=eng',
        '-metadata:s:s:0','handler_name=English','-metadata:s:s:1','language=zho',
        '-metadata:s:s:1','handler_name=简体中文','-fps_mode','passthrough',
        '-write_tmcd','0','-movflags','+faststart+write_colr','-video_track_timescale','30000']+COLOR+[str(tmp)]
    subprocess.run(args,check=True)
    optional_captions(tmp)
    verified(tmp,LAST,'web')
    os.replace(tmp,target);log('VIEWING COPY',target,target.stat().st_size)
def main():
    q=argparse.ArgumentParser()
    q.add_argument('--shots',nargs='+',choices=['all']+[u[0] for u in CUT],default=[])
    q.add_argument('--lead',default=lead);q.add_argument('--sky',default=sky)
    q.add_argument('--dest',type=Path,default=OUT)
    q.add_argument('--quality',type=int,default=VIEW_CRF)
    q.add_argument('--mix',default='M03')
    for opt in ['overwrite','stems','assemble','web']:
        q.add_argument('--'+opt,action='store_true')
    a=q.parse_args()
    dest=a.dest.resolve()
    if a.stems:stems(dest,a.mix)
    for code,title,i,j,*_ in CUT:
        if code in a.shots or 'all' in a.shots:
            make_plate(platepath(dest,code),range(i,j+1),code+' / '+title,a.lead,a.sky,a.overwrite)
    if a.assemble:assemble(dest)
    if a.web:web(dest,a.quality)
if __name__=='__main__':main()
