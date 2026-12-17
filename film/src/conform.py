"""Conform the graded negatives, the nine clips and the two viewing masters.

Checks decode, colour metadata, times, sound, caption extraction, the Blender
re-opened edit and the relationship of each shot to the uncut camera originals.
Run after rebuild.py edit, with the original linear EXRs still on disk.
"""
from pathlib import Path
from fractions import Fraction
import argparse, hashlib, subprocess, json, re
import soundfile as sf
import numpy as np, cv2 as cv
from scipy.signal import correlate
import audit
from editlist import DIALOGUE
from printing import OUT, FF, MOV, MP4, W, H, F, FPS, RATE, LAST, BASE, BLACK, CUT, BANDS
from printing import picture, platepath, verified, log
QC=F/'work'/'qc'
SAMPLES=LAST*RATE//FPS
ANCHORS=sorted({i for code,_,a,b,*_ in CUT for i in [a,b]}|{94,136,273,355,555,694,752,911,1030,1244,1364,1392})
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def ff(*args):
    return subprocess.check_output(FF+list(map(str,args)))
def packets(path,count,db,match=True):
    v=next(q for q in db['streams'] if q['codec_type']=='video')
    ticks=Fraction(1,FPS)/Fraction(v['time_base'])
    assert ticks.denominator==1
    scan=['ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_data_hash','sha256',
          '-show_entries','packet=pts,duration,data_hash','-of','json',str(path)]
    table=json.loads(subprocess.check_output(scan))['packets']
    assert len(table)==count and all(int(q['duration'])==ticks for q in table)
    ordered=sorted(table,key=lambda x:int(x['pts']))
    assert all(int(q['pts'])==j*ticks for j,q in enumerate(ordered)),path
    return [w['data_hash'] for w in ordered] if match else []
def proof_decoded(path):
    # Select frames by decoded ordinal. A decode error elsewhere is also fatal.
    expr='+'.join(f'eq(n,{i-1})' for i in ANCHORS)
    filters=f"select='{expr}',zscale=min=bt709:m=gbr:rin=limited:r=full:cin=left,format=gbrp16le"
    cmd=FF+['-threads','4','-xerror','-i',str(path),'-map','0:v:0','-vf',filters,
            '-fps_mode','passthrough','-threads:v','2','-f','rawvideo','-pix_fmt','rgb48le','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        try:
            for i in ANCHORS:
                raw=proc.stdout.read(H*W*6)
                assert len(raw)==H*W*6,(path,i,len(raw))
                yield i,np.frombuffer(raw,'<u2').reshape(H,W,3)
            assert proc.stdout.read(1)==b''
        finally:
            proc.stdout.close()
        if proc.wait():raise RuntimeError('Decode error in '+str(path))
def delta(a,b):
    x=(a.astype('f')-b.astype('f'))/np.float32(257.)
    y=cv.transform(x,np.array([[.2126,.7152,.0722]],'f'))
    return dict(rgb_rms=round(float(np.sqrt(np.mean(x*x))),4),
                Y_rms=round(float(np.sqrt(np.mean(y*y))),4),
                rgb_bias=[round(float(v),4)for v in cv.mean(x)[:3]])
def images(dest,readback):
    header={}
    for code,title,a,b,*_ in CUT:
        path=platepath(dest,code)
        db=verified(path,b-a+1)
        header[code]=packets(path,b-a+1,db)
    expected=[item for shot in header.values() for item in shot]
    log('CHECKING PRORES PACKETS',len(expected))
    for path,kind in [(dest/MOV,'master'),(dest/MP4,'web')]:
        h=packets(path,LAST,verified(path,LAST,kind),kind=='master')
        if kind=='master':
            assert h==expected,'Picture mismatch in the lossless assembly'
            assert len(set(h[:BLACK-1]))==BLACK-1,'Duplicate picture inside programme'
            assert len(set(h[BLACK-1:]))==1,'Inconsistent black'
    result={}
    starts={a for _,_,a,*_ in CUT}
    for (i,p),(j,q) in zip(proof_decoded(dest/MOV),proof_decoded(dest/MP4),strict=True):
        assert i==j
        base=picture(i)
        row=dict(master=delta(p,base),web=delta(q,base))
        if i in starts:
            src=readback/f'f{i:04d}.png'
            b=cv.imread(str(src),cv.IMREAD_UNCHANGED)
            assert b is not None and b.shape[:2]==(H,W) and b.dtype==np.uint16,src
            row['edit']=delta(b[:,:,:3][:,:,::-1],p)
        if i>=BLACK:assert p.max()<512 and q.max()<512
        for k,limit in [('master',2.3),('web',4.),('edit',2.7)]:
            if k not in row:continue
            r=row[k]
            assert r['Y_rms']<limit and max(abs(c)for c in r['rgb_bias'])<1.7,(i,k,r)
        result[i]=row
        log('COLOUR',i,'Y rms',*(w['Y_rms']for w in row.values()))
    return dict(verified_packets=len(expected),reference_frames=result)
def timings(reference,decoded):
    rows=[]
    for t in [.3,3.2,9.1,14.4,17.7,21,24,31,34,37.5,41,43,45.2,48.4]:
        j=round(t*RATE)
        # Restrict the search to within 100 ms of the edit, both channels.
        a=reference[j:j+RATE].mean(1)
        b=decoded[j-4800:j+RATE+4800].mean(1)
        score=correlate(b,a,mode='valid',method='fft')
        peak=int(np.argmax(score))
        rho=float(score[peak]/(np.linalg.norm(a)*np.linalg.norm(b[peak:peak+len(a)])))
        rows.append(dict(t=t,lag_samples=peak-4800,correlation=round(rho,7)))
    return rows
def meter(path):
    args=['ffmpeg','-hide_banner','-nostdin','-nostats','-v','info','-i',str(path),'-vn','-map','0:a:0',
          '-af','loudnorm=I=-19:TP=-1.0:LRA=12:print_format=json','-f','null','-']
    p=subprocess.run(args,check=True,stderr=subprocess.PIPE)
    text=p.stderr.decode('utf8','replace')
    data=json.loads(text[text.rfind('{'):text.rfind('}')+1])
    return dict(LUFS=float(data['input_i']),dBTP=float(data['input_tp']),LRA=float(data['input_lra']))
def sound(dest,readback):
    root=dest/'Project'/'Sound'
    ref,sr=sf.read(root/'Master.wav')
    assert sr==RATE and ref.shape==(SAMPLES,2)
    total=np.zeros_like(ref)
    for name in BANDS:
        path=root/(name+'.wav')
        x,sr=sf.read(path)
        assert sr==RATE and x.shape==ref.shape and sf.info(path).subtype=='PCM_24',name
        total+=x
    b,sr=sf.read(readback/'Mix.wav')
    assert sr==RATE and len(b)>=SAMPLES and len(b)<SAMPLES+2048
    stem_error=float(abs(total-ref).max())
    mix_error=float(abs(ref-b[:SAMPLES]).max())
    assert stem_error<.000002 and mix_error<.000002,(stem_error,mix_error)
    data=dict(samples=SAMPLES,rate=RATE,stems=len(BANDS),stems_max_error=stem_error,
              edit_max_error=mix_error,unused_end_samples=len(b)-SAMPLES)
    for key in [MOV,MP4]:
        path=dest/key
        buf=ff('-xerror','-i',path,'-map','0:a:0','-vn','-f','f32le','-')
        x=np.frombuffer(buf,'<f4').reshape(-1,2)
        assert SAMPLES<=len(x)<SAMPLES+1024
        if key==MOV:assert len(x)==SAMPLES and np.array_equal(ref,x)
        measured=meter(path)
        offsets=timings(ref,x)
        assert max(abs(r['lag_samples'])for r in offsets)<=2 and min(r['correlation']for r in offsets)>.985,offsets
        assert abs(measured['LUFS']+19)<.42 and measured['dBTP']<-.3,measured
        data[key]=dict(**measured,checks=offsets)
        log('SOUND',key,measured,'delay',[q['lag_samples']for q in offsets])
    return data
def captions(dest):
    result={}
    for idx,lang in enumerate(['en','zh-Hans']):
        ref=(dest/'Captions'/(BASE+'.'+lang+'.srt')).read_text('utf-8-sig').strip()
        raw=ff('-i',dest/MP4,'-map',f'0:s:{idx}','-c:s','srt','-f','srt','-').decode('utf-8-sig')
        def table(s):
            rows=re.split(r'\n{2,}',s.replace('\r','').strip())
            return [r.split('\n',1)[1].strip() for r in rows]
        assert table(raw)==table(ref) and len(table(ref))==len(DIALOGUE),lang
        result[lang]=len(table(ref))
    return result
def motion(dest):
    rec=audit.track(audit.read(dest/MP4),'Continuity')
    shots={}
    for tag,_,a,b,*_ in CUT:
        r=rec[str(a)]
        hold=[i for i,v in r.items() if v[6]==0.]
        if a<BLACK:assert not hold,(tag,hold)
        else:assert len(hold)==b-a
        shots[tag]={'from':a,'to':b,'holds':len(hold),'max_mean_residual':max(q[0]for q in r.values())}
    return shots
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dest',type=Path,default=OUT)
    p.add_argument('--readback',type=Path,default=QC/'Edit')
    a=p.parse_args()
    dest=a.dest.resolve()
    info=dict(frames=LAST,fps=FPS,size=[W,H],first_black=BLACK)
    info['captions']=captions(dest)
    info['sound']=sound(dest,a.readback)
    info['picture']=images(dest,a.readback)
    info['shots']=motion(dest)
    info['sha256']={f:digest(dest/f)for f in [MOV,MP4]}
    (dest/'Verification.json').write_text(json.dumps(info,indent=2),'utf8')
    log('CONFORM OK',LAST,info['sha256'])
if __name__=='__main__':main()
