"""Finish both platform editions from the clean master and untextured exposures.

No camera interpolation or source-image synthesis. The left half of a pair is
an exact crop of the master. The right comes from the same gate in clay.py.
"""
from pathlib import Path
import argparse, json, os, subprocess
from fractions import Fraction
import encore
import titles
from takes import CUT, N
from editlist import CUT as FEATURE, LAST

HERE = Path(__file__).resolve().parent
FILM = HERE.parent
MEDIA = FILM / 'work/Press'
FF = ['ffmpeg', '-nostdin', '-hide_banner', '-y', '-loglevel', 'error', '-filter_complex_threads', '4']
COLOR = ['-color_range', 'tv', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709']
EDITIONS = {
    'Bilibili': ('The_Iron_Ring_ZH.mp4', 2560, 1072, '12', '48M', '44M'),
    'X': ('The_Iron_Ring_EN.mp4', 1920, 804, '12', '22M', '2400k'),
}

def inspect(movie):
    return json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams',
                                              '-show_format', '-of', 'json', str(movie)]))

def validate(movie, w, h, count=LAST + N):
    info = inspect(movie)
    video, audio = info['streams']
    assert [video['codec_name'], audio['codec_name']] == ['h264','aac']
    assert video['width'] == w and video['height'] == h and video['pix_fmt'] == 'yuv420p'
    assert video['color_space'] == video['color_transfer'] == video['color_primaries'] == 'bt709'
    assert Fraction(video['avg_frame_rate']) == 30 and int(video['nb_frames']) == count
    assert int(audio['sample_rate']) == 48000 and audio['channels'] == 2
    assert abs(float(audio['duration']) - count / 30) < .001
    assert float(video['start_time']) == float(audio['start_time']) == 0
    if w == 1920:
        assert int(info['format']['bit_rate']) < 25_000_000 and movie.stat().st_size < 512_000_000

def tail_args(master, clay, take, idx):
    name, a, b, x = take
    seconds, skip = divmod(a-1,30)
    n = b-a+1
    # Integer-second seeks keep the decoder's cut independent of rounding
    # a fractional timestamp at a 30 fps edit point.
    inputs = ['-threads','2','-ss',str(seconds),'-t',f'{(skip+n)/30:.8f}','-i',str(master),
              '-threads','2','-framerate','30','-start_number',str(a),'-start_number_range','1',
              '-t',f'{n/30:.8f}','-i',str(clay/'%04d.png')]
    # Some FFmpeg builds calculate a byte offset halfway through the first
    # 10-bit U/V sample on an odd 4:2:2 crop. Expand chroma before cropping
    # that gate, preserving the actual horizontal origin of the camera.
    crop = f'crop=1280:1072:{x}:0:exact=1'
    if x % 2:
        crop = ('zscale=cin=left:c=center,format=yuv444p10le,' + crop +
                ',zscale=cin=center:c=left,format=yuv422p10le')
    parts = [
        f'[{idx}:v]trim=start_frame={skip}:end_frame={skip+n},settb=1/30,setpts=N,'
        f'{crop},setsar=1[l{name}]',
        f'[{idx+1}:v]trim=end_frame={n},settb=1/30,setpts=N,format=gbrp16le,'
        'zscale=min=gbr:m=bt709:rin=full:r=limited:cin=center:c=left:d=error_diffusion,'
        f'format=yuv422p10le,setsar=1[r{name}]',
        f'[l{name}][r{name}]hstack=inputs=2:shortest=1,settb=1/30,setpts=N[p{name}]'
    ]
    return inputs, parts

def print_filter(platform, w, h):
    titles.write(platform)
    return (f'zscale=w={w}:h={h}:filter=lanczos:min=bt709:m=bt709:rin=limited:r=limited:'
            'cin=left:c=left:d=error_diffusion,format=yuv420p,setsar=1,'
            f'ass=filename=../work/Press/Titles/{platform}.ass:fontsdir=type/ttf')

def write(platform, source, dest, clay, room, preview=False):
    filename,w,h,crf,ceiling,buffer = EDITIONS[platform]
    master=source/'The_Iron_Ring_HQ.mov'
    v=inspect(master)['streams'][0]
    if (v['width'],v['height'],v['pix_fmt'],int(v['nb_frames'])) != (2560,1072,'yuv422p10le',LAST):
        raise ValueError('A 1500-frame 10-bit ProRes master is required.')
    takes = CUT if not preview else [('A',55,144,CUT[0][3])]
    count=sum(b-a+1 for _,a,b,_ in takes)
    plates=[clay/f'{i:04d}.png' for _,a,b,_ in takes for i in range(a,b+1)]
    for image in plates:
        with image.open('rb') as src:
            src.seek(-8,2)
            if src.read(4)!=b'IEND':
                raise ValueError(f'Incomplete clay exposure {image.name}')
    output = (dest/platform/filename if not preview else MEDIA/('Proof_'+platform+'.mp4'))
    output.parent.mkdir(exist_ok=True,parents=True)
    tmp = output.with_suffix('.tmp.mp4')
    graph=[]
    command=FF.copy()
    if not preview:
        command+=['-threads','4','-i',str(master)]
        graph+=['[0:v]trim=end_frame=1500,settb=1/30,setpts=N,setsar=1[main]']
    command+=['-i',str(room)]
    keys=[r[2]-1 for r in FEATURE] if not preview else [0]
    cursor=LAST if not preview else 0
    for j,entry in enumerate(takes):
        args,layers=tail_args(master,clay,entry,(1 if preview else 2)+2*j)
        command+=args
        graph+=layers
        keys.append(cursor)
        cursor+=entry[2]-entry[1]+1
    join=''.join('[p'+t[0]+']' for t in takes)
    graph+=[join+f'concat=n={len(takes)}:v=1:a=0,settb=1/30,setpts=N,fade=t=in:s=0:n=6,'
            + ('null' if preview else f'fade=t=out:s={count-11}:n=10')+'[diptych]']
    vf=print_filter(platform,w,h)
    if preview:
        graph += [f'[diptych]settb=1/30,setpts=N+{LAST},{vf},setpts=N[out]',
                  f'[0:a]atrim=end_sample={count*1600},asetpts=PTS-STARTPTS[sound]']
    else:
        graph += [f'[main][diptych]concat=n=2:v=1:a=0,settb=1/30,setpts=N,{vf}[out]',
                  '[0:a][1:a]concat=n=2:v=0:a=1[sound]']
    command+=['-filter_complex',';'.join(graph),'-map','[out]','-map','[sound]',
              '-map_metadata','-1','-map_chapters','-1','-metadata','title=Magneto — The Iron Ring',
              '-metadata:s:a:0','language=eng','-c:v','libx264','-profile:v','high',
              '-preset','medium' if preview else 'slow','-crf',crf,'-pix_fmt','yuv420p',
              '-maxrate',ceiling,'-bufsize',buffer,'-threads:v','7',
              '-x264-params','aq-mode=3:aq-strength=0.88:qcomp=0.68:deblock=-1,-1:keyint=60:min-keyint=12',
              '-force_key_frames',','.join(f'{k/30:.7f}' for k in sorted(set(keys))),
              '-c:a','aac','-b:a','320k','-ar','48000','-ac','2',
              '-fps_mode','passthrough','-write_tmcd','0','-movflags','+faststart+write_colr',
              '-video_track_timescale','30000']+COLOR+[str(tmp)]
    print('Encode',output.name,flush=True)
    subprocess.run(command,cwd=HERE,check=True)
    validate(tmp,w,h,count if preview else count+LAST)
    os.replace(tmp,output)
    print('Finished',output.name,output.stat().st_size,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=FILM/'masters')
    p.add_argument('--dest',type=Path,default=FILM/'share')
    p.add_argument('--clay',type=Path,default=MEDIA/'Clay')
    p.add_argument('--only',choices=EDITIONS)
    p.add_argument('--preview',action='store_true',help='A three-second proof from the first pair.')
    a=p.parse_args()
    src=a.source.resolve()
    audio=encore.build(src/'Project'/'Sound',MEDIA/'Sound'/'room.wav')
    for platform in ([a.only] if a.only else EDITIONS):
        write(platform,src,a.dest.resolve(),a.clay.resolve(),audio,a.preview)

if __name__=='__main__':
    main()
