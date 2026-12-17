"""Create the compressed README plates from finished shots and unretouched portraits."""
from pathlib import Path
import argparse
import subprocess

ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT / 'docs/gallery'
PORTRAITS = {
    'foundry': ('22_Foundry', 1440), 'sculpt': ('22_Foundry_Clay', 1360),
    'wry': ('16_Wry', 1200), 'above': ('20_Above', 1200), 'regard': ('17_Regard', 1200),
    'listen': ('02_Listen', 1200),
    'wrath': ('19_Wrath', 1200), 'joy': ('21_Joy', 1200), 'still': ('18_Still', 1200),
}

def write(source, name, width, frame=None):
    command = ['ffmpeg','-v','error','-y','-threads','2','-filter_threads','2']
    filters = ''
    if frame is not None:
        sec,skip=divmod(frame-1,30)
        command += ['-ss',str(sec)]
        filters += f'trim=start_frame={skip},'
    if name == 'listen':
        filters += 'crop=ih*4/5:ih:(iw-ow)*0.94:0,'
    filters += f'scale={width}:-2:flags=lanczos'
    if frame is not None:
        filters += ':in_color_matrix=bt709:in_range=limited:out_color_matrix=bt601:out_range=limited'
    output = GALLERY/(name+'.webp')
    command += ['-i',str(source),'-map','0:v:0','-frames:v','1','-vf',filters+',format=yuv420p',
                '-c:v','libwebp','-quality','94','-compression_level','5',str(output)]
    subprocess.run(command,check=True)
    print(output.name,output.stat().st_size,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stills',type=Path,default=ROOT/'film/work/Press/Still')
    p.add_argument('--master',type=Path,default=ROOT/'film/masters/The_Iron_Ring_HQ.mov')
    p.add_argument('--edition',type=Path,default=ROOT/'film/share/X/The_Iron_Ring_EN.mp4')
    p.add_argument('--only',choices=['portraits','film','pair'])
    a=p.parse_args()
    GALLERY.mkdir(exist_ok=True,parents=True)
    if a.only in (None,'portraits'):
        for short,(key,w) in PORTRAITS.items():
            write(a.stills/(key+'.png'),short,w)
    if a.only in (None,'film'):
        write(a.master,'bridge',1920,1)
        write(a.master,'earth',1920,1075)
    if a.only in (None,'pair'):
        write(a.edition,'performance',1920,1770)
