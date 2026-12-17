"""Select full-resolution portraits and frame-accurate, textless film stills."""
from pathlib import Path
import argparse,shutil,subprocess
from PIL import Image

HERE = Path(__file__).resolve().parent
FILM = HERE.parent
ROOT = FILM.parent
PLATES = ['Crown','Listen','Resolve','Study','Gaze','Neutral','Clay','Front','Profile','Reverse',
          'Smile','Reverie','Laugh','Speech','Blend','Wry','Regard','Still','Wrath','Above','Joy','Foundry']
STUDIES = ['22_Foundry_Clay','Sovereign','Portico']
FRAMES = [(1,'Wooden_pieces'),(336,'Forty_minutes'),(518,'Please'),(825,'Look_up'),
          (949,'Waverley'),(1075,'Atlantic'),(1157,'That_ring'),(1430,'Good')]
FF = ['ffmpeg','-nostdin','-v','error','-y','-filter_threads','2','-threads','2']

def jpeg(args,source,dest,skip=0):
    command = FF+args+['-i',str(source),'-map','0:v:0','-frames:v','1']
    filters = (f'trim=start_frame={skip},scale=in_color_matrix=bt709:in_range=limited:out_color_matrix=bt601:out_range=full,'
               if args else 'scale=out_color_matrix=bt601:out_range=full,')
    for quality in (2,3,4):
        subprocess.run(command+['-vf',filters+'format=yuvj444p','-q:v',str(quality),'-threads','2',
                                '-huffman','optimal','-update','1',str(dest)],check=True)
        if dest.stat().st_size < 4_780_000:break
    with Image.open(dest) as proof:
        w,h=proof.size
        proof.verify()
    print(dest.name,w,h,dest.stat().st_size,flush=True)

def print_photos(src,extra,master,dest,partial=False):
    orig=dest/'Originals'
    photos=dest/'Stills'
    screen=dest/'Film_Frames'
    for d in [orig,photos,screen]:d.mkdir(parents=True,exist_ok=True)
    names=[f'{i:02d}_{name}' for i,name in enumerate(PLATES,1)] + STUDIES
    for j,name in enumerate(names):
        p=(src if j<15 else extra)/(name+'.png')
        if not p.exists() and partial:continue
        if p.resolve()!=(orig/p.name).resolve():shutil.copyfile(p,orig/p.name)
        export=photos/(name+'.jpg')
        if partial and export.is_file():continue
        jpeg([],p,export)
    for frame,title in FRAMES:
        export=screen/(f'{frame:04d}_{title}.jpg')
        if partial and export.is_file():continue
        sec,skip=divmod(frame-1,30)
        jpeg(['-ss',str(sec)],master/'The_Iron_Ring_HQ.mov',export,skip)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src',type=Path,default=ROOT/'deliver/Plates')
    p.add_argument('--extra',type=Path,default=FILM/'work/Press/Still')
    p.add_argument('--master',type=Path,default=FILM/'masters')
    p.add_argument('--dest',type=Path,default=FILM/'share')
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    print_photos(a.src,a.extra,a.master,a.dest,a.partial)
