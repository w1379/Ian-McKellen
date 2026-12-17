"""Build the two thumbnail layouts from the three studio exposures using FFmpeg."""
from pathlib import Path
import subprocess, argparse

FILM = Path(__file__).resolve().parents[1]
# Both eyes, the lower helmet returns and the small clay study must clear the
# platform time badge. The two studio gates were photographed independently.
LAYOUTS = [
    ('16x9', 'Sovereign', 2560, 0, 576, 96, 158),
    ('4x3', 'Portico', 1920, 316, 442, 72, 155),
]

def build(stills, dest):
    dest.mkdir(exist_ok=True, parents=True)
    for aspect, sitter, width, crop, inset, right, floor in LAYOUTS:
        paper = dest / ('Cover_' + aspect + '.jpg')
        fg = stills / '22_Foundry_Clay.png'
        bg = stills / (sitter + '.png')
        filters = (
            f'[0:v]scale=2560:1440:flags=lanczos,setsar=1,crop={width}:1440:{crop}:0,format=rgb24[b];'
            f'[1:v]scale={inset}:-1:flags=lanczos,setsar=1,format=rgba,'
            f'pad=iw+6:ih+6:3:3:color=0xbab2a4@0.86[p];'
            f'[b][p]overlay=W-w-{right}:H-h-{floor}:format=rgb,'
            'scale=out_color_matrix=bt601:out_range=full,format=yuvj444p')
        ff = ['ffmpeg', '-hide_banner', '-v', 'error', '-y', '-filter_complex_threads', '3',
              '-i', str(bg), '-i', str(fg), '-filter_complex', filters, '-frames:v', '1',
              '-q:v', '2', '-huffman', 'optimal', '-update', '1', str(paper)]
        subprocess.run(ff, check=True)
        print(aspect, paper.name, paper.stat().st_size)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stills', type=Path, default=FILM / 'work/Press/Still')
    p.add_argument('--out', type=Path, default=FILM / 'share/Bilibili')
    a = p.parse_args()
    build(a.stills, a.out)
