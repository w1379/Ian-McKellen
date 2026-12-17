"""Typeset one language at a time, using the same integer frame numbers as the audio."""
from pathlib import Path
import argparse, sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'src'))
from editlist import DIALOGUE, LAST
from takes import CUT, N

FORMATS = {
    'Bilibili': (4, 'ForthHan', 82, ('渲染成片', '动态灰模')),
    'X': (3, 'ForthLatin', 85, ('FINAL RENDER', 'CLAY PASS')),
}

def timecode(frame):
    # Both ASS endpoints fall after the preceding frame but never after the intended one.
    cs = max(0, (frame * 100 - 1) // 30)
    return f'{cs//360000}:{cs//6000%60:02d}:{cs//100%60:02d}.{cs%100:02d}'

def cues(lang):
    col = FORMATS[lang][0]
    for line in DIALOGUE:
        yield line[0], line[1], line[col]
    position = LAST
    for _, first, last, _ in CUT:
        start = first - 1
        for line in DIALOGUE:
            if line[2] == 'Erik' and start <= line[0] < last:
                yield (position + line[0] - start, position + min(line[1], last) - start, line[col])
        position += last - start
    assert position == LAST + N

def write(lang, dest=None):
    _, font, size, labels = FORMATS[lang]
    dest = dest or HERE.parent / 'work/Press/Titles'
    dest.mkdir(exist_ok=True, parents=True)
    out = dest / (lang + '.ass')
    rows = [
        '[Script Info]', 'Title: The Iron Ring', 'ScriptType: v4.00+',
        'PlayResX: 2560', 'PlayResY: 1072', 'YCbCr Matrix: TV.709',
        'WrapStyle: 2', 'ScaledBorderAndShadow: yes', '',
        '[V4+ Styles]',
        'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, '
        'Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, '
        'Alignment, MarginL, MarginR, MarginV, Encoding',
        f'Style: Words,{font},{size},&H00F0F4F6,&H00F0F4F6,&H3813100F,&H8C070607,0,0,0,0,100,100,0.35,0,1,2.35,1.35,2,96,96,56,1',
        f'Style: Label,{font},44,&H0FF0F2F3,&H00F0F2F3,&H5D120E0D,&H80070607,0,0,0,0,100,100,3.8,0,1,1.1,1.15,7,0,0,0,1',
        '', '[Events]', 'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
    ]
    def line(a,b,kind,txt,layer):
        rows.append(f'Dialogue: {layer},{timecode(a)},{timecode(b)},{kind},,0,0,0,,{txt}')
    for a,b,text in cues(lang):
        # Set off the lines from the road and skin with a diffuse backing, not a bar.
        line(a,b,'Words',r'{\1a&HFF&\3c&H050506&\3a&H6A&\shad0\bord5.5\blur8}'+text,0)
        line(a,b,'Words',r'{\blur0.52}'+text,1)
    for x,title in zip((67,1347),labels):
        line(LAST, LAST + N, 'Label',
             '{' + rf'\pos({x},50)\fad(310,350)\blur0.68' + '}' + title,1)
    out.write_text('\n'.join(rows)+'\n',encoding='utf-8-sig')
    return out

if __name__ == '__main__':
    for platform in FORMATS:
        print(write(platform))
