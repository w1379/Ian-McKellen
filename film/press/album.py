"""Write a portable index. Only relative paths, the release pictures and local video are used."""
from pathlib import Path
from PIL import Image
import json, argparse

HERE = Path(__file__).resolve().parent
CHOICE = [
    ('16_Wry','侧笑'),('20_Above','仰望'),('17_Regard','回望'),
    ('19_Wrath','怒意'),('18_Still','闭目'),('21_Joy','笑意'),
]
OLD = [
    ('01_Crown','抗争'),('02_Listen','倾听'),('03_Resolve','决意'),
    ('04_Study','凝视'),('05_Gaze','眼神'),('06_Neutral','中性'),
    ('07_Clay','灰模'),('08_Front','正面'),('09_Profile','侧面'),
    ('10_Reverse','反侧'),('11_Smile','微笑'),('12_Reverie','沉思'),
    ('13_Laugh','大笑'),('14_Speech','发音'),('15_Blend','决意与倾听'),
]
FILM = [
    ('0001_Wooden_pieces','木棋'),('0336_Forty_minutes','四十分钟'),
    ('0518_Please','告诉我那是你'),('0825_Look_up','抬头'),
    ('0949_Waverley','韦弗利桥'),('1075_Atlantic','另一个大西洋'),
    ('1157_That_ring','那个圆环'),('1430_Good','那就好'),
]
SECTIONS = [
    ('covers','Bilibili',[('Cover_16x9','横版封面 · 16∶9'),('Cover_4x3','标准封面 · 4∶3')]),
    ('portraits','Stills',CHOICE),
    ('wide','Stills',[('Sovereign','近景 · 净版'),('Portico','远景 · 净版')]),
    ('studies','Stills',[('22_Foundry','重拍'),('22_Foundry_Clay','灰模')]),
    ('stills','Film_Frames',FILM),
    ('archive','Stills',OLD),
]

def index(root):
    rows = []
    for group,folder,items in SECTIONS:
        for key,label in items:
            jpg = folder+'/'+key+'.jpg'
            png = 'Originals/'+key+'.png' if folder=='Stills' else None
            with Image.open(root/jpg) as image:
                w,h=image.size
                image.verify()
            if png:
                with Image.open(root/png) as image:
                    if image.size != (w,h):
                        raise ValueError('Size mismatch for '+key)
                    image.verify()
            rows.append(dict(group=group,jpg=jpg,png=png,name=label,w=w,h=h,key=key))
    tpl=(HERE/'album.html').read_text('utf-8')
    data=json.dumps(rows,ensure_ascii=False,indent=1)
    out=root/'index.html'
    out.write_text(tpl.replace('/*PHOTOGRAPHS*/[]',data),encoding='utf-8')
    print(out,len(rows),'photographs')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=HERE.parent/'share')
    index(p.parse_args().dest)
