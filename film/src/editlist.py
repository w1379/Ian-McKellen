"""Edit decision list. 30 fps non-drop. Picture 1 starts at 00:00:00:00."""
from pathlib import Path
import argparse,csv
F=Path(__file__).resolve().parents[1]
TITLE='Magneto — The Iron Ring'
BASE='The_Iron_Ring'
W,H=2560,1072
FPS=30
RATE=48000
LAST=1500
BLACK=1432
# shot, title, first frame, last frame (both inclusive), focal length, unit
CUT=[
 ('A','Wooden pieces',1,211,108,'Waverley'),
 ('B','Forty minutes',212,343,54,'Waverley'),
 ('C','Please',344,665,72,'Waverley'),
 ('D','Above the city',666,840,66,'Waverley'),
 ('E1','From the station',841,974,22.7,'Passage'),
 ('E2','The second Atlantic',975,1089,56.1,'Passage'),
 ('F','That ring',1090,1279,76,'Waverley'),
 ('G','Good',1280,1431,85,'Waverley'),
 ('Tail','Resonance',1432,1500,0,'Black')]
# times are zero-based / frames in, end-exclusive. The last word is only
# unveiled at its own onset, even if subtitles are switched on.
DIALOGUE=[
 (8,84,'Charles','We’re using the wooden pieces tonight, Erik.','今晚我们用木制棋子，埃里克。'),
 (91,126,'Erik','Oh, Charles.','噢，查尔斯。'),
 (132,208,'Erik','All I did was put the pieces back in the box.','我只是把棋子收回盒子里而已。'),
 (215,255,'Charles','I was still thinking.','我当时还在思考呢。'),
 (262,327,'Erik','For forty minutes.','你已经想了四十分钟了。'),
 (411,432,'Charles','Erik…','埃里克……'),
 (433,486,'Charles','Please tell me that’s you.','拜托，告诉我那是你干的。'),
 (514,606,'Erik','You’ll have to be a little more specific, Charles.','查尔斯，你得说得具体一点。'),
 (628,657,'Charles','Look up.','抬头。'),
 (1116,1150,'Erik','Charles…','查尔斯……'),
 (1160,1199,'Erik','That ring.','那个圆环。'),
 (1224,1274,'Erik','How much of it is metal?','它有多少是金属做的？'),
 (1290,1322,'Charles','All of it.','全部。'),
 (1359,1385,'Erik','Oh.','噢。'),
 (1388,1421,'Erik','Good.','那就好。')]
def stamp(i,sub=False):
    f=i%30
    s=i//30%60
    m=i//1800%60
    h=i//108000
    return f'{h:02d}:{m:02d}:{s:02d}'+(f',{round(f*1000/30):03d}' if sub else f':{f:02d}')
def make(folder):
    folder.mkdir(parents=True,exist_ok=True)
    assert [i for _,_,a,b,_,_ in CUT for i in range(a,b+1)]==list(range(1,LAST+1))
    assert all(0<=a<b<BLACK and (i==0 or DIALOGUE[i-1][1]<a) for i,(a,b,*_) in enumerate(DIALOGUE))
    for j,lang in [(3,'en'),(4,'zh-Hans')]:
        text=''.join(f'{i}\n{stamp(r[0],True)} --> {stamp(r[1],True)}\n{r[j]}\n\n' for i,r in enumerate(DIALOGUE,1))
        (folder/f'{BASE}.{lang}.srt').write_text(text,encoding='utf8')
    with (folder/'Picture.csv').open('w',encoding='utf-8-sig',newline='') as file:
        out=csv.writer(file)
        out.writerow(['Shot','Name','Blender in','Blender last','Frames','TC in','TC out','Lens (mm)','Unit'])
        for tag,name,a,b,lens,unit in CUT:
            out.writerow([tag,name,a,b,b-a+1,stamp(a-1),stamp(b),lens or '',unit])
    with (folder/'Dialogue.csv').open('w',encoding='utf-8-sig',newline='') as file:
        out=csv.writer(file)
        out.writerow(['TC in','TC out','Speaker','English','简体中文'])
        for a,b,name,en,zh in DIALOGUE:out.writerow([stamp(a),stamp(b),name,en,zh])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dest',type=Path,default=F/'masters'/'Captions')
    make(p.parse_args().dest)
