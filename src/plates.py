"""Independent photographs of a single saved sculpture.
No camera reprojection, 2D warping, retouching or post-production."""
from pathlib import Path
import sys,bpy,argparse,time
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import studio as st,cinematography as film,controls,sittings
S=st.SCN
# Names are stable. The first column selects the project, the next three
# set the light rig, expression and physical lens. Width and sample caps
# are per still, with any additional offsets given to the same controls.
catalog={
 '01_Crown':('color','forge','defiance','crown',2400,192),
 '02_Listen':('color','veranda','listen','portrait',2560,224),
 '03_Resolve':('color','slate','resolve','witness',2200,200,
        {'LidLift.R':.16,'LidLift.L':.21,'Blink.R':-.03,'Blink.L':-.03}),
 '04_Study':('color','silver','study','board',2020,176),
 '05_Gaze':('color','forge','defiance','sight',2560,232),
 '06_Neutral':('color','window','rest','vigil',1800,144),
 '07_Clay':('clay','atelier','rest','vigil',1800,112),
 '08_Front':('clay','atelier','rest','frontal',1540,96),
 '09_Profile':('clay','soft','rest','profile',1560,96),
 '10_Reverse':('clay','rake','rest','right',1560,96),
 '11_Smile':('color','noon','sun','sun',1480,132),
 '12_Reverie':('color','hearth','grief','warm',1480,132),
 '13_Laugh':('color','window','laugh','helmet',1460,124),
 '14_Speech':('color','slate','vowelO','vigil',1460,124),
 '15_Blend':('color','forge','resolve','vigil',1440,116,{},'listen',.4,.85),
}
def expose(argv):
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--out',default='deliver/Plates')
    p.add_argument('--w',type=int)
    p.add_argument('--samples',type=int)
    p.add_argument('--proof',action='store_true')
    a=p.parse_args(argv)
    folder=st.ROOT/a.out
    folder.mkdir(parents=True,exist_ok=True)
    st.gpu()
    S.render.use_persistent_data=True
    raw=not bool([i for i in bpy.data.images if i.source=='FILE'])
    current='atelier' if raw else 'forge'
    for name in a.names:
        entry=catalog[name]
        kind,light,main,view,w,s=entry[:6]
        if (kind=='clay')!=raw:raise ValueError('Use the correct project for '+name)
        if light!=current:
            sittings.set_lights(light);current=light
        extra=entry[6] if len(entry)>6 else {}
        b,t,m=entry[7:] if len(entry)>7 else (None,0.,1.)
        controls.set_pose(main,amount=m,extra=extra,alternate=b,ratio=t)
        c=sittings.cam(view)
        c.data.dof.use_dof=False
        film.dress(c,light,view)
        n=a.w or w
        S.cycles.samples=a.samples or s
        if a.proof:
            S.cycles.adaptive_threshold=.019
            S.render.image_settings.color_depth='8'
            if not a.w:n=min(n,868)
            if not a.samples:S.cycles.samples=32
        print('PHOTOGRAPH',name,entry,'Width',n,'Samples',S.cycles.samples,flush=True)
        start=time.time()
        st.render(c,view,n,folder/(name+'.png'))
        print('COMPLETE',name,round(time.time()-start,1),flush=True)
if __name__=='__main__':expose(sys.argv[sys.argv.index('--')+1:])
