"""Additional gallery portraits. Use Blender with deliver/Magneto.blend or Sculpt.blend."""
from pathlib import Path
import sys, argparse, time
import bpy
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import studio as st, controls, sittings, cinematography
s=bpy.context.scene
# Camera fields: yaw, pitch, roll, target mm, gate width mm, height mm, distance mm.
# Last fields: gate shift, primary, alternate, mix, amount, light and additive controls.
plates={
 'Portico':((-15.7,-1.8,-2.48,(0,-56,-4),355,199.6875,1317),.089,'resolve','listen',.4,.85,'forge',{}),
 'Chess':((-16.7,-2.4,-3.32,(0,-45,-11),303,170.4375,1304),.101,'wry','resolve',.48,.76,'forge',{'LookX':1.65,'LookZ':1.1,'LidLift.R':.154,'LidLift.L':.062}),
 'Sovereign':((-13.1,-3.3,-4.8,(0,-44,-11),307,172.6875,1492),.102,'resolve','listen',.32,.9,'forge',{'LookX':-3.15,'LookZ':.9,'LidLift.L':.104,'LidLift.R':.119}),
 'PortraitClay':((-28.,-2.25,-.5,(0,-57,-6),213,258,1341),.018,'resolve','listen',.4,.85,'forge',{}),
 'RightClay':((28.,-.85,1.75,(0,-52,-6),213,258,1341),-.016,'resolve','listen',.4,.85,'forge',{}),
 'Brass':((-15.7,-1.8,-2.48,(0,-56,-14),310,174.375,1317),.115,'resolve','listen',.4,.85,'forge',{}),
 'Ember':((-21.2,-2.65,-3.62,(0,-43,-21),273,153.5625,1332),.138,'resolve','listen',.35,.87,'forge',{'LookX':-5.6,'LidLift.L':.09,'LidLift.R':.08}),
 'Torch':((-8.6,-3.2,-7.2,(0,-28,-17),279,156.9375,1710),.128,'defiance','resolve',.55,.92,'forge',{'LookZ':1.55,'LipsPart':-.064,'LidLift.L':.05,'LidLift.R':.07}),
 'Slate':((-24.6,-3.75,-2.6,(0,-42,-22),290,163.125,1210),.123,'resolve','listen',.5,.9,'slate',{'LookZ':2.,'LidLift.R':.06}),
 '16_Wry':((-22.5,-1.9,-2.2,(0,-42,-13),193,241.25,1219),.022,'wry','listen',.13,.93,'slate',{'LookX':-5.5,'LidLift.R':.11}),
 '17_Regard':((23.,-.91,2.,(0,-49,-11),199,248.75,1285),-.028,'regard','listen',.32,.91,'window',{'LookZ':1.6,'LidLift.L':.10}),
 '18_Still':((34.1,4.,4.2,(0,-49,-18),202,252.5,1260),-.022,'still',None,0.,1.,'hearth',{}),
 '19_Wrath':((-4.1,-5.2,-6.72,(0,-26,-16),188,235,1650),-.009,'wrath','defiance',.19,.96,'forge',{'LookZ':2.,'LidLift.L':.12,'LidLift.R':.16}),
 '20_Above':((-33,-6.3,-5.1,(0,-35,-16),182,227.5,1190),.017,'listen','defiance',.32,.93,'slate',{'LookX':-6.,'LookZ':9.5,'JawOpen':.055,'LidLift.L':.1,'LidLift.R':.12}),
 '21_Joy':((-13.,-.9,-1.,(0,-41,-17),190,237.5,1290),.014,'joy','garden',.43,.84,'window',{'LookX':-12.,'LidLift.L':.12,'LidLift.R':.14}),
 '22_Foundry':((-15.7,-1.8,-2.48,(0,-56.,-9.),223.,275.,1317.),0.,'resolve','listen',.4,.85,'forge',{})
}
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='+')
    p.add_argument('--dest',type=Path,default=ROOT/'film'/'work'/'Press'/'Still')
    p.add_argument('--proof',action='store_true')
    p.add_argument('--clay',action='store_true')
    p.add_argument('--samples',type=int)
    p.add_argument('--width',type=int)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    assert a.clay == (not any(i.source=='FILE' for i in bpy.data.images))
    st.gpu()
    r=s.render
    r.use_persistent_data=True
    r.image_settings.file_format='PNG'
    r.image_settings.color_depth='8' if a.proof else '16'
    if a.proof:
        r.use_simplify=True
        r.simplify_subdivision_render=1
    s.cycles.adaptive_threshold=.028 if a.proof else .0076
    s.cycles.samples=a.samples or (21 if a.proof else 190)
    a.dest.mkdir(exist_ok=True,parents=True)
    for name in a.names:
        start=time.perf_counter()
        view,shift,pose,alt,ratio,amount,light,extra=plates[name]
        st.views[name]=view
        w=a.width or ((640 if a.proof else 2400) if view[4]<view[5] else (992 if a.proof else 3840))
        sittings.set_lights('atelier' if a.clay else light)
        controls.set_pose(pose,amount=amount,extra=extra,alternate=alt,ratio=ratio)
        cam=sittings.cam(name)
        cam.data.shift_x=shift
        cam.data.dof.use_dof=False
        if not a.clay:cinematography.dress(cam,light,name,aperture=14.4 if view[4]>view[5] else 13.4)
        st.render(cam,name,w,a.dest.resolve()/(name+('_Clay' if a.clay else '')+'.png'))
        print("RENDERED",name,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':run()
