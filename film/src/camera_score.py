"""Full-frame optics. Each shot has its own physical operator and shutter handles.
Millimetres for lens specifications, metres for the stage, degrees of bearing from the frontal axis.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from envelopes import *
from kinetics import apply,transform

# shot, label, inclusive frame interval, focal length, t-stop, gait lock, knots
# knots: bearing, height angle at the eyes, dolly distance, horizontal & vertical shift of the target (mm), roll
SHOTS=[
 ('A','Wooden pieces',1,211,108,9.4,.68,[
   (-.4,-17.,2.35,.922,31,-30,-.114),(1.38,-18.51,1.942,.946,35,-30,-.258),
   (3.396,-21.005,1.028,1.003,41,-33,-.044),(5.418,-23.417,.304,1.055,47,-35,.27),
   (7.47,-25.677,-.362,1.113,53,-39,.11)]),
 ('B','Forty minutes',212,343,54,6.3,.36,[
   (6.47,39.216,-5.012,1.519,-111,-104,.29),(8.735,33.885,-4.681,1.61,-107,-105,.095),
   (10.17,29.61,-4.547,1.654,-98,-102,-.213),(11.765,24.995,-4.092,1.624,-78,-99,-.12),
   (13.39,20.78,-3.174,1.573,-64,-92,.199)]),
 ('C','Please',344,665,72,8.23,.58,[
   (10.616,8.896,1.471,1.375,-51,-54,-.217),(12.417,5.759,1.18,1.357,-37,-57,-.192),(14.481,3.637,.716,1.294,-19,-51,-.048),
   (15.947,1.33,.085,1.224,1,-46,.026),(18.173,-2.157,-.547,1.137,21,-42,.096),
   (20.126,-5.844,-1.437,1.065,31,-38,-.007),(22.115,-9.927,-2.395,1.039,38,-33,-.181)]),
 ('D','Above the city',666,840,66,8.16,.465,[
   (21.247,-44.013,-8.405,1.562,109,-68,.29),(22.394,-40.665,-7.951,1.472,96,-52,.194),
   (23.458,-37.563,-6.073,1.349,79,-27,-.077),(24.574,-33.385,-4.953,1.269,66,-20,-.326),
   (26.428,-27.508,-3.702,1.132,49,-16,-.144),(28.38,-22.586,-3.326,1.058,38,-13,.032)]),
 ('F','That ring',1090,1279,76,8.786,.43,[
   (35.607,33.716,1.519,1.486,-93,-35,.262),(37.46,30.104,1.91,1.401,-81,-34,.139),
   (39.26,26.922,2.368,1.315,-64,-31,-.026),(41.154,23.914,2.729,1.219,-53,-29,-.137),
   (43.191,21.442,3.147,1.142,-44,-27,-.018)]),
 ('G','Good',1280,1431,85,9.18,.58,[
   (42.021,-18.423,6.152,1.144,41,-19,-.176),(43.733,-16.42,6.783,1.085,34,-21,-.031),
   (45.094,-14.749,7.265,1.036,30,-23,.054),(46.632,-13.122,7.616,.984,25,-25,.267),
   (48.307,-11.675,7.908,.953,22,-25,.318)])]
def unit(q):
    return q/np.maximum(np.linalg.norm(q,axis=-1)[:,None],1.e-12)
def evaluate(q,idx):
    code,tag,a,b,lens,fstop,lock,knots=SHOTS[idx]
    # Retain the hand-held movement of the original 79 mm blocking pass.
    # The longer opening lens takes the same focus marks from a lower rail.
    actual=lens
    if code=='A':lens=79.
    angle,phi,dist,sid,height,roll=curve(knots)
    if code=='A':
        height-=3.4*ease((2.4-T)/2.4)
        sid-=4.0
    if code=='B':
        height+=31.2-13.7*ease((T-7.1)/2.2)+4.9*ease((T-10.6)/2.1)
        sid+=7.5
    if code=='D':
        height+=18.7*ease((23.46-T)/1.81)-15.9*ease((T-23.4)/2.39)
        dist-=.236*ease((T-22.5)/5.3)
    if code=='F':
        height+=6.5-21.8*ease((T-36.2)/4.9)
        dist-=.107*ease((T-36.2)/5.24)
    if code=='G':
        height-=6.8
        dist-=.033*ease((T-42.4)/5.2)
        sid-=3.3
    walk=q['walk']
    n=lambda j,s:noise(idx*56+4739+j,s)
    # An operator on a moving dolly does not attach the lens to the eyes.
    # Stabilized travel, with a slower correction in translation and a little hand in the gaze.
    angle+=n(1,.421)*.084+n(2,.092)*.013
    phi+=n(3,.385)*.089+n(4,.077)*.012
    roll+=n(5,.452)*.062+n(6,.142)*.012
    dist+=n(7,.542)*.00246+n(8,.116)*.00046
    theta,lat,bank=map(deg,[angle,phi,roll])
    back=array(np.sin(theta)*np.cos(lat),-np.cos(theta)*np.cos(lat),np.sin(lat))
    right=array(np.cos(theta),np.sin(theta),np.zeros_like(theta))
    up=np.cross(back,right)
    # Track around the upper sternum. Pan slightly late when the head goes up.
    face=q['head']+.44*apply(q['R'],np.array([0.,.010,-.004]))
    # Reference the torso for the rolling component and the face only for slow looks.
    chest=q['dress']+apply(transform(q['dress_rot']),np.array([0.,.061,-.185]))
    span=face-chest
    point=chest+low(span.T,.244).T
    coarse=low(point.T,.347)
    medium=low(point.T,.081)
    carriage=coarse.T.copy()
    carriage+=array(.169*q['sway'],0*q['step'],.162*q['up'])
    camera=carriage+back*dist[:,None]
    if code=='A':lock=.549
    if code=='B':lock=.377
    if code=='C':lock=.443
    if code=='D':lock=lock+.18*smooth(21.93,22.836)
    tracks=np.clip(array(lock+.013,.22+0.*T,lock+(.01 if code in 'AC' else 0.)),0.,1.)
    delay=.091 if code=='D' else .041
    follow=np.stack([shift(x,delay) for x in coarse],axis=1)
    aim=follow+(medium.T-follow)*tracks
    sid+=(n(9,.374)*.00318+n(10,.092)*.00067)*dist*36000/lens
    height+=(n(11,.362)*.0059+n(12,.134)*.00127)*dist*15075/lens
    aim+=right*(sid*.001)[:,None]+up*(height*.001)[:,None]
    back=unit(camera-aim)
    right=unit(np.cross(np.array([0.,0.,1.]),back))
    up=np.cross(back,right)
    R=np.stack((right*np.cos(bank)[:,None]+up*np.sin(bank)[:,None],
                up*np.cos(bank)[:,None]-right*np.sin(bank)[:,None],back),axis=2)
    euler=np.unwrap(Rotation.from_matrix(R).as_euler('xyz'),axis=0)
    # Focus on a point just inside the near limbus. The far eye can go gently soft on oblique lenses.
    eyes=q['head']+apply(q['R'],array(.022*np.tanh((angle-q['yaw'])/16.),.001,.0))
    distance=np.sum((camera-eyes)*back,axis=1)
    focus=shift(low(distance,.043),.018)+.00119*n(13,.715)+.000373*n(14,.19)
    if code=='A':
        w=1.-.46*ease(T/7.)
        anchor=camera-back*focus[:,None]
        swing=Rotation.from_euler('x',deg(3.85*w[:,None]))*Rotation.from_euler('z',deg(-1.79*w[:,None]))
        refit=R@swing.as_matrix()
        optical=refit[:,:,2]
        lift=R[:,:,1]*(.00495*w[:,None])
        rail=focus*(actual/lens)*(1.+.012*w)
        camera=anchor+lift+optical*rail[:,None]
        euler=np.unwrap(Rotation.from_matrix(refit).as_euler('xyz'),axis=0)
        focus=rail+np.sum(lift*optical,axis=1)
    return camera,euler,focus
