"""A continuous score for Erik's mouth. In seconds on the edited 48 kHz session.

Each target is a centre of effort, measured against the syllable in that take.
The lower jaw, tongue, retractors and protrusion have independent inertia and
lead. Contacts override only degrees of freedom needed to make the consonant.
"""
import numpy as np
from envelopes import RATE,T,F,curve,marks,shift,low,on,smooth,bell,cross,noise

# Jaw, opening, levator, lower lip, risorius, funnel, orbicularis, rounding,
# tongue tip up, tip out, dorsum, sulcus. Relative effort before assimilation.
COLUMNS=['JawOpen','LipsPart','UpperLift','LowerDown','Stretch','Funnel','Purse','Round',
         'Tip lift','Tip forward','Arch dorsum','Groove']
TARGETS={
    '_': [0,    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0],
    'h': [.22,.12,.08,.06,.02, 0,   0,   0,   0,  .07,.02,.06],
    'a': [.54,.24,.25,.14,.07, 0,   0,   0,  .04,.13,.04,.43],
    'æ': [.45,.26,.31,.15,.27, 0,   0,   0,  .03,.20,.18,.32],
    'e': [.34,.23,.29,.13,.37, 0,   0,   0,  .04,.27,.41,.27],
    'ə': [.23,.14,.10,.06,.05,.02,.01,.04, .13,.16,.32,.21],
    'ɪ': [.21,.18,.22,.08,.34, 0,   0,   0,  .14,.32,.56,.32],
    'i': [.16,.22,.32,.12,.57, 0,   0,   0,  .09,.43,.71,.38],
    'j': [.16,.11,.14,.08,.23,.03,.02,.04, .07,.34,.74,.43],
    'ɒ': [.47,.14,.09,.08, 0,  .32,.17,.47, .08,.13,.11,.25],
    'o': [.31,.07,.05,.03, 0,  .41,.31,.63, .14,.10,.28,.18],
    'ʊ': [.19,.04,.03,.02, 0,  .30,.31,.58, .14,.09,.53,.14],
    'w': [.11,.009,.01, 0,  0,  .17,.46,.57, .06,.06,.59,.06],
    'r': [.21,.11,.06,.03, 0,  .18,.23,.32, .43,.04,.44,.55],
    'l': [.22,.15,.13,.07,.09,.02, 0,  .01, .85,.37,.34,.17],
    'n': [.11,.13,.15,.04,.11, 0,   0,   0,  .70,.38,.56,.12],
    't': [.088,.14,.21,.08,.14,0,   0,   0,  .83,.44,.41,.16],
    'ð': [.13,.18,.21,.09,.08, 0,   0,   0,  .68,.92,.29,.11],
    'k': [.20,.17,.15,.05,.11, 0,   0,   0,  .04,.04,.87,.31],
    's': [.047,.17,.25,.15,.32,0,   0,   0,  .45,.55,.62,.69],
    'ʃ': [.082,.13,.16,.11,.03,.22,.26,.32, .47,.36,.61,.61],
    'p': [.02,.01, 0,   0,   0,   0,  .10, 0,  .13,.06,.23,.11],
    'f': [.055,.08,.37,0,   0,   0,   0,   0,  .14,.15,.27,.22],
}
# Overrides on the strong vowels tune the opening independently of tongue position.
score=[
    (2.72,'_'),(2.88,'h',.15),(3.048,'ɒ',.81,.316),(3.14,'o',.94,.302),
    (3.239,'ʊ',.83,.181),(3.316,'ʃ',1.05,.064),(3.371,'ʃ',.87,.109),
    (3.495,'a',.84,.456),(3.625,'l',.88,.255),(3.729,'s',.91,.054),(3.801,'s',.70,.048),
    (3.971,'h',.32),(4.09,'h',.62),(4.251,'h',.54),(4.432,'h',.21),
    (4.555,'ɒ',.78,.304),(4.62,'ɒ',.93,.418),(4.728,'l',.93,.23),
    (4.794,'a',.76,.32),(4.866,'ɪ',.93,.22),(4.938,'t',.94,.098),
    (5.017,'ɪ',.97,.213),(5.096,'t',.73,.083),(5.155,'w',.7,.094),
    (5.211,'ə',.80,.15),(5.249,'s',.48,.09),(5.292,'p'),
    (5.378,'ʊ',.86,.176),(5.454,'ð',.82,.152),(5.504,'ə',.83,.17),
    (5.573,'p',1.),(5.688,'i',1.,.171),(5.751,'i',.89,.162),
    (5.821,'s',.92,.052),(5.909,'ɪ',.85,.152),(5.963,'s',.62,.084),
    (6.018,'p'),(6.136,'æ',.96,.388),(6.23,'k',.75,.22),
    (6.298,'ɪ',.77,.18),(6.332,'n',.75,.118),(6.365,'ð',.74,.14),(6.412,'ə',.67,.152),
    (6.47,'p'),(6.617,'ɒ',.91,.441),(6.713,'k',.88,.176),
    (6.793,'s',.97,.052),(6.864,'s',.83,.049),(6.982,'h',.24),(7.202,'_'),
    # The dry intake, a false start, then the accent on "for-".
    (8.487,'_'),(8.686,'h',.83,.19),(8.804,'ə',.95,.264),(8.887,'ə',.75,.177),
    (9.022,'f'),(9.143,'ə',.91,.196),(9.243,'h',.34,.092),
    (9.318,'h',.89,.275),(9.461,'h',.88,.208),
    (9.608,'f'),(9.715,'ɒ',.98,.352),(9.813,'ɒ',.90,.379),(9.881,'o',.61,.275),
    (9.968,'t',.86,.099),(10.094,'i',.93,.202),(10.159,'i',.79,.16),
    (10.234,'p',1.),(10.322,'ɪ',.87,.184),(10.393,'n',.84,.123),
    (10.484,'ɪ',.87,.187),(10.561,'t',.83,.095),(10.644,'s',.89,.071),
    (10.737,'s',.68,.082),(10.887,'h',.79,.21),(11.065,'a',.52,.314),
    (11.36,'ə',.66,.228),(11.675,'a',.48,.302),(12.144,'h',.78,.203),
    (12.517,'h',.49,.132),(12.903,'h',.24,.068),(13.231,'_'),
    # Question with almost no air between the unstressed syllables.
    (16.56,'_'),(16.762,'h',.39,.092),(16.951,'h',.27,.065),
    (17.158,'j',.79,.129),(17.261,'ʊ',.84,.17),(17.32,'l',.74,.152),
    (17.387,'h',.75,.207),(17.47,'æ',.88,.317),(17.555,'f',.93),
    (17.641,'t',.73,.116),(17.701,'ɪ',.72,.142),(17.756,'p'),
    (17.832,'i',.83,.143),(17.96,'ə',.89,.216),(18.043,'l',.91,.16),
    (18.109,'ɪ',.81,.187),(18.172,'t',.72,.117),(18.248,'l',.82,.158),
    (18.353,'p'),(18.456,'ɒ',.88,.324),(18.534,'r',.86,.216),
    (18.617,'s',.94,.057),(18.707,'p'),(18.823,'ɪ',.88,.163),
    (18.902,'s',.95,.074),(19.005,'ɪ',1.,.241),(19.081,'f'),
    (19.161,'ɪ',.84,.195),(19.237,'k',.76,.132),(19.326,'ʃ',.91,.088),
    (19.382,'ʃ',.84,.115),(19.512,'a',.83,.417),(19.626,'a',.67,.32),
    (19.712,'l',.83,.227),(19.821,'s',.91,.065),(19.913,'h',.39,.084),
    (20.063,'h',.25,.04),(20.275,'_'),
    # "Charles ... that ring." He keeps his mouth slightly open in the delay.
    (36.89,'_'),(37.064,'h',.31,.09),(37.219,'ʃ',1.,.085),(37.30,'ʃ',.88,.103),
    (37.453,'a',.9,.439),(37.606,'a',.74,.342),(37.72,'l',.96,.235),
    (37.828,'s',.82,.055),(37.938,'h',.51,.105),(38.226,'h',.31,.084),
    (38.515,'h',.26,.066),(38.711,'ð',.89,.127),(38.854,'æ',.83,.356),
    (38.976,'t',.83,.116),(39.108,'r',.92,.184),(39.279,'ɪ',.93,.215),
    (39.404,'k',.88,.161),(39.607,'k',.39,.106),(39.853,'h',.19,.05),
    (40.087,'_'),(40.562,'h',.25,.043),(40.84,'h',.66,.197),
    (40.953,'a',.88,.394),(41.014,'ʊ',.81,.189),(41.077,'p'),
    (41.155,'ə',.93,.224),(41.265,'ʃ',.85,.086),(41.335,'ɪ',.71,.154),
    (41.378,'f',.68),(41.442,'ɪ',.75,.16),(41.48,'t',.7,.098),
    (41.54,'ɪ',.72,.14),(41.617,'s',.78,.066),(41.695,'p'),
    (41.802,'e',.95,.322),(41.893,'t',.92,.101),(41.968,'l',.93,.16),
    (42.059,'l',.58,.132),(42.273,'h',.31,.065),(42.582,'_'),
    # Little intake, then two separate units, very economical.
    (45.014,'_'),(45.197,'h',.21,.042),(45.33,'ɒ',.74,.251),
    (45.437,'o',.92,.295),(45.581,'ʊ',.77,.156),(45.737,'ʊ',.42,.092),
    (45.92,'h',.16,.033),(46.103,'h',.09,.021),(46.273,'k',.77,.125),
    (46.337,'ʊ',.65,.164),(46.422,'ʊ',.84,.217),(46.533,'t',.86,.106),
    (46.61,'h',.32,.059),(46.889,'_')
]
# start movement, catch, release, end movement, occlusion strength
labials=[
    (5.206,5.259,5.307,5.384,1.),(5.501,5.558,5.611,5.684,1.),
    (5.933,5.993,6.041,6.125,1.),(6.38,6.446,6.505,6.592,1.),
    (10.116,10.204,10.262,10.323,1.),
    (17.66,17.729,17.771,17.84,1.),(18.239,18.305,18.381,18.452,1.),
    (18.621,18.693,18.739,18.802,1.),
    (40.982,41.043,41.102,41.154,1.),(41.593,41.666,41.718,41.788,1.)]
dentals=[
    (8.875,8.978,9.06,9.153,1.),(9.45,9.563,9.666,9.754,1.),
    (17.479,17.536,17.578,17.647,.986),(19.001,19.055,19.10,19.169,.98),
    (41.315,41.357,41.379,41.432,.98)]
laugh=[(8.72,.32),(8.885,.44),(9.34,.62),(11.028,1.),(11.272,.71),(11.478,.49),
       (11.69,.95),(11.937,.8),(12.174,.58),(12.398,.47),(12.633,.36),(12.85,.24)]
def chuckle(offset=0,rise=.046,fall=.067):
    return sum(strength*bell(t+offset,rise,fall) for t,strength in laugh)
def contacts(marks,lead=0.,release=0.):
    # Constant central velocity with short acceleration and deceleration.
    # Hold the exact closed samples. Spread jaw travel either side of the
    # seal so the vowel can build over 3 to 4 exposures even in fast speech.
    def travel(a,b,r=.19):
        u=np.clip((T-a)/(b-a),0.,1.)
        v=np.minimum(u,1.-u)
        f=np.where(v<r,v*v/(2.*r),v-.5*r)/(1.-r)
        return np.where(u<=.5,f,1.-f)
    return np.maximum.reduce([gain*travel(a-lead,b)*travel(d+release,c) for a,b,c,d,gain in marks])
def score_channels():
    data=[]
    for t,p,*args in score:
        assert p in TARGETS
        v=np.array(TARGETS[p],float)
        if args:
            v*=args[0]
            if len(args)>1:v[0]=args[1]
        data.append([t,*v])
    targets=curve(data)
    speech={}
    for k,y in zip(COLUMNS,targets):
        lead,blur=(.026,.022)
        if k=='JawOpen':lead,blur=(.033,.024)
        if k in ('Funnel','Purse','Round'):lead,blur=(.055,.046)
        if k in ('Stretch','UpperLift','LowerDown'):lead,blur=(.036,.031)
        if k in ('Tip lift','Tip forward','Arch dorsum','Groove'):lead,blur=(.018,.020)
        speech[k]=shift(low(y,blur),-lead)
    # The two English closing diphthongs begin fairly open but the corners travel in
    # before Charles and before the pause. The shorter rounded phones never reach that target.
    oh=np.maximum(bell(3.103,.108,.116),bell(45.427,.101,.129))
    long=np.maximum.reduce([bell(t,w) for t,w in [(4.551,.082),(6.537,.091),(9.746,.096),
          (17.204,.055),(18.434,.076),(46.347,.081)]])
    short=np.maximum.reduce([bell(t,w) for t,w in [(5.113,.048),(5.357,.069),(19.309,.054),
          (37.228,.055),(39.071,.089),(40.969,.045),(41.225,.041)]])
    round0=speech['Round']
    speech['Round']=np.minimum(.861,round0*1.167+.245*oh+.115*long+.159*short)
    speech['Funnel']=np.minimum(.589,speech['Funnel']*1.128+.121*oh+.069*long+.052*short)
    speech['Purse']=np.minimum(.589,speech['Purse']*1.214+.229*oh+.114*long+.155*short)
    speech['JawOpen']*=1.-.184*oh-.047*(long+short)
    speech['LipsPart']*=1.-.377*oh-.134*long
    return speech


def articulate(face):
    """Merge with the actor's resting pose. Base smile and tension can persist through vowels."""
    talking=score_channels()
    live=sum(on(a,b,c,d) for a,b,c,d in [
        (2.715,2.964,6.978,7.23),(8.423,8.7,12.82,13.34),(16.5,16.81,19.97,20.29),
        (36.804,37.184,39.661,40.05),(40.417,40.829,42.161,42.6),(45.049,45.282,46.695,47.024)])
    laugh_mask=on(10.57,10.902,12.93,13.281)
    pulses=chuckle(.023)
    talking['JawOpen']+=laugh_mask*(.129*pulses-.041)
    talking['LipsPart']+=laugh_mask*(.057+.041*pulses)
    talking['JawForward']=low(.078*talking['JawOpen']+.113*talking['Round'],.054)
    talking['JawSlide']=marks(2.69,0,3.36,-.044,3.51,-.084,4.09,-.017,4.68,.046,5.18,-.019,5.62,.04,
        6.14,.067,6.68,-.046,7.12,-.015,8.86,.043,9.78,-.052,10.46,-.073,11.26,-.047,12.93,.026,13.4,0,
        17.,-.02,17.5,.031,17.91,-.052,18.48,-.098,18.98,-.031,19.5,.061,20.,.03,20.4,0,
        36.97,0,37.44,.042,37.84,.009,38.89,-.047,39.23,-.076,40.,-.018,
        40.9,.04,41.32,.014,41.81,-.048,42.3,-.01,44.89,0,45.48,-.054,46.44,-.102,46.92,-.071)
    talking['Tip lateral']=.083*noise(864,.118)*talking['Tip lift']
    talking['RollLower']=.07*talking['Stretch']
    talking['RollUpper']=.052*talking['Stretch']
    talking['ChinRaise']=.139*talking['Purse']+.047*live
    talking['LipPress']=.115*talking['Purse']
    rr=talking['Round']
    intense=low(.42*talking['Stretch']+.24*talking['Funnel']+.59*talking['JawOpen'],.055)
    drift=.84+.12*noise(742,.214)
    for end,side in [('.R',-1),('.L',1)]:
        for k in ('Stretch','UpperLift','LowerDown'):
            val=face[k+end]
            speech=talking[k]*(1-.066*side*drift)
            face[k+end]=(1-.385*live)*val+speech*(1.-.43*val)
        face['Dimple'+end]*=(1.-.16*low(rr,.041))
        face['Hollow'+end]+=.076*rr+.091*intense
        face['Nostril'+end]+=.096*intense
    for k,y in talking.items():
        if k in ('Stretch','UpperLift','LowerDown'):continue
        base=face.get(k,0.)
        face[k]=y+base*(1.-live if k in ('LipsPart','JawOpen','Purse','Funnel','Round','LipPress','RollUpper','RollLower')
            else 1.-.72*live)
    from phrasing import phrasing
    return phrasing(face,live,laugh_mask,contacts(labials,.002,.003),
                    contacts(dentals,.003,.002),labials,dentals)
if __name__=='__main__':
    print(len(score),'explicit targets')
    q=score_channels()
    print('ranges', {k:round(float(np.max(v)),3) for k,v in q.items()})
    for c in (labials,dentals):
        w=contacts(c)
        for a,b,d,e,r in c:
            ids=np.nonzero((T>=a)&(T<=e)&(np.abs(T*30-np.rint(T*30))<1.e-7))[0]
            print(round(b,3),np.round(w[ids],2))
