"""Conversation, layered over the phonetic score. All envelopes run at 240 Hz.
Only the margins need a hard catch. The masseter and cheek are still in transit.
No film, facial tracker, or network service is used at build or playback time.
"""
from envelopes import T,shift,low,cross,smooth,bell,on,marks,noise
import numpy as np

def group(rows):
    return sum(v*bell(t,a,b) for t,v,a,b in rows)

def phrasing(q,live,laugh,closures,fricative,labials,dentals):
    # The impish aside, the chuckle, the question, the appeal, and the decision
    # have different acoustic space and different amounts of visible effort.
    c0=on(2.7,2.954,3.81,4.24)
    crate=on(4.228,4.554,6.941,7.201)
    friend=on(8.499,8.839,10.886,11.241)
    interrupted=on(16.69,17.104,19.984,20.32)
    look=on(36.85,37.189,39.73,40.06)
    work=on(40.38,40.709,42.237,42.598)
    smile=on(45.,45.242,46.709,47.071)
    speak=np.minimum(1.,live*(1.-.966*laugh))
    # Equal intervals read as counted beats. The actual stressed syllables
    # carry the jaw, while short internal syllables remain nearly unvoiced.
    accent=group([
        (3.045,.56,.093,.09),(3.469,1.,.077,.086),(4.572,.95,.106,.111),
        (4.795,.392,.061,.057),(4.985,.53,.048,.055),(5.341,.29,.046,.051),
        (5.654,.645,.057,.069),(5.875,.268,.042,.04),(6.107,.96,.055,.073),
        (6.589,1.,.077,.106),(8.78,.651,.068,.075),(9.312,.64,.066,.068),
        (9.733,1.,.078,.102),(10.045,.413,.061,.055),(10.303,.681,.059,.072),
        (10.452,.401,.049,.044),(17.226,.452,.061,.047),(17.433,.67,.059,.051),
        (17.82,.282,.038,.057),(17.95,.436,.055,.046),(18.097,.407,.05,.055),
        (18.456,.876,.06,.057),(18.811,.437,.044,.036),(18.982,.705,.046,.048),
        (19.136,.213,.044,.045),(19.498,1.,.081,.133),(37.432,.91,.107,.146),
        (38.821,.645,.071,.069),(39.253,.589,.08,.094),(40.904,.997,.069,.062),
        (41.14,.608,.052,.074),(41.422,.255,.046,.055),(41.795,.924,.063,.07),
        (45.386,.82,.079,.091),(46.378,.857,.053,.055)])
    pivot=marks(2.65,0.,3.124,.343,3.529,-.296,4.25,-.224,4.86,.451,5.493,-.186,6.261,-.077,6.91,.61,
        7.51,.02,8.58,.352,9.382,.44,9.91,-.121,10.553,-.307,11.3,0.,
        17.003,-.16,17.498,-.617,18.17,-.412,18.745,.043,19.365,.461,20.281,0.,
        36.971,-.134,37.727,-.508,38.813,-.239,39.569,.029,40.413,0.,41.36,.19,
        41.926,-.468,42.43,-.072,44.982,.028,45.68,.281,46.157,.225,46.412,-.16,46.96,-.13)
    # The antitragus-to-mentum arc is much longer than the travel of the lips.
    # Keep weight moving across /m/, /p/, /b/ and solve the last 1–2 mm with
    # the cushion shape. Different vowels leave the teeth at different heights.
    # Short closures on listening and at the end are not spoken stops.
    # Once Charles has answered, the smile comes before the breath.
    rest=np.maximum.reduce([.884*on(.943,1.636,2.196,2.694),
          .841*on(7.03,7.38,7.817,8.276),.948*on(13.036,13.641,14.131,14.692),
          .875*on(15.941,16.246,16.502,16.948),.719*on(20.187,20.563,20.766,21.109),
          .921*on(43.82,44.378,44.944,45.196),.72*on(45.78,45.973,46.031,46.22),
          on(46.508,46.838,47.211,48.02)])
    s=np.maximum(closures,rest); f=fricative
    def envelope(data,wing,trail=None,advance=0.):
        return np.maximum.reduce([bell((b+c)*.5+advance,wing,trail)*v for a,b,c,d,v in data])
    # The v in "of it" has a particularly short residence on the teeth.
    # Let the flanking vowels use the lower cushion while the rest of
    # the articulation keeps advancing.
    forced=np.maximum(envelope(dentals[:-1],.052,.058,-.003),
                      envelope(dentals[-1:],.031,.033,-.003))
    f=(.184*f+.816*forced)*(1.-s)
    anticipation=envelope(labials,.060,.068,-.008)
    j=q['JawOpen']
    q['LipsPart']*=1.-(.48-.115*accent)*speak
    # The lower lip changes shape more quickly than the jaw itself.
    relaxed=(j*(.59+.37*accent+.059*friend+.029*look+.016*smile)
             +.012+.023*low(j,.132))
    fast=group([(4.776,.024,.033,.041),(5.012,.011,.035,.043),(5.623,.027,.026,.06),
        (6.086,.029,.03,.04),(9.775,.021,.03,.06),(10.285,.023,.046,.041),
        (17.192,.023,.039,.033),(17.452,.04,.038,.044),(17.877,.027,.064,.046),
        (18.093,.026,.046,.042),(18.421,.012,.051,.072),(18.978,.021,.053,.044),
        (37.361,.01,.049,.066),(39.262,.024,.054,.047),(40.861,.032,.043,.038),
        (41.139,.024,.035,.043),(41.743,.023,.026,.044),(46.311,.033,.043,.053)])
    jaw=shift(.803*relaxed+.197*low(relaxed,.056),.006)+fast
    jaw+=.007*noise(243,.159)
    jaw*=1.-.061*anticipation
    # In a clipped British delivery the unstressed syllables are brief.
    # Narrow behind the teeth before the long hiss, without forming a stop.
    syllables=group([(3.73,-.019,.043,.063),(4.707,-.027,.038,.059),
            (5.086,-.018,.031,.039),(5.283,-.025,.036,.048),
            (5.751,.027,.038,.032),(5.805,-.044,.027,.051),
            (6.105,-.029,.068,.068),(6.567,-.037,.051,.061),
            (9.698,-.029,.037,.051),(10.087,.034,.049,.033),
            (17.318,-.024,.033,.031),(17.422,.019,.044,.045),
            (17.842,.035,.026,.027),(17.989,-.034,.031,.036),
            (18.083,.048,.037,.042),(18.159,-.017,.037,.046),
            (18.403,-.018,.042,.043),(18.813,.055,.032,.029),
            (18.888,-.041,.031,.036),(18.972,.052,.035,.041),
            (19.144,.063,.033,.031),(19.232,-.043,.037,.049),
            (37.798,-.026,.05,.057),(38.966,-.047,.044,.051),
            (39.27,.034,.051,.071),(41.406,.024,.044,.036),
            (41.584,-.032,.032,.034),(41.789,-.014,.042,.042),
            (46.282,-.026,.031,.035)])
    jaw=np.maximum(.004,jaw+syllables)
    # Carry some impetus past explosive release, without stretching the hold.
    stop=np.maximum.reduce([bell(t,.048,.05) for t in (5.64,6.1,6.568,9.684,18.413,41.769)])
    jaw=cross(jaw,shift(low(jaw,.032),.009),.69*stop)
    q['JawOpen']=cross(j,jaw,speak)
    q['JawOpen']=cross(q['JawOpen'],.052,np.maximum(f,forced*.846))
    q['JawForward']=shift(low(q['JawForward'],.041),.015)*(.95-.27*speak)
    # Let a hint of the jaw's diagonal path continue into the following vowel.
    q['JawSlide']=shift(low(q['JawSlide'],.031),.006)+.042*speak*pivot
    compression=1.-(.26+.075*interrupted+.047*work+.042*smile)*speak
    # A long rounded vowel is focused at the centre. The corners do not have
    # to travel a second time when the lips evert. Keep a forward intention
    # through 'more', 'box', 'much' and 'good'.
    intent=q['Round'].copy()
    q['Round']*=1.-(.425+.043*smile+.078*interrupted)*speak
    raw=q['Round']  # effective tension; intent independently controls the aperture
    q['Funnel']*=1.-(.597+.071*work-.033*friend)*speak
    combined=(.82*q['Round']+.69*q['Funnel']+q['Purse']*compression)
    horizontal=shift(low(combined,.057),-.009)
    horizontal=horizontal/(1.+.103*horizontal**2)
    q['Purse']=cross(q['Purse'],np.clip(horizontal-.82*q['Round']-.69*q['Funnel'],.002,.42),speak)
    # The upper lip rests against the crowns. /f/ alone lifts it deliberately.
    q['Drape']=np.clip((.32+.142*crate+.081*interrupted+.057*work+.194*look+.11*smile
        -.092*friend+.734*raw+.068*pivot+.067*noise(3291,.207))*speak,.0,.99)
    q['Continuity']=speak
    # Preserve the leading O while allowing the endpoints of the smile to stay.
    aim=np.minimum(1,1.384*intent)**.88
    edge=3.064*q['JawOpen']+.751*q['LipsPart']+.529*q['Funnel']+.60*raw
    q['Aperture']=np.minimum(aim,edge*.84)*speak*(1.-s)*(1.-1.*f)
    q['Aperture']*=1.-.084*smile-.028*work-.19*stop
    q['RollUpper']+=.074*speak
    q['ChinRaise']+=.044*anticipation+.048*low(s,.038)+.048*raw
    focus=group([(2.955,-.63,.075,.108),(3.47,.719,.089,.146),(4.495,-.34,.077,.084),
        (4.96,.317,.081,.078),(5.632,.61,.106,.073),(6.091,.69,.093,.096),
        (6.516,-.41,.072,.108),(6.8,.915,.129,.159),(8.699,.67,.105,.132),
        (9.647,-.464,.141,.105),(10.06,.72,.134,.115),(10.493,.85,.125,.161),
        (17.391,.39,.113,.071),(18.351,-.378,.064,.161),(18.995,.461,.086,.077),
        (19.529,.383,.097,.186),(37.402,.35,.109,.165),(38.744,.39,.123,.145),
        (39.19,-.52,.12,.094),(40.887,-.58,.099,.138),(41.758,.52,.116,.117),
        (45.367,-.648,.181,.161),(46.504,.706,.162,.2)])
    # The crease arrives after the opening. The nearer cheek carries the grin
    # and resistance on the other side grows and decays over a phrase.
    for end,side in [('.R',-1.),('.L',1.)]:
        def lag(k,x,delay,split):
            return shift(x,delay+side*split)
        sideward=side*pivot
        length=1.+.12*sideward
        effort=lag('cheek',focus,.026,.012)
        smile0=q['Smile'+end]
        grin=smile0*(1.-.36*low(raw,.082))
        grin+=speak*(.046*effort+.039*sideward+.012*side*noise(434,.115))
        # Strong cheek lift is compatible with a closed mouth.
        q['Smile'+end]=cross(smile0,np.maximum(0.,low(grin,.027)),speak)
        q['Dimple'+end]=np.maximum(0.,q['Dimple'+end]+speak*(.04*effort+.042*sideward))
        q['Hollow'+end]=lag('buccal',q['Hollow'+end]+.106*speak*low(q['JawOpen'],.035)*length,.019,-.008)
        q['Puff'+end]+=.034*low(s,.051)*length
        q['Nostril'+end]+=.035*speak*lag('alar',accent,.019,.008)*length
        q['NoseScrunch'+end]+=.029*speak*effort*length
        q['CheekLift'+end]+=speak*(.054*effort+.038*sideward+.021*lag('eye',accent,.049,.015))
        q['Squint'+end]+=speak*.035*lag('lids',focus,.055,.015)
        tension=q['Stretch'+end]
        q['Stretch'+end]=cross(tension,lag('corners',low(tension,.032),-.01,.011)*.645*length,speak)
        val=q['UpperLift'+end]
        q['UpperLift'+end]=cross(val,lag('levator',val,-.006,.008)*(.495+.083*accent)*length,speak)
        val=q['LowerDown'+end]
        free=lag('depressor',val,-.005,-.008)*(.905+.188*accent)/length
        free+=np.maximum(0.,.059*accent-.035*raw)*length
        q['LowerDown'+end]=cross(val,free,speak)
    # Peak closure is local to the wet margin. Jaw, dimple, frown, chin,
    # asymmetric smile, cheek and part of the pursing action continue through it.
    pressure=.386+.138*friend+.059*interrupted+.043*noise(7934,.29)
    for k,x in {'LipsPart':0.,'LipPress':pressure,'RollUpper':.08,'RollLower':.06,'Funnel':0.,'Round':0.,
        'UpperLift.R':0.,'UpperLift.L':0.,'LowerDown.R':0.,'LowerDown.L':0.}.items():
        q[k]=cross(q[k],x,s)
    q['Purse']+=closures*(.044+.53*low(.82*raw*.58+.69*q['Funnel'],.042))
    # An /f/ is audible before it is over. Both incisors meet the rolling
    # centre, while tension in the lateral corners remains almost undisturbed.
    breathe=np.maximum(f,.839*forced*(1.-s))
    for k,x in {'LipsPart':.095,'RollLower':.17,'Purse':0.,'LipPress':0.,'RollUpper':0.,'Funnel':0.,'Round':0.,
        'UpperLift.R':.38,'UpperLift.L':.35,'LowerDown.R':0.,'LowerDown.L':0.,'JawSlide':0.,'JawForward':0.}.items():
        q[k]=cross(q[k],x,breathe if k not in ('UpperLift.R','UpperLift.L') else shift(f,.004)*(1.-s))
    # One audible burst followed by a smaller, dryer echo. Smile may
    # continue with the jaw almost closed. The breath is already leaving
    # when we cut back to the front on the second chuckle.
    echo=on(11.266,11.641,12.94,13.206)
    cast=on(10.735,10.971,12.942,13.161)
    q['JawOpen']*=1.-.083*cast-.151*echo
    q['LipsPart']*=1.-.111*cast-.197*echo
    q['Continuity']+=.208*cast+.165*echo
    q['Drape']+=.061*cast+.087*echo
    q['ChinRaise']+=.041*echo
    for end,side in [('.R',-1.),('.L',1.)]:
        q['Smile'+end]*=1.-(.076+.01*side)*cast-.049*echo
        q['Stretch'+end]*=1.-.18*cast
        q['UpperLift'+end]+=(.08-.03*side)*bell(11.094,.088,.229)-.065*echo
        q['Dimple'+end]+=.056*echo
        q['CheekLift'+end]-=.046*echo
        q['Squint'+end]-=.062*echo
    # Shorten just the anticipation of the voiced opening. Pursing still
    # leads, the tongue and cheek are already getting ready. These are
    # isolated onsets well away from a bilabial or dental articulation.
    timing=(.048*bell(2.976,.055,.049)+.052*bell(45.255,.082,.054)
          +.043*bell(46.269,.069,.04)-.029*bell(45.529,.043,.106))
    response=(.016*bell(3.056,.041,.059)-.018*bell(3.218,.051,.045)
            +.024*bell(45.37,.042,.048)-.016*bell(45.554,.075,.048)
            -.018*bell(46.265,.048,.026)+.021*bell(46.39,.04,.054))
    for n,amount in [('JawOpen',.924),('LipsPart',.943),('LowerDown.L',.917),
            ('LowerDown.R',.875),('Aperture',.77),('Drape',.49),
            ('Round',.32),('Purse',.19),('Funnel',.39),('JawForward',.402)]:
        q[n]=np.interp(T-timing*amount,T,q[n])
    q['JawOpen']+=response
    # As the vowel takes weight, the lip edge moves first. The half-formed
    # stops still use the original contact clock. The last thrust of the jaw
    # is selected by ear on individual stresses, with a softer recovery.
    snap=group([
        (3.386,-.029,.064,.041),(3.482,.032,.043,.069),
        (4.464,-.034,.059,.032),(4.563,.029,.05,.063),
        (4.893,-.022,.032,.036),(4.978,.028,.035,.033),
        (5.416,-.016,.033,.04),(5.674,.031,.03,.047),
        (6.193,-.029,.033,.046),(6.636,.023,.045,.043),
        (9.745,.016,.052,.053),(9.922,-.032,.033,.039),
        (10.302,.028,.024,.034),(10.388,-.028,.037,.033),
        (17.143,-.022,.055,.034),(17.209,.021,.034,.031),
        (17.341,-.026,.041,.036),(17.434,.035,.047,.035),
        (17.855,.026,.032,.031),(17.996,-.024,.044,.033),
        (18.078,.05,.034,.036),(18.176,-.019,.044,.058),
        (18.457,.047,.035,.039),(18.551,-.018,.032,.038),
        (18.828,.018,.024,.029),(18.966,.023,.035,.036),
        (19.157,.034,.029,.027),(19.359,-.034,.055,.041),
        (19.465,.051,.051,.063),(19.678,-.032,.063,.057),
        (37.301,-.035,.056,.037),(37.412,.026,.058,.07),
        (37.708,-.039,.045,.043),(38.755,-.041,.05,.029),
        (38.839,.055,.049,.046),(38.938,-.016,.033,.05),
        (39.191,.038,.044,.059),(39.326,-.019,.04,.052),
        (40.776,-.026,.078,.045),(40.908,.044,.053,.032),
        (41.166,.045,.039,.042),(41.236,-.053,.038,.025),
        (41.295,.052,.028,.024),(41.437,.062,.025,.024),
        (41.476,-.032,.019,.02),(41.531,.062,.028,.032),
        (41.608,-.018,.033,.026),(41.8,.046,.035,.044),
        (41.882,-.023,.031,.037),(41.962,.028,.036,.039),
        (45.32,.018,.038,.049),(45.554,-.026,.055,.06),
        (46.258,-.023,.037,.04),(46.374,.029,.044,.039)])
    safe=(1.-s)**2*(1.-f)**2
    q['JawOpen']=np.maximum(.002,q['JawOpen']+snap*safe)
    for end,side in [('.R',-1.),('.L',1.)]:
        lead=shift(snap,-.012+.005*side)*safe
        q['LowerDown'+end]=np.maximum(.0,q['LowerDown'+end]+lead*(.704+.207*side*pivot))
        q['UpperLift'+end]=np.maximum(.0,q['UpperLift'+end]+.177*lead)
    q['LipsPart']=np.maximum(0.,q['LipsPart']+.422*snap*safe)
    # The zygomatic action of a smile coexists with vertical travel of
    # the nasolabial strip. Let the pad lag the mandible 10–22 ms.
    for end,side in [('.R',-1.),('.L',1.)]:
        j=q['JawOpen']
        load=(2.32*j+.43*q['LipsPart']+.181*q['Funnel']+.152*q['Purse']
              -.362*q['UpperLift'+end]-.061*q['Smile'+end])
        w=.678+.135*interrupted+.098*look+.121*work+.063*smile
        w*=1.+.136*side*pivot+.077*side
        amount=w*(.91*speak+.372*echo+.306*cast)
        movement=load*amount
        delayed=shift(low(movement,.021),.0165+.006*side)
        q['Glide'+end]=np.clip(.214*movement+.909*delayed,0.,.904)
    q['Labiodental']=f
    q['Seal']=s
    return live
