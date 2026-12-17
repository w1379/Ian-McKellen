"""Numerical motion envelopes for the expression QA tools."""
from poses import pose

def exercises():
    return dict(
        grimace=pose(Squint=1.,CheekLift=1.,NoseScrunch=.72,BrowKnit=.7),
        pinch=pose(Squint=1.,CheekLift=1.),
        squint=pose(Squint=1.,CheekLift=1.,NoseScrunch=1.,BrowKnit=1.,Blink=.15,BrowLow=.6),
        wince=pose(Squint=.86,CheekLift=.89,NoseScrunch=.68,BrowKnit=.76,Blink=.86),
        tear=pose(BrowInnerUp=.87,BrowKnit=.77,BrowLow=.7,Squint=.72,CheekLift=.63,Frown=.87),
        eyes=pose(LidLift=1.,BrowLow=.84,BrowKnit=.78,LookZ=17.4,NoseScrunch=.54),
        ire=pose(BrowLow=1.,BrowKnit=1.,NoseScrunch=1.,Nostril=.77,UpperLift=.9,Squint=.63),
        wry=pose(Smile=(1.,0.),Dimple=(.88,.14),JawSlide=.78,LipsPart=.21,UpperLift=(.47,.24)),
        gleam=pose(Smile=1.,Stretch=.86,UpperLift=.83,CheekLift=.62,Dimple=.55,Blink=.79,JawOpen=.13,LipsPart=.39,Squint=.86),
        grin=pose(Smile=1.,UpperLift=.75,CheekLift=1.,NoseScrunch=.47,LipsPart=.16),
        joy=pose(Smile=1.,UpperLift=.53,CheekLift=.94,Dimple=.28,Stretch=.29,JawOpen=.43,LipsPart=.14,Squint=.86,Blink=.61),
        comic=pose(Smile=1.,CheekLift=.94,Stretch=.92,NoseScrunch=.46,UpperLift=.68,JawOpen=.69,LipsPart=.31),
        crank=pose(Frown=1.,LowerDown=.65,LipsPart=.33,ChinRaise=.6,JawOpen=.41),
        purse=pose(Purse=1.,Funnel=.75,Round=.94,JawOpen=.31),
        woo=pose(Purse=.51,Funnel=.84,Round=1.,JawOpen=.71,LipsPart=.22),
        oa=pose(Funnel=.82,Round=.88,JawOpen=.93,LipsPart=.47),
        open=pose(JawOpen=1.,UpperLift=.91,LowerDown=.86,LipsPart=.78,Stretch=.54),
        roar=pose(JawOpen=.31,UpperLift=.96,LowerDown=.97,LipsPart=.62,Nostril=.58,NoseScrunch=.79),
        scorn=pose(Frown=.72,Purse=.52,LipPress=.4,ChinRaise=.74,JawForward=.69,RollLower=.35),
        zip=pose(LipPress=1.,ChinRaise=.51,RollLower=.56,RollUpper=.56),
        chew=pose(JawSlide=1.,JawForward=.74,JawOpen=.24,Hollow=(.7,.41),Dimple=(.75,.2)),
        puff=pose(Puff=1.,Purse=.83,ChinRaise=.42),
        deep=pose(Hollow=1.,Dimple=.86,Smile=.66),
        gasp=pose(JawOpen=.93,LipsPart=.19,BrowOuterUp=1.,BrowInnerUp=1.,LidLift=1.,LookZ=18.,LookX=28.))

def hard_loads():
    return [
        pose(Squint=1.,CheekLift=1.,NoseScrunch=.16,Blink=.37),
        pose(Squint=1.,CheekLift=1.,NoseScrunch=.83,Blink=.82),
        pose(Squint=1.,CheekLift=1.,NoseScrunch=.9,Blink=1.),
        pose(BrowKnit=1.,BrowLow=1.,NoseScrunch=1.,LidLift=1.),
        pose(BrowKnit=1.,BrowLow=1.,NoseScrunch=.53),
        pose(BrowKnit=1.,BrowLow=1.,LidLift=1.),
        pose(BrowKnit=1.,BrowLow=.82,LidLift=.86,Blink=.36,CheekLift=.87),
        pose(Smile=1.,UpperLift=1.,Dimple=.9,Stretch=.8,LipsPart=.82),
        pose(Smile=1.,UpperLift=1.,Stretch=.39),
        pose(Smile=1.,UpperLift=1.,Dimple=.63,NoseScrunch=.94,CheekLift=.89,LipsPart=.74,JawOpen=.53),
        pose(Smile=1.,UpperLift=.84,Stretch=1.,JawOpen=.87,LipsPart=.59),
        pose(Smile=1.,UpperLift=.3,Dimple=1.,LipsPart=.68,JawOpen=.39),
        pose(Smile=(1.,.24),UpperLift=(.86,.11),Dimple=(1.,.28),JawSlide=-.68),
        pose(UpperLift=1.,LipsPart=1.,Nostril=1.,NoseScrunch=1.,LowerDown=.92),
        pose(Frown=.91,LowerDown=.79,ChinRaise=.86,JawOpen=.67,LipsPart=.53),
        pose(Purse=1.,Funnel=1.,Round=1.,JawOpen=.51),
        pose(Purse=1.,Funnel=1.,Round=.48,JawOpen=.78),
        pose(Smile=1.,Dimple=1.,Stretch=1.,Hollow=.55)]

def brow_limits():
    """Medial lift at the helmet's central return. Also used for groom fitting."""
    return dict(
        browRaise=pose(BrowInnerUp=1., BrowKnit=1.),
        browTension=pose(BrowInnerUp=.8, BrowKnit=.95, NoseScrunch=.9, CheekLift=.35),
        browPeak=pose(BrowInnerUp=1., BrowOuterUp=1., BrowKnit=1.,
                      NoseScrunch=1., Squint=1., CheekLift=1.))
