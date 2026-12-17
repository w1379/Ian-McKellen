"""Independent portrait studies. Pure data, shared by QA and Blender assembly.
Manual sliders are offsets from the chosen pose.  L/R are the sitter's sides.
"""
GROUPS={
 'Sight': ('LookX','LookZ','Converge','Pupil','Blink','LidLift','Squint'),
 'Brow': ('BrowInnerUp','BrowOuterUp','BrowKnit','BrowLow'),
 'Midface': ('NoseScrunch','Nostril','CheekLift','Puff','Hollow'),
 'Lips': ('Smile','Frown','Dimple','Stretch','UpperLift','LowerDown'),
 'Mouth': ('JawOpen','JawSlide','JawForward','LipsPart','Purse','Funnel','Round','LipPress','RollUpper','RollLower','ChinRaise'),
 'Tongue': ('Tip lift','Tip forward','Arch dorsum','Groove','Tip lateral')
}
LIMITS={'LookX':(-28.,28.),'LookZ':(-19.,18.),'Converge':(-1.22,4.3),'Pupil':(-1.,1.),
        'JawSlide':(-1.,1.),'Nostril':(-1.,1.),'Tip lateral':(-1.,1.)}
def names(base):
    if base in GROUPS['Brow']+GROUPS['Midface']+GROUPS['Lips']+GROUPS['Sight'][4:]:
        return (base+'.R',base+'.L')
    return (base,)
channels={n:LIMITS.get(base,(0.,1.)) for group in GROUPS.values() for base in group for n in names(base)}
def pose(**kw):
    rec={}
    for k,v in kw.items():
        k=k.replace('_',' ')
        for j,n in enumerate(names(k)):
            if n not in channels:raise ValueError(k)
            val=v[j] if isinstance(v,tuple) else v
            if val:rec[n]=float(val)
    return rec
poses={
 'rest':{},
 'resolve':pose(LookX=-11.6,LookZ=1.2,Pupil=.44,BrowKnit=(.61,.74),BrowLow=(.27,.38),BrowOuterUp=(.26,.14),
     CheekLift=(.13,.12),Squint=(.48,.36),Blink=(.055,.06),LipPress=.26,ChinRaise=.23,Frown=(.15,.22),Nostril=.25,
     NoseScrunch=(.16,.22),RollLower=.1),
 'wrath':pose(LookX=-3.65,LookZ=-2.84,Pupil=.53,BrowKnit=(.79,.87),BrowLow=(.13,.22),BrowOuterUp=(.38,.29),Squint=(.29,.37),
     Blink=(.03,.04),CheekLift=(.27,.25),NoseScrunch=(.51,.62),Nostril=(.29,.32),Purse=.24,
     UpperLift=(.62,.78),LowerDown=(.64,.86),Frown=(.36,.44),JawForward=.077,JawOpen=.006,LipsPart=.43,ChinRaise=.21),
 'regard':pose(LookX=11.3,LookZ=3.85,Pupil=.16,BrowInnerUp=(.21,.17),BrowOuterUp=(.54,.19),BrowKnit=(.0,.18),
     LidLift=(.22,.10),Squint=(.12,.26),CheekLift=(.21,.11),Smile=(.26,.12),Dimple=(.19,.05),JawOpen=.11,LipsPart=.06),
 'wry':pose(LookX=-16.7,LookZ=2.6,Pupil=.27,BrowOuterUp=(.11,.73),BrowKnit=(.36,.06),BrowInnerUp=(.0,.28),
     LidLift=(.03,.22),Squint=(.52,.18),CheekLift=(.52,.25),Smile=(.71,.23),Dimple=(.15,.26),JawSlide=-.14,
     UpperLift=(.13,.0),ChinRaise=.35,LipPress=.1),
 'joy':pose(LookX=6.7,LookZ=1.9,Pupil=.19,BrowOuterUp=(.22,.12),BrowInnerUp=(.16,.11),BrowKnit=(.29,.31),
     Blink=(.19,.22),Squint=(.74,.73),CheekLift=(.81,.74),NoseScrunch=(.21,.19),Nostril=.22,Smile=(.93,.75),
     Stretch=(.16,.11),UpperLift=(.46,.31),LowerDown=.08,JawOpen=.27,LipsPart=.19,Arch_dorsum=.29),
 'still':pose(Blink=1.,BrowKnit=(.12,.17),CheekLift=.08,JawOpen=.026,ChinRaise=.08),
 'grief':pose(LookX=-9.6,LookZ=-16.1,Pupil=.33,Blink=(.36,.28),Squint=(.16,.09),BrowInnerUp=(.58,.43),
     BrowKnit=(.36,.3),BrowLow=(.02,.18),Frown=(.55,.45),LipPress=.46,RollLower=.21,ChinRaise=.49),
 'vowelA':pose(LookX=8.3,LookZ=.85,Pupil=.36,BrowOuterUp=(.3,.15),BrowInnerUp=(.29,.24),Squint=.21,
     CheekLift=(.15,.16),LowerDown=.14,UpperLift=.31,JawOpen=.87,LipsPart=.27,Groove=.43,Tip_forward=.18,Arch_dorsum=.14),
 'vowelO':pose(LookX=-5.4,LookZ=2.17,Pupil=.21,BrowOuterUp=(.57,.46),BrowInnerUp=(.38,.5),LidLift=(.31,.33),
     CheekLift=.07,JawOpen=.57,Funnel=.76,Purse=.45,Round=.84,Arch_dorsum=.34,Tip_lift=.16),
 'vowelI':pose(LookX=-10.7,LookZ=1.49,Pupil=.19,BrowOuterUp=(.15,.18),Squint=(.36,.27),
     CheekLift=.17,JawOpen=.22,Stretch=(.69,.82),Smile=(.36,.34),LipsPart=.29,UpperLift=.29,LowerDown=.12,
     Arch_dorsum=.71,Groove=.37,Tip_forward=.41),
 'vowelL':pose(LookX=14.4,LookZ=3.2,Pupil=.36,BrowOuterUp=(.13,.37),Squint=(.21,.13),
     CheekLift=.11,JawOpen=.54,LipsPart=.47,UpperLift=.36,LowerDown=.12,Tip_lift=.97,Tip_forward=.23,Arch_dorsum=.28),
 'laugh':pose(Blink=(.96,1.),Squint=(.74,.76),BrowKnit=(.55,.6),BrowOuterUp=(.11,.09),CheekLift=(.96,.89),
     NoseScrunch=(.44,.35),Smile=(.99,.88),Stretch=.12,UpperLift=(.49,.44),JawOpen=.79,LipsPart=.16,
     Groove=.48,Arch_dorsum=.18),
 'study':pose(LookX=11.7,LookZ=1.9,Converge=.25,Pupil=-.13,BrowKnit=(.74,.81),BrowOuterUp=(.15,.58),
     BrowLow=(.46,.02),LidLift=(.32,.41),Squint=(.14,.0),CheekLift=(.1,.06),NoseScrunch=(.06,0.),Frown=(.38,.57),LipPress=.31),
 'sun':pose(LookX=-.91,LookZ=.98,Pupil=.035,BrowKnit=(.61,.53),BrowLow=(.21,.16),BrowOuterUp=(.15,.29),
     Blink=(.28,.29),Squint=(.76,.79),CheekLift=(.88,.94),Smile=(.87,.78),Nostril=.32,UpperLift=(.34,.43),
     NoseScrunch=(.21,.16),LipsPart=.023,JawOpen=.092,Arch_dorsum=.28),
 'garden':pose(LookX=10.44,LookZ=6.11,Pupil=.26,BrowInnerUp=(.18,.16),BrowOuterUp=(.21,.26),BrowKnit=(.39,.32),
     Squint=(.42,.45),Blink=(.13,.08),CheekLift=(.66,.76),Smile=(.84,.81),Dimple=(.21,.19),
     UpperLift=(.29,.34),JawOpen=.39,LipsPart=.085,Arch_dorsum=.36,Groove=.3),
 'listen':pose(LookX=20.46,LookZ=4.03,Pupil=-.11,BrowInnerUp=(.38,.43),BrowOuterUp=(.67,.47),
     LidLift=(.27,.38),Squint=(.01,.03),CheekLift=(.07,.11),Smile=(.0,.08),Dimple=(.14,.02),
     RollLower=.18,LipPress=.16),
 'defiance':pose(LookX=1.03,LookZ=-2.47,Pupil=.78,BrowKnit=(.89,.86),BrowLow=(.09,.13),BrowOuterUp=(.43,.38),
     BrowInnerUp=(.51,.33),LidLift=(.43,.29),Squint=(.19,.24),CheekLift=(.26,.24),
     NoseScrunch=(.53,.59),Nostril=(.32,.31),Purse=.19,UpperLift=(.014,.06),LowerDown=(.93,.96),
     Frown=(.28,.34),JawForward=.24,LipsPart=.18,ChinRaise=.049,RollLower=.09)
}
# Formulas use restricted Blender arithmetic. A single code path is used to
# compute the numerical equivalent in the deformation QA tool.
def bindings():
    for n,(lo,hi) in channels.items():
        if n in ('LookX','LookZ','Converge','Pupil') or n in GROUPS['Tongue']:continue
        if n.startswith('Squint.'):
            end=n[-2:]
            yield (n,'x*(1-b)*(1-.40*max(0,-v/19))',dict(x=n,b='Blink'+end,v='LookZ'))
        elif n.startswith('LidLift.'):
            end=n[-2:]
            yield (n,'min(1,x+.78*max(0,v/18))*(1-b)',dict(x=n,b='Blink'+end,v='LookZ'))
            yield ('Downcast'+end,'max(0,-v/19)*(1-b)',dict(v='LookZ',b='Blink'+end))
        elif n.startswith('UpperLift.'):
            end=n[-2:]
            yield (n,'x*(1-.62*min(.73,max(0,x+.77*s+.37*p+.14*d-1.21)))',
                   dict(x=n,s='Smile'+end,p='LipsPart',d='Stretch'+end))
        elif n.startswith('Stretch.') or n.startswith('Dimple.'):
            end=n[-2:]
            yield (n,'x*(1-.43*min(1,max(0,s+.74*d+.84*t-1.4)))',
                   dict(x=n,s='Smile'+end,t='Stretch'+end,d='Dimple'+end))
        elif n=='Purse':
            yield (n,'x*(1-.59*max(0,x+(.47*f+.53*r)-1.36))',dict(x=n,f='Funnel',r='Round'))
        else:yield (n,'x',dict(x=n))
    for end in ('.R','.L'):
        yield ('Squeeze'+end,'b*min(1,.86*s+.36*c+.23*r)',dict(b='Blink'+end,s='Squint'+end,c='CheekLift'+end,r='NoseScrunch'+end))
        yield ('Malar'+end,'min(1,.64*c+.36*s+.13*n)',dict(c='CheekLift'+end,s='Squint'+end,n='NoseScrunch'+end))
        yield ('HoodRoll'+end,'min(1,max(0,.67*k+.63*l+.71*min(1,x+.78*max(0,v/18))*(1-b)+.1*r-1.04))',
               dict(k='BrowKnit'+end,l='BrowLow'+end,x='LidLift'+end,v='LookZ',b='Blink'+end,r='NoseScrunch'+end))
        yield ('Knot'+end,'min(1,.78*k+.26*l+.24*r)',dict(k='BrowKnit'+end,l='BrowLow'+end,r='NoseScrunch'+end))
        yield ('Scowl'+end,'r*min(1,.43+.62*k+.28*l)',dict(r='NoseScrunch'+end,k='BrowKnit'+end,l='Nostril'+end))
        yield ('Zygoma'+end,'min(1,x*(.47+.32*c+.25*r+.16*x)+.08*c*r)',dict(x='Smile'+end,c='CheekLift'+end,r='UpperLift'+end))
        yield ('SmileArc'+end,'x*min(1,2.16*j+.97*p+.62*l)',dict(x='Smile'+end,j='JawOpen',p='LipsPart',l='UpperLift'+end))
    yield ('JawArc','4*x*(1-x)',dict(x='JawOpen'))
def resolve(values):
    out={}
    for name,expr,targets in bindings():
        env={a:values.get(k,0.) for a,k in targets.items()}
        out[name]=eval(expr,{'__builtins__':{},'min':min,'max':max},env)
    return out
