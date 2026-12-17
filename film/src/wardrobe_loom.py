"""Tailored textures in physical units. The pattern curves around the mantle.
The textile maps are procedural, with no image paths or scene dependencies.
"""
import bpy

FIELD='Cut cloth  |  grain mm'
REST='Cut cloth  |  rest position'
RAIN='Cut cloth  |  exposure'
HAND='Cut cloth  |  wear and handling'
# Linear display colour, roughness, metallic fraction.
PALETTE={
    'Gabardine':((.0147,.0081,.0148),.644,0.),
    'Cavalry twill':((.022,.012,.019),.611,0.),
    'Stand':((.0106,.0084,.0134),.72,0.),
    'Pocket':((.0031,.0024,.0048),.87,0.),
    'Mulberry':((.049,.0059,.0175),.733,0.),
    'Yoke':((.037,.0052,.0161),.73,0.),
    'Damson lining':((.027,.0042,.0149),.487,0.),
    'Selvedge':((.024,.0046,.0127),.69,0.),
    'Braiding':((.034,.0101,.0178),.593,0.),
    'Cordovan':((.0235,.0069,.0103),.444,0.),
    'Pitch':((.0082,.0056,.0096),.487,0.),
    'Saddle thread':((.082,.0194,.028),.657,0.),
    'Purl thread':((.051,.026,.034),.591,0.),
    'Old silver':((.158,.166,.177),.371,.937),
    'Bright cut':((.267,.267,.253),.279,.971),
    'Blueing':((.057,.059,.078),.413,.93),
    'Patinated':((.024,.022,.029),.483,.859),
}
# Yarn pitch in mm, weave definition, bump in microns, sheen, sheen colour.
_TEXTILE={
    'Gabardine':(.463,.687,69.,.17,(.226,.189,.239)),
    'Cavalry twill':(.455,.723,61.,.164,(.23,.203,.227)),
    'Stand':(.528,.498,82.,.191,(.223,.207,.244)),
    'Mulberry':(.713,.306,148.,.312,(.273,.145,.188)),
    'Yoke':(.688,.274,152.,.325,(.246,.143,.199)),
    'Damson lining':(.33,.576,37.,.251,(.312,.142,.217)),
    'Selvedge':(.563,.414,85.,.243,(.235,.143,.18)),
    'Braiding':(.387,.86,63.,.191,(.26,.172,.221)),
}

class _Tree:
    def __init__(self,name,controls):
        self.tree=g=bpy.data.node_groups.new('Dress  |  '+name,'ShaderNodeTree')
        for label,kind in controls:
            g.interface.new_socket(name=label,in_out='INPUT',socket_type='NodeSocket'+kind)
        for label,kind in (('Colour','Color'),('Roughness','Float'),('Normal','Vector')):
            g.interface.new_socket(name=label,in_out='OUTPUT',socket_type='NodeSocket'+kind)
        self.end=self.node('NodeGroupOutput','Fabric finish',581)
        tex=self.node('ShaderNodeAttribute','Stock · metres',1257)
        tex.attribute_name=REST
        self.stock=tex.outputs['Vector']

    def node(self,kind,title,y):
        n=self.tree.nodes.new(kind)
        n.label=title
        n.location.y=y
        n.width=max(n.width,174.)
        n.select=False
        return n

    def controls(self,y,*names):
        n=self.node('NodeGroupInput','Cut and weight',y)
        for s in n.outputs:
            if s.name and s.name not in names:s.hide=True
        return [n.outputs[k] for k in names]

    def set(self,socket,x):
        if isinstance(x,bpy.types.NodeSocket):self.tree.links.new(x,socket)
        else:socket.default_value=x

    def noise(self,y,name,freq,detail,rough=.55,dist=0.,xy=None):
        n=self.node('ShaderNodeTexNoise',name,y)
        for i,x in [('Vector',self.stock if xy is None else xy),('Scale',freq),
                    ('Detail',detail),('Roughness',rough),('Distortion',dist)]:
            self.set(n.inputs[i],x)
        return n.outputs['Fac']

    def v(self,y,op,title,a,b):
        n=self.node('ShaderNodeVectorMath',title,y)
        n.operation=op
        self.set(n.inputs[0],a)
        self.set(n.inputs[3 if op=='SCALE' else 1],b)
        return n.outputs[0]

    def f(self,y,op,title,*args,clamp=False):
        n=self.node('ShaderNodeMath',title,y)
        n.operation=op
        n.use_clamp=clamp
        for i,x in enumerate(args):self.set(n.inputs[i],x)
        return n.outputs[0]

    def linear(self,y,title,a,b,c,clamp=False):
        return self.f(y,'MULTIPLY_ADD',title,a,b,c,clamp=clamp)

    def mix(self,y,op,title,a,b,t):
        n=self.node('ShaderNodeMixRGB',title,y)
        n.blend_type=op
        for i,x in enumerate((t,a,b)):self.set(n.inputs[i],x)
        return n.outputs[0]

    def finish(self,shade,roughness,relief,strength,sheen=None,film=None):
        depth,=self.controls(-39,'Relief')
        bump=self.node('ShaderNodeBump','Raised texture',146)
        self.set(bump.inputs['Height'],relief)
        self.set(bump.inputs['Distance'],self.f(-67,'MULTIPLY','Microns',depth,1.e-6))
        self.set(bump.inputs['Strength'],strength)
        for i,s in enumerate((shade,roughness,bump.outputs[0])):
            self.set(self.end.inputs[i],s)
        if sheen is not None:
            self.tree.interface.new_socket(name='Nap',in_out='OUTPUT',socket_type='NodeSocketFloat')
            self.set(self.end.inputs['Nap'],sheen)
        if film is not None:
            self.tree.interface.new_socket(name='Wet film',in_out='OUTPUT',socket_type='NodeSocketFloat')
            self.set(self.end.inputs['Wet film'],film)
        columns={}
        def find(n,c):
            if columns.get(n,-1)>=c:return
            columns[n]=c
            for s in n.inputs:
                for l in s.links:find(l.from_node,c+1)
        find(self.end,0)
        for c in sorted(set(columns.values())):
            top=3200.
            for n in sorted([n for n in columns if columns[n]==c],key=lambda n:-n.location.y):
                n.location=1550.-264.*c,min(top,n.location.y)
                height={'TEX_NOISE':452,'TEX_VORONOI':475,'TEX_COORD':272,'ATTRIBUTE':249,
                        'GROUP_INPUT':155,'BUMP':245}.get(n.type,222)
                top=n.location.y-height-57.
        return self.tree

_COMMON=[('Dye','Color'),('Gloss loss','Float'),('Relief','Float')]

def _touch(g,y):
    a=g.node('ShaderNodeAttribute','Handling at rest',y)
    a.attribute_name=HAND
    axes=g.node('ShaderNodeSeparateXYZ','Wear / polish / residue',y)
    g.set(axes.inputs[0],a.outputs['Vector'])
    return axes.outputs

def _handled_wool(g,shade,rough,relief,sheen,warp,motes,slubs):
    light,press,shade_in_fold=_touch(g,3953)
    # The carded surface breaks up along the grain on a scale that can
    # survive the shallow focus of a portrait. Recesses keep the original dye.
    v=g.v(3368,'MULTIPLY','Brush direction',warp,(.161,.389,1.))
    batt=g.noise(3342,'Matting along warp',1.016,2.71,.615,.153,v)
    fleck=g.linear(3264,'Old wool',batt,2.37,-1.981)
    fleck=g.linear(3231,'Rubbing',motes,1.67,fleck)
    fleck=g.linear(3172,'Raised ends',slubs,1.42,fleck,True)
    tip=g.f(3135,'MULTIPLY','Exposed yarns',light,fleck)
    m=g.mix(2734,'MULTIPLY','Faded batt',shade,(1.404,1.537,1.349,1.),tip)
    m=g.mix(2518,'ADD','Bleached ends',m,(.0108,.0057,.0041,1.),tip)
    weight=g.linear(1932,'Nap compression',press,-.093,1.)
    weight=g.linear(1717,'In the folds',shade_in_fold,-.296,weight)
    m=g.mix(1414,'MULTIPLY','Worked cloth',m,weight,1.)
    loss=g.linear(1034,'Smooth under the chin',press,-.154,rough)
    loss=g.linear(941,'Pilling',tip,.056,loss)
    loss=g.linear(807,'Dry wool',shade_in_fold,.036,loss,True)
    depth=g.linear(631,'Reduced loft',press,-.361,1.)
    relief=g.f(422,'MULTIPLY','Pressed surface',depth,relief)
    height=g.linear(123,'Matt areas',press,-.639,1.)
    height=g.linear(-144,'Raised fibres',tip,.384,height)
    sheen=g.f(-188,'MULTIPLY','Worn sheen',sheen,height,clamp=True)
    return m,loss,relief,sheen

def _wool(damp=False,worn=False):
    g=_Tree('Twill and nap',_COMMON+[('Picks per mm','Float'),('Definition','Float'),('Sheen','Float')])
    # Grain follows the true panel through every front pleat, including a slight
    # draw-in of the thread as it goes from under to over the crossing yarn.
    attr=g.node('ShaderNodeAttribute','Piece · millimetres',2370)
    attr.attribute_name=FIELD
    v=attr.outputs['Vector']
    rate,=g.controls(2600,'Picks per mm')
    uv=g.v(2334,'SCALE','Yarn spacing',v,rate)
    broken=g.noise(2498,'Spun fibre',.71,3.22,.61,.23,uv)
    dust=g.v(2446,'SCALE','Tension',broken.node.outputs['Color'],.859)
    warp=g.v(2307,'ADD','On the bias',uv,dust)
    axes=g.node('ShaderNodeSeparateXYZ','Warp / weft',2277)
    g.set(axes.inputs[0],warp)
    x,y,_=axes.outputs
    tx=g.f(2553,'MULTIPLY','Warp angle',x,6.283185307)
    ty=g.f(2141,'MULTIPLY','Weft angle',y,6.283185307)
    def strand(a,row):
        c=g.f(row,'COSINE','Appearance',a)
        h=g.linear(row,'Round yarn',c,.5,.5)
        return g.f(row,'SQRT','Filament',h)
    p=strand(tx,2558)
    q=strand(ty,2119)
    angle=g.f(1793,'ADD','Diagonal',tx,ty)
    step=g.linear(1792,'Two over, two under',angle,.25,.788)
    depth=g.f(1790,'SINE','Twill',step)
    factor=g.linear(1767,'Crossing',depth,1.52,.5,True)
    difference=g.f(2172,'SUBTRACT','Picking',p,q)
    yarn=g.linear(2044,'Interlaced yarns',factor,difference,q)
    detail,=g.controls(1907,'Definition')
    fibre=g.f(1896,'MULTIPLY','Definition',detail,yarn)
    crossing=g.linear(1857,'Milling',detail,-.646,fibre)
    motes=g.noise(1169,'Marl',114.,4.11,.581,.37)
    slubs=g.noise(617,'Slubs',887.,2.77,.593,.42)
    nap=g.noise(67,'Close nap',3591.,2.06,.564,.172)
    flax=g.v(-478,'MULTIPLY','Hand carded',warp,(4.33,1.21,1.))
    end=g.noise(-470,'Floss',2.91,1.61,.568,.21,flax)
    warp_m=g.v(-1031,'MULTIPLY','Warp alignment',warp,(1.28,.089,1.))
    weft_m=g.v(-1612,'MULTIPLY','Weft alignment',warp,(.116,1.451,1.))
    colour_a=g.noise(-1005,'Milled warp',1.91,1.72,.554,.07,warp_m)
    colour_b=g.noise(-1602,'Milled weft',2.31,1.53,.547,.096,weft_m)
    delta=g.f(-973,'SUBTRACT','Yarn variation',colour_a,colour_b)
    dyed=g.linear(-686,'Dressed yarn',delta,factor,colour_b)
    # Colour variation from wool staples to the dye bath.
    delta=g.linear(1424,'Vat',motes,1.224,-2.978)
    base=g.linear(1311,'Batt',slubs,1.479,delta)
    tips=g.linear(1336,'Shorts',nap,1.49,base)
    twist=g.linear(1300,'Yarn twist',end,1.69,tips)
    pigment=g.linear(1263,'Warp density',crossing,1.16,twist)
    yarn_tint=g.linear(1243,'Fibre dye',dyed,2.073,pigment)
    dye=g.f(1183,'MAXIMUM','Light return',yarn_tint,.163)
    rgb,=g.controls(1527,'Dye')
    fabric=g.mix(1288,'MULTIPLY','Pigment',rgb,dye,1.)
    speck=g.linear(989,'Fine slub',slubs,4.864,-6.31)
    knots=g.linear(924,'Short hairs',nap,5.657,speck,True)
    chalk=g.f(911,'MULTIPLY','Marl level',knots,.295)
    shade=g.mix(1067,'MIX','Lighter fibres',fabric,(.147,.113,.104,1.),chalk)
    # Energy-conserving rough reflections are punctuated by short, raised fibres.
    rough,=g.controls(660,'Gloss loss')
    a=g.linear(612,'Nap variation',motes,.31,-.284)
    b=g.linear(619,'Matt wool',slubs,.258,a)
    c=g.linear(624,'Smoothed yarn',crossing,-.151,b)
    wet=g.f(623,'ADD','Scattering',rough,c,clamp=True)
    h0=g.linear(347,'Felt',slubs,.583,fibre)
    h1=g.linear(228,'Hair',nap,1.14,h0)
    relief=g.linear(189,'Brushed filaments',end,.423,h1)
    level,=g.controls(-290,'Sheen')
    coarse=g.linear(-261,'Direction',slubs,2.51,-1.0935)
    common=g.linear(-145,'Soft light',dyed,1.677,coarse)
    sheen=g.f(-118,'MULTIPLY','Hand brushed',common,level,clamp=True)
    if worn:
        shade,wet,relief,sheen=_handled_wool(g,shade,wet,relief,sheen,warp,motes,slubs)
    film=None
    if damp:
        # Patches where the pile has been pressed down after a shower.
        cover=g.node('ShaderNodeAttribute','Exposure to rain',2192)
        cover.attribute_name=RAIN
        bloom=g.noise(1976,'Saturation',51.,4.46,.65,.344)
        scatter=g.linear(1976,'Pooled moisture',bloom,3.135,-1.81)
        spread=g.linear(1714,'Marling',slubs,1.64,scatter,True)
        moisture=g.f(2014,'MULTIPLY','Damp patches',cover.outputs['Fac'],spread)
        dye=g.linear(1471,'Damp nap',moisture,-.47,1.)
        shade=g.mix(1231,'MULTIPLY','Absorption',shade,dye,1.)
        wet=g.linear(643,'Smooth ends',moisture,-.143,wet,True)
        fall=g.linear(-271,'Felted',moisture,-.56,1.)
        sheen=g.f(-151,'MULTIPLY','Pressed down',sheen,fall)
        film=g.f(-316,'MULTIPLY','Moisture',moisture,.083)
    return g.finish(shade,wet,relief,.656,sheen,film)


def _leather(worn=False):
    g=_Tree('Pressed leather',_COMMON)
    # Thin, polished pull-up leather on the tabs and the bound edges.
    hide=g.noise(1527,'Stretched grain',221.,4.17,.615,.397)
    pores=g.noise(966,'Fine pores',1959.,2.71,.565,.182)
    shift=g.v(1352,'SCALE','Narrow folds',hide.node.outputs['Color'],.00104)
    w=g.v(1294,'ADD','Draw',g.stock,shift)
    grain=g.node('ShaderNodeTexVoronoi','Plates',1171)
    grain.voronoi_dimensions='3D'
    grain.feature='DISTANCE_TO_EDGE'
    g.set(grain.inputs['Vector'],w)
    g.set(grain.inputs['Scale'],1356.)
    cut=g.linear(1153,'Recesses',grain.outputs['Distance'],-9.8,1.,True)
    base,rough=g.controls(788,'Dye','Gloss loss')
    burl=g.linear(1117,'Uneven tan',hide,1.04,.179)
    mottled=g.linear(1105,'Patina',pores,.629,burl)
    tint=g.linear(1097,'Pores',cut,-.169,mottled)
    shade=g.mix(1048,'MULTIPLY','Pull-up',base,tint,1.)
    tooth=g.linear(648,'Scuffed glaze',hide,.423,-.313)
    tooth=g.linear(665,'Skin grain',pores,.21,tooth)
    tooth=g.linear(651,'Crevice',cut,.117,tooth)
    scatter=g.f(676,'ADD','Grain roughness',rough,tooth,clamp=True)
    relief=g.linear(147,'Pressure',hide,2.64,pores)
    relief=g.linear(202,'Boundary',cut,-.394,relief)
    if worn:
        light,press,deposit=_touch(g,1927)
        islands=g.linear(1761,'Local pressure',hide,2.13,-1.059)
        islands=g.linear(1691,'Broken glaze',pores,1.62,islands,True)
        wear=g.f(1539,'MULTIPLY','Dry spots',islands,light)
        edge=g.f(1401,'MULTIPLY','Exposed shoulder',wear,.49)
        shade=g.mix(1334,'MIX','Worn edge',shade,(.132,.049,.024,1.),edge)
        shade=g.mix(1178,'MULTIPLY','Traces of handling',shade,(.456,.452,.462,1.),deposit)
        loss=g.linear(821,'Polished by hand',press,-.163,scatter)
        scatter=g.linear(744,'Fine cracks',wear,.084,loss,True)
        depth=g.linear(239,'Loss of grain',press,-.277,1.)
        relief=g.f(161,'MULTIPLY','Polished surface',depth,relief)
    return g.finish(shade,scatter,relief,.493)

def _metal(worn=False):
    g=_Tree('Hand rubbed nickel',_COMMON)
    tarnish=g.noise(1653,'Oxidised islands',303.,3.48,.618,.227)
    matrix=g.noise(1081,'Forged surface',1138.,3.42,.601,.316)
    dust=g.noise(526,'Pinholes',6931.,2.41,.551,.13)
    w=g.v(-28,'MULTIPLY','File direction',g.stock,(.485,2.24,22.47))
    cuts=g.noise(-38,'Polishing',1049.,1.75,.583,.21,w)
    base,rough=g.controls(1409,'Dye','Gloss loss')
    shade=g.linear(1372,'Temper',tarnish,.842,.285)
    shade=g.linear(1391,'Hammer finish',matrix,.599,shade)
    grain=g.linear(1404,'Clean metal',cuts,9.67,-6.42,True)
    value=g.linear(1398,'Hairlines',grain,.28,shade)
    bright=g.mix(1368,'MULTIPLY','Glints',base,value,1.)
    low=g.linear(932,'Residue',tarnish,.318,-.83)
    dot=g.linear(917,'Sulphide',dust,1.09,low,True)
    shade=g.mix(1139,'MIX','Aged silver',bright,(.114,.069,.038,1.),dot)
    a=g.linear(1048,'Rough deposit',tarnish,.323,-.49)
    b=g.linear(976,'Abrasion',matrix,.291,a)
    c=g.linear(887,'Ridge',cuts,.366,b)
    rough=g.f(638,'ADD','Lustre',rough,c,clamp=True)
    z=g.linear(372,'Glaze',dust,.34,matrix)
    z=g.linear(302,'Polish',cuts,.27,z)
    h=g.linear(221,'Scratches',grain,-.319,z)
    if worn:
        light,press,deposit=_touch(g,2194)
        # A second direction of wear cuts across the polishing marks.
        axle=g.node('ShaderNodeVectorRotate','Fastener angle',521)
        axle.rotation_type='AXIS_ANGLE'
        g.set(axle.inputs['Vector'],g.stock)
        g.set(axle.inputs['Axis'],(0.,1.,0.))
        g.set(axle.inputs['Angle'],.432)
        v=g.v(474,'MULTIPLY','Across the grain',axle.outputs[0],(1.17,.93,16.4))
        graze=g.noise(398,'Cross strokes',451.,1.94,.619,.034,v)
        graze=g.linear(329,'Nail scratches',graze,8.442,-5.34,True)
        motion=g.linear(1785,'Metal left',tarnish,1.897,-.827)
        motion=g.linear(1729,'Pits',matrix,1.306,motion,True)
        rub=g.f(1652,'MULTIPLY','Exposed silver',motion,light)
        marks=g.f(606,'MULTIPLY','Cut marks',graze,press)
        silver=g.linear(1522,'Rubbed high points',rub,.858,marks,True)
        shade=g.mix(1329,'MIX','Old cut edges',shade,(.519,.501,.459,1.),silver)
        shade=g.mix(1174,'MULTIPLY','Tarnished recess',shade,(.383,.325,.267,1.),deposit)
        rough=g.linear(873,'Bright edge',press,-.078,rough)
        rough=g.linear(742,'Engraving',deposit,.126,rough)
        rough=g.linear(653,'Worn through',marks,.156,rough,True)
        rough=g.f(592,'MAXIMUM','Buffed highlights',rough,.182)
        h=g.linear(163,'Cut through',marks,-.624,h)
    return g.finish(shade,rough,h,.42)

def swatches(damp=False,worn=False):
    table={}
    wool,hide,metal=_wool(damp,worn),_leather(worn),_metal(worn)
    colours=PALETTE.copy()
    ends={'Lifted wool':((.051,.011,.019),.757,0.),
          'Split yarn':((.141,.067,.057),.729,0.),
          'Felt ends':((.027,.019,.024),.759,0.)}
    if worn:colours.update(ends)
    for name,(rgb,rough,metallic) in colours.items():
        mat=bpy.data.materials.new('Dress  |  '+name)
        mat.diffuse_color=(*rgb,1.)
        mat.roughness=rough
        mat.metallic=metallic
        mat.use_nodes=True
        tree=mat.node_tree
        p=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
        out=next(n for n in tree.nodes if n.type=='OUTPUT_MATERIAL')
        p.location=68.,168.
        out.location=476.,153.
        p.inputs['Base Color'].default_value=(*rgb,1.)
        p.inputs['Roughness'].default_value=rough
        p.inputs['Metallic'].default_value=metallic
        p.inputs['Specular IOR Level'].default_value=.177 if not metallic else .508
        table[name]=mat
        group=None
        relief=0.
        if name in _TEXTILE:
            rate,definition,relief,sheen,tint=_TEXTILE[name]
            p.inputs['Sheen Weight'].default_value=sheen
            p.inputs['Sheen Tint'].default_value=(*tint,1.)
            p.inputs['Sheen Roughness'].default_value=.68
            group=wool
        elif metallic:
            group=metal
            relief=19. if name=='Old silver' else (13. if name=='Bright cut' else 22.)
        elif name in ('Cordovan','Pitch'):
            group=hide
            relief=54. if name=='Cordovan' else 38.
            p.inputs['Specular IOR Level'].default_value=.326
            p.inputs['Coat Weight'].default_value=.117
            p.inputs['Coat Roughness'].default_value=.347
        if not group:
            if name in ends:
                p.inputs['Sheen Weight'].default_value=.483
                p.inputs['Sheen Tint'].default_value=(.313,.197,.227,1.)
                p.inputs['Sheen Roughness'].default_value=.679
            if 'thread' in name:
                p.inputs['Sheen Weight'].default_value=.183
                p.inputs['Sheen Tint'].default_value=(.29,.181,.154,1.)
            continue
        n=tree.nodes.new('ShaderNodeGroup')
        n.node_tree=group
        n.label=group.name
        n.width=275.
        n.location=-387.,162.
        n.inputs['Dye'].default_value=(*rgb,1.)
        n.inputs['Gloss loss'].default_value=rough
        n.inputs['Relief'].default_value=relief
        if group==wool:
            n.inputs['Picks per mm'].default_value=1./rate
            n.inputs['Definition'].default_value=definition
            n.inputs['Sheen'].default_value=sheen
            tree.links.new(n.outputs['Nap'],p.inputs['Sheen Weight'])
            if damp:
                tree.links.new(n.outputs['Wet film'],p.inputs['Coat Weight'])
                tree.links.new(n.outputs['Normal'],p.inputs['Coat Normal'])
                p.inputs['Coat Roughness'].default_value=.293
                p.inputs['Coat IOR'].default_value=1.333
        for k,key in enumerate(('Base Color','Roughness','Normal')):
            tree.links.new(n.outputs[k],p.inputs[key])
        if group==hide:
            tree.links.new(n.outputs['Normal'],p.inputs['Coat Normal'])
        tree.nodes.active=n
    return table
