"""Static, relative lip correctives for the supplied q03 portrait.

Run install() after opening Magneto.blend. Native drivers remain live with
auto-execution disabled. The original lip ring and all UVs are preserved.
The sculpt works in head-local millimetres, +d toward the viewer.
"""
from __future__ import annotations

import numpy as np


_FACE = 'Ian   |   face'
_WALL = 'Vestibule  |  inner lips'
_MOUTH = '05   /   Mouth'
_WEIGHTS = 'Internal   /   weights'
_MM = np.array([1000., -1000., 1000.])

# Reference offsets for the bilabial pose, including the evaluated cheek lift.
_PRESS = {
    'LipPress': .48, 'Smile.R': 0., 'Smile.L': 0., 'ChinRaise': .16,
    'Purse': .055, 'RollUpper': .08, 'RollLower': .06,
    'Zygoma.R': 0., 'Zygoma.L': 0.
}


def _ease(v, a, b):
    u = np.clip((v-a)/(b-a), 0., 1.)
    return u*u*(3.-2.*u)


def _curve(v, knots, height):
    """Monotone cubic profile across the dry lip, wet line and inside return."""
    x, y = np.asarray(knots, float), np.asarray(height, float)
    dx = np.diff(x)
    slope = np.diff(y)/dx
    m = np.zeros_like(y)
    left, right = slope[:-1], slope[1:]
    good = left*right > 0.
    a = (2.*dx[1:] + dx[:-1])[good]
    b = (dx[1:] + 2.*dx[:-1])[good]
    m[1:-1][good] = (a+b)/(a/left[good]+b/right[good])
    z = np.clip(v, x[0], x[-1])
    i = np.clip(np.searchsorted(x,z)-1, 0, len(dx)-1)
    u = (z-x[i])/dx[i]
    return (y[i]+(y[i+1]-y[i])*u*u*(3.-2.*u)
            + dx[i]*u*(1.-u)*((1.-u)*m[i]-u*m[i+1]))


def _labiodental(k, x, upper):
    # The lower cushion rotates inwards, exposing its moist upper surface
    # beneath the incisal edges. Its turnover lags the front of the lip.
    out = np.zeros(k.shape + (3,), float)
    a = abs(x+.41)
    width = _ease(a, 22.8, 3.6)
    edge = _ease(a, 16.9, 4.05)
    outside = _ease(k, -8., -2.)
    lower = np.where(upper, 0., edge+(width-edge)*outside)
    top = np.where(upper, _ease(a,24.7,1.1), 0.)
    # Incisors 11 and 21 have unequal lengths. Leave a fine air channel
    # between the tooth edge and the fold as it turns away below the tooth.
    offset = -.129*np.tanh((x+1.1)/1.67)
    knot = [-10,-8,-6,-4,-3,-2,-1,0,1.2,2.7,4.8,6.7,9.4,13.,16.8]
    retract = _curve(k, knot, [3.74,4.62,4.91,5.22,5.46,5.76,5.99,6.04,
                               5.59,4.59,2.98,1.59,.61,.13,0.])
    raise_lip = _curve(k, knot, [3.64,3.51,3.01,2.34,1.99,1.79,1.56,1.34,
                                 1.14,1.03,.82,.46,.18,.05,0.])
    under = _ease(k, -1.7, -7.7)
    lift = _curve(k, [-10.,-6.,-1.,1.8,5.4,9.8,14.4],
                  [.08,.53,1.28,1.44,1.02,.36,0.])
    # A labiodental fricative uses the middle of the mouth. The orbicularis
    # still gathers on either side so the outer thirds do not form a grin.
    wing = (_ease(a,4.8,15.7)*_ease(a,27.3,17.1)
            * _curve(k,[-10.,-6.,-2.,1.,4.,8.,13.],[.08,.71,1.,1.,.8,.37,0.]))
    out[...,0] = -.027*x*lower*_ease(k, 13., .5) + .012*x*top*lift
    out[...,1] = -lower*(retract + .52*offset*under) - top*.965*lift
    out[...,2] = lower*(raise_lip + offset*under) + top*lift
    out[...,2] += np.where(upper,-.73,.92)*wing
    return out


def _seal(k, x, upper, press):
    # Each point has an opposed sample at the same intrinsic lip position,
    # including the asymmetric central tubercle. Keep the natural seam.
    mirror = (-np.arange(press.shape[1])) % press.shape[1]
    j = int(np.argmin(abs(k[:,0]+1.)))
    gap = abs(press[j,:,2]-press[j,mirror,2])
    a = abs(x+.58)
    core = _ease(a,28.15,19.8)
    middle = _ease(a,26.55,2.7)
    edge = np.maximum(gap-.055,0.)*core
    # Broad contact behind the red line, little outward pressure ridge.
    knot = [-10,-8,-6,-4,-3,-2,-1,-.5,-.24,0,.35,.78,1.4,2.3,4.8,8.8]
    compress = _curve(k,knot,[.012,.058,.23,.69,.96,1.05,1.,1.,1.,1.,
                              1.,.99,.94,.78,.3,0.])
    shelf = _curve(k,knot,[0.,0.,.022,.096,.126,.082,0.,.009,.023,.054,
                           .132,.172,.15,.083,.021,0.])
    pinch = edge*compress + shelf*middle
    support = _curve(k,[-10.,-7.,-3.,0.,2.7,5.5,9.4,14.6],
                     [.021,.11,.39,.68,1.,.68,.28,0.])
    fullness = support * (.31*core+.69*middle)
    out = np.zeros_like(press)
    out[...,0] = .009*x*fullness
    out[...,1] = np.where(upper,.27,.39)*fullness
    out[...,2] = (.23+.049*np.tanh(x/5.3))*fullness + np.where(upper,-.41,.59)*pinch
    return out


def _cover(k,x,upper):
    """Upper orbicularis thickens over the incisors in an open back vowel.
    The centre rolls into the light. The sides stay supported by the canines.
    """
    out=np.zeros(k.shape+(3,),float)
    a=abs(x+.21)
    span=_ease(a,25.55,5.1)
    wing=_ease(a,22.,13.)*_ease(a,4.9,13.5)
    knots=[-10.,-7.,-4.,-2.,0.,1.9,4.8,8.2,12.,16.8]
    roll=_curve(k,knots,[.07,.25,.68,.94,1.,1.007,.89,.59,.18,0.])
    push=_curve(k,knots,[.11,.24,.43,.67,.95,1.,.71,.28,.052,0.])
    lateral=1.+.045*np.tanh((x+.45)/3.15)
    out[...,0]=-.042*x*span*push
    out[...,1]=(np.where(upper,.85,.29)*span+.17*wing)*push
    out[...,2]=np.where(upper,-(2.28*span+.597*wing)*lateral,.128*span+.33*wing)*roll
    return out


def _aperture(k,x,upper):
    """On a rounded vowel, the lateral margins close over the canines.
    Central lower lip tips slightly out, with a narrow air column remaining
    directly below the philtrum. Corner motion only carries the tension.
    """
    a=abs(x+.89)
    side=np.tanh((x+.5)/7.)
    lateral=(1.+.021*side)*_ease(abs(x+.58),27.97,23.96)
    # Keep a broad floor beneath the incisors. The near commissure
    # carries farther across the canine on the way out of the smile.
    knots=[0.,3.7,7.8,11.1,15.4,18.95,22.71,25.45,27.5,29.4]
    gap=_curve(a,knots,[.562,.542,.184,-1.502,-3.858,-4.047,-3.131,-2.013,-.68,0.])
    gap-=.157*(1.-side)*_ease(a,9.,16.)*_ease(a,25.4,20.)
    # Retreat behind the wet margin and ease into the skin under the chin.
    fall=_curve(k,[-10.,-7.,-5.,-2.,-.5,.5,1.8,3.2,5.6,8.3,12.,15.7,17.75],
               [.036,.265,.63,.978,1.,1.023,1.08,1.066,.81,.61,.258,.06,0.])
    pad=fall*_ease(a,27.5,11.8)
    orb=pad*(.64+np.exp(-((a-8.5)/4.1)**2)*.49)
    muscle=_ease(k,-8.,.5)*_ease(k,16.,6.)*_ease(a,27.,13.1)
    out=np.zeros(k.shape+(3,),float)
    out[...,0]=-.083*x*muscle
    out[...,1]=lateral*(np.where(upper,.81,1.14)*pad+.561*orb)
    # Spread lowering force through the upper lip. The lower cushion turns
    # out and down as one, instead of dipping underneath the philtrum.
    fraction=.241+.422*_ease(a,4.3,14.2)
    curl=(.05+.839*_ease(a,2.3,10.2))*_ease(a,23.,12.2)
    out[...,2]=(np.where(upper,fraction,fraction-1.)*gap-curl)*fall*lateral-.09*orb
    return out

def _clasp(k, upper, load, lower=.69):
    """Remove the opening component of load near opposing wet margins.
    Most of that movement is carried by the lower roll. The chin, corners,
    posterior lining and muscle bellies retain their own trajectories.
    """
    mirror = (-np.arange(k.shape[1])) % k.shape[1]
    gap = load - load[:,mirror]
    margin = _curve(k,[-10.,-7.9,-5.7,-3.6,-2.1,-1.,0.,1.7,4.6,8.4,12.6,17.2],
                    [.17,.36,.67,.923,.997,1.,1.,.975,.786,.371,.097,0.])
    out=np.zeros_like(load)
    out[...,2] = -gap[...,2]*margin*np.where(upper,1.-lower,lower)
    # Slight forward roll recovers the mandibular slide at the seam.
    out[...,1] = -gap[...,1]*margin*np.where(upper,.03,.91)
    out[...,0] = -gap[...,0]*margin*np.where(upper,.39,.61)
    return out

def _lining(delta):
    """Shared front edge, continued tangent, then release into the cheek.

    The two rear rings remain on the existing anchor. Their jaw weights and
    the mating recess are untouched.
    """
    edge, previous = delta[:2]
    carry = np.array([1.,1.,.996,.978,.917,.78,.595,.406,.25,.15,.085,.03,0.,0.])
    tangent = np.array([0.,.069,.076,.035]+[0.]*10)
    return (carry[:,None,None]*edge[None]
            + tangent[:,None,None]*(edge-previous)[None])


def _xyz(rows):
    points = np.empty((len(rows),3),dtype=np.float32)
    rows.foreach_get('co',points.ravel())
    return points


def _grid(face):
    # Embedded q03 tissue coordinates. Recover the ring layout directly
    # from the portrait, without a separate vertex list or shape archive.
    attr = face.data.attributes.get('Oral · lip depth')
    if attr is None or attr.domain != 'POINT' or attr.data_type != 'FLOAT_VECTOR':
        raise ValueError('Expected the supplied q03 head with wet-lip coordinates.')
    uvw = np.empty((len(attr.data),3),dtype=np.float32)
    attr.data.foreach_get('vector',uvw.ravel())
    idx = np.flatnonzero(np.sum(uvw[:,:2]**2,axis=1)>1.)
    n = np.count_nonzero(abs(uvw[idx,2]-10.)<.01)
    if n != 464 or len(idx) != n*51:
        raise ValueError('Unexpected q03 lip ring count.')
    idx = idx.reshape(-1,n)
    x,y,r = np.moveaxis(uvw[idx].astype(float),-1,0)
    if not np.all((np.diff(r[:,0]) < 0.)) or np.ptp(r,axis=1).max() > .01:
        raise ValueError('Unexpected lip row order.')
    return idx,-r,x-.58,y>=0.


def _drive(key, expr, targets):
    key.driver_remove('value')
    drv = key.driver_add('value').driver
    drv.type = 'SCRIPTED'
    for token, (obj, name) in targets.items():
        var = drv.variables.new()
        var.name = token
        var.type = 'SINGLE_PROP'
        var.targets[0].id_type = 'OBJECT'
        var.targets[0].id = obj
        var.targets[0].data_path = f'["{name}"]'
    drv.expression = expr


def _follow(lining, skin):
    # Match all other q03 wet-return keys. Muting a sculpt on the head also
    # mutes its continuation on the lining, keeping the seam watertight.
    for field in ('value','mute'):
        lining.driver_remove(field)
        drv = lining.driver_add(field).driver
        drv.type = 'AVERAGE'
        var = drv.variables.new()
        var.name = 'amount'
        var.type = 'SINGLE_PROP'
        var.targets[0].id_type = 'KEY'
        var.targets[0].id = skin.id_data
        var.targets[0].data_path = skin.path_from_id(field)


def _key(obj, label, basis, idx, delta):
    keys = obj.data.shape_keys
    key = keys.key_blocks.get(label)
    if key is None:
        key = obj.shape_key_add(name=label,from_mix=False)
    key.relative_key = keys.reference_key
    key.slider_min, key.slider_max = 0.,1.
    pos = basis.copy()
    pos[idx] += (delta/_MM).astype(np.float32)
    key.data.foreach_set('co',pos.ravel())
    return key


def _glide(head,base,indices,k):
    """Tangential glide of the nasolabial strip with the jaw.
    The lateral mass trails the mouth. It fills out on the return and
    releases downwards over the buccinator, without parting a wet seam.
    """
    import bpy
    mid=bpy.data.objects['03   /   Midface']
    x,d,z=np.moveaxis(base*_MM,-1,0)
    # Intrinsic lip distance rolls over behind the vermilion. No forces
    # pass through to the lining or to the gum on the inside of the cheek.
    lip=np.ones(len(x),float)
    lip[indices]=_ease(k,2.95,14.95)
    gate=lip*_ease(d,-29.,-8.)*_ease(z,-92.,-73.)*_ease(z,-17.,-32.)
    h=-z
    for end,sign in [('.R',-1.),('.L',1.)]:
        side=x*sign
        mask=gate*_ease(side,9.6,21.4)*_ease(side,56.2,43.5)
        crease=_curve(h,[12.,20.,25.,30.,35.,41.,48.,54.,60.,67.,78.,89.],
             [9.,13.,18.4,20.9,22.,23.6,27.8,30.3,33.18,35.6,34.5,36.2])
        t=side-crease+sign*.44
        seam=np.exp(-((h-50.)/17.45)**2)
        slip=np.exp(-((t+1.53)/8.69)**2)*seam
        mass=np.exp(-((t-6.8)/10.1)**2-((h-56.4)/18.45)**2)
        wing=np.exp(-((side-19.8)/6.9)**2-((h-41.6)/7.37)**2)
        ridge=seam*(.28*np.exp(-((t-.61)/2.5)**2)-.31*np.exp(-((t-4.1)/3.8)**2))
        dy=.348*slip+.392*mass-.088*wing
        down=1.46*slip+1.196*mass+.213*wing
        sculpt=np.stack([-sign*(.616*slip+.258*mass),ridge-dy,-down],axis=1)
        label='Glide'+end
        hint='Vertical glide of the nasolabial fold and buccal fat pad.'
        if label not in mid:mid[label]=0.
        mid.id_properties_ui(label).update(default=0.,min=0.,max=1.,soft_min=0.,soft_max=1.,description=hint)
        delta=mask[:,None]*sculpt
        selected=np.flatnonzero(mask>0.)
        key=_key(head,label,base,selected,delta[selected])
        _drive(key,'g',{'g':(mid,label)})
    mid.update_tag()

def install():
    """Install or refresh the relative forms on the head and lining."""
    import bpy
    objs = bpy.data.objects
    head, wall, mouth, weights = (objs[k] for k in (_FACE,_WALL,_MOUTH,_WEIGHTS))
    indices,k,x,upper = _grid(head)
    if len(wall.data.vertices) != 14*len(indices[0]) or wall.get('oral_part') != 'vestibule':
        raise ValueError('Expected the matching q03 oral lining.')
    wall_idx = np.arange(len(wall.data.vertices)).reshape(14,-1)
    base = _xyz(head.data.shape_keys.reference_key.data)
    inner = _xyz(wall.data.shape_keys.reference_key.data)
    rest = base[indices]*_MM
    press = rest.copy()
    for label, amount in _PRESS.items():
        shape = head.data.shape_keys.key_blocks[label]
        press += (_xyz(shape.data)[indices]*_MM-rest)*amount
    for label, hint in [('Labiodental','F / V. Fold the lower lip inward under the upper incisal edges.'),
                        ('Seal','M / B / P. Bring the wet margins together behind the red line.'),
                        ('Aperture','Round from the middle and seal the lateral margins.'),
                        ('Continuity','Soften the arc between speech and the resting smile.'),
                        ('Drape','How much the upper lip hangs over the incisal edges.')]:
        if label not in mouth:
            mouth[label] = 0.
        mouth.id_properties_ui(label).update(default=0.,min=0.,max=1.,soft_min=0.,soft_max=1.,description=hint)

    # Support partial jaw travel and a wider smile without passing a tooth
    # through the lining. All variables are native ID properties.
    smile = {'l': (weights,'Smile.L'), 'r': (weights,'Smile.R')}
    controls = {'f': (mouth,'Labiodental'), 's': (mouth,'Seal')}
    for tag in ('.R','.L'):
        # Permit the modiolus to stay high during M even at a large smile.
        _drive(head.data.shape_keys.key_blocks['SmileArc'+tag],
               'x*min(1,2.16*j+.97*p+.62*l)*(1-s)*(1-.54*a)',
               {'x':(weights,'Smile'+tag),'j':(weights,'JawOpen'),'p':(weights,'LipsPart'),
                'l':(weights,'UpperLift'+tag),'s':controls['s'],'a':(mouth,'Continuity')})
    def offset(label):
        return _xyz(head.data.shape_keys.key_blocks[label].data)[indices]*_MM-rest
    jaw=offset('JawOpen')+3.65*offset('JawArc')
    settings = (
        ('Labiodental',_labiodental(k,x,upper),
         'f*min(1,max(0,.658+5.04*j+.845*p-.377*max(0,max(l,r)-.14)),.024+6.47*j+2.8*p+1.43*min(u,v))',
         {**smile, 'f':controls['f'], 'j':(weights,'JawOpen'), 'p':(weights,'LipsPart'),
          'u':(weights,'UpperLift.R'), 'v':(weights,'UpperLift.L')}),
        ('Cover',_cover(k,x,upper),
         'min(1,max(c,(o-.18)*1.53))*min(1,max(0,6.2*j+1.45*p+.65*o-.038))*max(0,1-s-f)',
         {**controls,'j':(weights,'JawOpen'),'o':(weights,'Round'),'p':(weights,'LipsPart'),'c':(mouth,'Drape')}),
        ('Aperture',_aperture(k,x,upper),'min(a,max(0,1.-s-f))',
         {**controls,'a':(mouth,'Aperture')}),
        ('Mandibular cushion',_clasp(k,upper,jaw*.19,.775),
         'min(1,j/.19)*s',{'j':(weights,'JawOpen'),'s':controls['s']}),
        ('Commissure.R',_clasp(k,upper,offset('Smile.R'),.535),'r*s',{'r':smile['r'],'s':controls['s']}),
        ('Commissure.L',_clasp(k,upper,offset('Smile.L'),.526),'l*s',{'l':smile['l'],'s':controls['s']}),
        ('Seal',_seal(k,x,upper,press),
         'min(s,1-f)',
         controls))
    for label, sculpt, expression, targets in settings:
        key = _key(head,label,base,indices,sculpt)
        seam = _key(wall,label,inner,wall_idx,_lining(sculpt))
        _drive(key,expression,targets)
        _follow(seam,key)
    _glide(head,base,indices,k)
    for obj in (head,wall,mouth):
        obj.update_tag()
    bpy.context.view_layer.update()
    return mouth

def scatter(mouth):
    """Approximate long-range intraoral return under a broad exterior sky.
    A low, warm term tied to the pigment and its distance behind the incisors.
    This accounts for red transport through the cheeks and the residual
    interreflection beyond the two diffuse events in the Cycles preset.
    """
    import bpy
    from skin import node
    d=bpy.data
    gain={'tongue':.033,'tooth':.0086,'palate':.024,'recess':.031,
          'vestibule':.019,'gingiva':.024,'floor':.021}
    use=set()
    level='Oral   |   indirect'
    upper=d.objects['Maxilla  |  rest'].matrix_world.inverted()
    for ob in d.objects:
        key=ob.get('oral_part','')
        if key not in gain:continue
        m=ob.data.materials[0]
        p=ob.data
        a=p.attributes.get(level) or p.attributes.new(level,'FLOAT','POINT')
        mat=np.array(upper@ob.matrix_world)
        x,y,z=(_xyz(p.vertices)@mat[:3,:3].T+mat[:3,3]).T*1000.
        depth=.152+.848*_ease(y,68.,9.)
        q=gain[key]*depth*(1.-.172*_ease(abs(x),9.,28.))
        a.data.foreach_set('value',np.ascontiguousarray(q,dtype='f'))
        if m.name in use:continue
        use.add(m.name)
        nt=m.node_tree
        bs=next(k for k in nt.nodes if k.type=='BSDF_PRINCIPLED')
        attr=node(nt,'Attribute',level,(-86,-639))
        attr.attribute_name=level
        col=bs.inputs['Base Color'].links[0].from_socket
        shade=node(nt,'VectorMath','Cheek  /  transmitted',(184,-426))
        shade.operation='MULTIPLY'
        nt.links.new(col,shade.inputs[0])
        shade.inputs[1].default_value=(1.,.578,.438)
        try:m.cycles.emission_sampling='NONE'
        except AttributeError:pass
        nt.links.new(shade.outputs[0],bs.inputs['Emission Color'])
        nt.links.new(attr.outputs['Fac'],bs.inputs['Emission Strength'])
    print('Oral transport',len(use),flush=True)
