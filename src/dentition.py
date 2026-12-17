"""Dental arches, soft tissues and an articulated tongue for a static portrait.

Geometry is authored here in portrait millimetres (X right in the image,
D towards camera, Z vertical). build(collection) returns the maxillary
and mandibular handles. The mandible's local X axis is its hinge.
No imports of mesh data or external texture assets.
"""

from math import pi
import numpy as np

HINGE = np.array((0., -79., -18.))
MM = np.array((.001, -.001, .001))
PIGMENT = 'Oral · tissue'
BIND = 'Oral · rest coordinates'
DORSAL = 'Oral · dorsum'
TONGUE_KEYS = ('Tip lift', 'Tip forward', 'Arch dorsum', 'Groove', 'Tip lateral')


def _ga(x, c, w):
    return np.exp(-((x-c)/w)**2)


def _ramp(x, start, end):
    t = np.clip((x-start)/(end-start), 0., 1.)
    return t*t*(3.-2.*t)


def _lerp(a, b, u):
    return a+(b-a)*u


def _xyz(x, d, z):
    return np.stack(np.broadcast_arrays(x, d, z), axis=-1)


def _rgb(rgb, value):
    return np.asarray(rgb)*np.asarray(value)[..., None]


def _cubic(t, x, y):
    """Clamped monotone Hermite sections, with flat tangents at extrema."""
    x, y = np.asarray(x), np.asarray(y)
    u = np.clip(t, x[0], x[-1])
    m = np.diff(y)/np.diff(x)
    p, q = m[:-1], m[1:]
    slopes = np.r_[m[0], np.where(p*q > 0, 2*p*q/np.where(p*q > 0,p+q,1),0), m[-1]]
    i = np.clip(np.searchsorted(x,u)-1, 0, len(x)-2)
    dx = x[i+1]-x[i]
    s = (u-x[i])/dx
    return _lerp(y[i],y[i+1],s*s*(3.-2.*s)) + dx*s*(1-s)*((1-s)*slopes[i]-s*slopes[i+1])


def _superellipse(phi, sharp):
    c, s = np.cos(phi), np.sin(phi)
    r = (np.abs(c)**sharp + np.abs(s)**sharp)**(-1./sharp)
    return r*c, r*s


class _Arch:
    """Arc lengths of the two independent arches.

    Points are swept along a measured tangent field. Crowns share contact
    planes, not a single ellipse, avoiding wedges and gaps at the canines.
    Mesial/distal distances include a very small interproximal clearance.
    """
    def __init__(self, upper):
        self.upper = upper
        self.sign = 1 if upper else -1
        if upper:
            self.width = np.array((8.67, 6.72, 7.61, 7.13, 6.97, 10.16, 9.34))
            self.height = np.array((10.65, 9.37, 10.45, 8.94, 8.55, 7.8, 7.33))
            self.depth = np.array((6.80, 6.12, 7.75, 9.12, 9.06, 10.7, 10.45))
            self.front = np.array((2.24, 2.11, 3.12, 4.20, 4.18, 4.87, 4.95))
            self.incise = np.array((-71.30, -70.72, -71.39, -71.08, -70.84, -70.50, -69.96))
            angles = (0., 15., 34., 56., 68., 75., 80., 84.)
            self.midline, setback = -.66, 5.96
            self.labial = np.array(((.04, -.09, .18, -.06, -.19, .03, .13),
                                    (.09, -.19, .23, -.05, .10, .08, -.03)))
            self.tilt = np.array(((-.10, .07, -.14, -.08, .08, -.05, .09),
                                  (.14, .23, .14, .1, .05, -.03, .04)))
            self.yaw = np.array(((.126, -.12, -.02, .094, .17, -.07, -.003),
                                 (-.13, -.25, .08, -.13, -.055, .023, .12)))
            self.drop = np.array(((.05,.08,.17,.18,.13,.095,.1),
                                  (-.10,-.10,-.19,-.21,-.1,-.065,-.05)))
        else:
            self.width = np.array((5.33, 5.69, 6.98, 7.10, 7.19, 10.74, 10.32))
            self.height = np.array((9.20, 9.18, 10.03, 8.52, 8.34, 7.62, 7.13))
            self.depth = np.array((5.86, 6.13, 7.19, 7.86, 8.39, 9.96, 9.86))
            self.front = np.array((1.97, 2.08, 2.88, 3.61, 3.76, 4.61, 4.59))
            self.incise = np.array((-72.83, -72.77, -72.45, -72.63, -72.56, -72.0, -71.42))
            angles = (0., 12., 27., 49., 64., 70., 77., 82.)
            self.midline, setback = -.18, 8.12
            self.labial = np.array(((-.08, -.16, .075, -.075, -.13, .05, .04),
                                    (.18, -.11, .16, -.12, .025, -.08, -.05)))
            self.tilt = np.array(((-.19, .04, -.11, .08, .11, -.14, -.01),
                                  (.16, .06, .19, -.12, .06, .10, -.02)))
            self.yaw = np.array(((.21, -.18, -.25, .14, .055, -.14, -.03),
                                 (-.33, .23, .13, -.18, .03, -.094, .095)))
            self.drop = np.array(((.07,.13,.09,.04,.03,.04,-.02),
                                  (-.12,-.16,-.10,-.12,-.04,-.07,-.06)))
        self.knots = np.r_[0.,self.width.cumsum()]
        self.centers = self.knots[1:]-.5*self.width
        self.arc = np.linspace(0.,self.knots[-1]+7.,2049)
        self.angle = np.deg2rad(_cubic(self.arc, self.knots, angles))
        a = (self.angle[1:]+self.angle[:-1])*.5
        self.x = np.r_[0.,(np.diff(self.arc)*np.cos(a)).cumsum()]
        self.d = -setback-np.r_[0.,(np.diff(self.arc)*np.sin(a)).cumsum()]

    def pos(self, s, n, z):
        # Positive arc location is on the sitter's anatomical left.
        a, side = np.abs(s), np.sign(s)
        theta = np.interp(a, self.arc, self.angle)
        x = self.midline + side*(np.interp(a,self.arc,self.x)+n*np.sin(theta))
        d = np.interp(a,self.arc,self.d)+n*np.cos(theta)
        # The canine envelope rolls behind a particularly deep lip return.
        if self.upper:
            recess = 1.12+.61*_ramp(z,-65.4,-60.6)
            d -= recess*_ga(a,18.61,7.5)
            # The anatomical right canine sits farther back. Carry its
            # gingival contour with it through the same continuous field.
            d -= 1.18*_ga(x,-18.85,5.8)
        return _xyz(x, d, z)

    def crown(self, side, i):
        if i < 3:
            return self.anterior(side, i)
        return self.posterior(side, i)

    def anterior(self, side, i):
        """Incisal edge, three labial planes, lingual hollow and cingulum."""
        j = int(side>0)
        phi = np.linspace(0.,2*pi,64,endpoint=False)[None,:]
        # Each section is (height, width scale, labial recession, lingual thickness).
        rows = np.array([
            [0., .245, .704, .914], [.001,.565,.614,1.116], [.003,.762,.471,1.31],
            [.009,.86,.342,1.53], [.019,.912,.239,1.69], [.036,.947,.173,1.84],
            [.065,.972,.124,1.99], [.10,.984,.084,2.12], [.15,.992,.047,2.35],
            [.21,.995,.007,2.65], [.265,.994,-.027,2.88], [.325,.990,-.052,3.17],
            [.39,.981,-.070,3.48], [.46,.971,-.079,3.82], [.54,.958,-.072,4.20],
            [.61,.942,-.046,4.64], [.68,.921,.020,5.18], [.74,.90,.121,5.79],
            [.805,.876,.279,6.39], [.86,.855,.452,6.69], [.915,.833,.698,6.76],
            [.97,.812,.973,6.68], [1.03,.791,1.27,6.54], [1.11,.755,1.52,6.42],
            [1.21,.699,1.76,6.26], [1.30,.642,1.94,6.12], [1.35,.51,2.26,5.79],
            [1.38,.276,2.98,5.16], [1.39,.11,3.64,4.53]])
        h, w, front, back = (a[:,None] for a in rows.T)
        # Cross-sections become more ovoid towards the cervix.
        sharp = 2.15+(2.72-.48*i)*(1.-_ramp(h,.09,.91))
        sharp = sharp*(.79+.21*_ramp(np.sin(phi),-.19,.67))
        a, b = _superellipse(phi,sharp)
        v = w*a
        v *= 1.-(.061+.04*i)*_ramp(-b,.12,1.)*(.5+.5*_ramp(h,0.,.65))
        v *= 1.-(.035+.075*i)*_ramp(h,.36,1.05)
        v *= 1.-(.036*i)*_ramp(.16-h,.0,.145)
        v += (h-.23)*(.026+.011*i)*(.55+.45*_ramp(h,.18,.84))
        # Left and right roots recede by different amounts.
        at = self.front[i]+self.labial[j,i]+self.yaw[j,i]*v
        f = at-front*(self.depth[i]/6.8)
        l = at-back*(self.depth[i]/6.8)
        n = _lerp(l,f,.5+.5*b)
        z0 = self.incise[i]+self.drop[j,i]
        # Flattened, worn biting edges, rounder distal corners.
        tip = (.27+.18*i)*v**4 + (.201+.11*i)*np.maximum(v,0.)**3
        tip += (.055+.035*j)*np.sin(4.35*v+.7*i+1.3*j)*_ga(h,.012,.054)
        if i == 2:
            tip += (.94 if self.upper else .76)*(np.sqrt((v+.104)**2+.052)-.25)
            tip += .24*_ramp(v,.04,.84)
        elif i == 1:
            tip += .143*v**2
        # Rounded polishing facets and a few asymmetric, shallow edge chips.
        facet = .056*np.sin((6.2+i)*v+1.4*j+.7*i)+.026*np.cos(16.*v-.8*i+j)
        notch = .158*_ga(v,.61-.51*j+.09*i,.081) if i!=1 else .077*_ga(v,-.42,.115)
        if i==0 and j==1:
            notch *= .22
        if not self.upper:
            tip = tip*.77+.09*np.cos(3.1*v+j)*_ga(h,.027,.056)
            facet += .107*_ga(v,-.36+.41*i,.26)
        tip += (facet+notch)*_ga(h,.012,.12)
        sign = self.sign
        wear = self.tilt[j,i]*v*(1.3 if self.upper else 1.52)
        z = z0+sign*(self.height[i]*h+tip*(1.-_ramp(h,.05,.48)))+wear
        # Flattening in the centre and small lobe grooves modulate reflections.
        labial = _ramp(b,-.03,.87)*_ramp(h,.005,.18)*(1.-_ramp(h,.68,1.19))
        lobes = (.066+.041*i)*_ga(v,-.077,.27)
        lobes -= (.061+.026*i)*_ga(v,-.41+.13*h,.113)
        lobes -= (.067+.023*i)*_ga(v,.34-.14*h,.099)
        lobes += .043*_ga(v,-.60,.11)+.029*_ga(v,.59,.17)
        lobes -= (.137+.043*i)*np.abs(v)**3
        if i == 2:
            lobes += .205*_ga(v,-.165,.26)
        n += lobes*labial
        lingual = _ramp(-b,.05,.98)*_ga(h,.52,.245)
        n += lingual*(.27*_ga(v,-.033,.43)-.31*_ga(abs(v),.59,.11))
        if i == 2:
            n -= .33*lingual*_ga(v,-.084,.19)
        s = side*(self.centers[i]+v*self.width[i]*.5)
        col = self.enamel(i,j,h,v,b)
        return self.pos(s,n,z),col

    def posterior(self, side, i):
        """Buccal and lingual cusps with a rounded occlusal table."""
        j = int(side>0)
        phi = np.linspace(0.,2*pi,56,endpoint=False)[None,:]
        premolar = i < 5
        rows = np.array([
            [.03,0.],[.10,0.],[.17,0.],[.24,0.],[.31,0.],[.39,0.],[.46,0.],
            [.54,0.],[.61,0.],[.67,0.],[.72,.004],[.76,.009],[.80,.015],
            [.845,.034],[.88,.055],[.912,.081],[.938,.122],[.963,.169],
            [.979,.221],[.991,.283],[.996,.356],[.992,.428],[.978,.512],
            [.951,.603],[.924,.692],[.891,.77],[.855,.845],[.802,.953],
            [.765,1.054],[.739,1.15],[.685,1.252],[.55,1.325],[.22,1.365]])
        r, h = rows[:,0:1], rows[:,1:2]
        a,b = _superellipse(phi, (2.64 if premolar else 3.06)-.57*_ramp(h,.51,1.3))
        u,v = r*a,r*b
        u *= 1.-(.056 if premolar else .1)*_ramp(-v,.15,.92)
        v *= 1.-.061*_ramp(u,.02,.99)
        f = self.front[i]
        s = side*(self.centers[i]+u*self.width[i]*.5)
        n = f-(1.-v)*.5*self.depth[i] + self.labial[j,i]+self.yaw[j,i]*u
        # Deliberately blunt, polished cusps. Recessed fissures between cusps.
        if premolar:
            humps = (.91*_ga(u,-.11,.55)*_ga(v,.56,.34)
                     +.72*_ga(u,.09,.57)*_ga(v,-.57,.32))
            groove = .21*_ga(v,.063*np.sin(4.1*u),.081)*_ga(u,0.,.58)
            groove += .175*_ga(np.abs(u),.428,.071)*_ga(v,0.,.26)
            smooth_lobe = _ga(u,-.15,.29)
        else:
            humps = (.89*_ga(u,-.47,.38)*_ga(v,.50,.36)
                     +.81*_ga(u,.395,.375)*_ga(v,.49,.32)
                     +.91*_ga(u,-.37,.38)*_ga(v,-.52,.35)
                     +.685*_ga(u,.48,.33)*_ga(v,-.47,.31))
            if (not self.upper) and i==5:
                humps += .53*_ga(u,.638,.27)*_ga(v,.059,.304)
            groove = .27*_ga(v,.075*np.sin(5.0*u),.079)*_ga(u,0.,.59)
            groove += .23*_ga(u,.066+.134*v,.086)*_ga(v,0.,.62)
            smooth_lobe = _ga(np.abs(u),.43,.24)
        q = 1.-_ramp(h,.04,.42)
        cusps = q*(1.12*(.92-humps)+groove-.29*_ga(np.abs(u),.734,.126))
        n += (.14+.02*i)*smooth_lobe*_ramp(v,.15,.86)*_ga(h,.37,.371)
        z = self.incise[i]+self.drop[j,i]+u*self.tilt[j,i]
        z += self.sign*(h*self.height[i]+cusps)
        col = self.enamel(i,j,h+.11*q,u,v)*(1.-.208*groove*q)[...,None]
        return self.pos(s,n,z),col

    def enamel(self, i, j, h, u, v):
        # Age, thinning enamel and exposed incisal transparency alter chroma.
        shade = (1.-.026*i)*(.947 if not self.upper else 1.)
        shade += (.026*np.sin(2.54*i+2.13*j)+.021*np.cos(5.3*u+j+.6*i)
                  +.018*_ga(u,.162,.54)*_ga(h,.29,.48))
        cream = _rgb((.679,.550,.367),shade)
        ivory = _rgb((.541,.494,.406),shade)
        ochre = _rgb((.381,.242,.117),shade)
        tip = _ramp(h+.012*np.sin(9.3*u+i),.203,.018)
        root = _ramp(h+.116*np.abs(u)**1.7,.28,.994)
        base = _lerp(cream,ivory,tip[...,None])
        base = _lerp(base,ochre,root[...,None])
        incisal = .031*_ga(h,.024,.018)*_ramp(v,-.73,.67)
        stain = .078*_ga(np.abs(u),.89,.12)*_ga(h,.46,.36)
        band = .036*_ga(u,.228,.134)*_ga(h,.335,.37)
        band -= .024*_ga(u,-.34+.13*h,.126)*_ga(h,.328,.292)
        # Sparse amber staining in the cervical valleys, away from the worn edge.
        honey = _ga(u,-.51+.21*i+.092*j,.271)*_ga(h,.60+.13*j,.27)
        honey *= np.clip((i+1)*.14,.12,.43)
        base *= (1.-_rgb((.058,.168,.257),honey))
        return base*(1.+incisal-stain+band)[...,None]


    def gingiva(self):
        # The free margin follows the crown; each interproximal papilla rises
        # independently. Tissue thickens just above the narrow gingival sulcus.
        edge = self.knots[-1]
        s = np.linspace(-edge-4.5, edge+4.5, 525)[:,None]
        a = np.abs(s)
        k = np.searchsorted(self.knots[1:-1],a)
        u = np.clip((a-self.centers[k])*2/self.width[k],-1.,1.)
        f = np.interp(a,self.centers,self.front)
        w = np.interp(a,self.centers,self.depth)
        lab = np.where(s>0,np.interp(a,self.centers,self.labial[1]),
                           np.interp(a,self.centers,self.labial[0]))
        root = np.interp(a,self.centers,self.height)
        occ = np.interp(a,self.centers,self.incise)
        scallop = np.abs(np.sin(pi*.5*u))**3.7
        papilla = (.956*scallop+.044*np.abs(u)**9)*(1.-_ramp(a,edge,edge+1.1))
        margin = root*(.938+.024*np.sin(.74*s)-.026*_ramp(a,17.,33.))
        margin -= (3.52-1.41*_ramp(a,12.,26.))*papilla
        ridge = .28*_ga(u,-.012,.48)+.069*np.sin(.59*s)
        # Local cross-section goes from biting surface, over front, back
        # behind the embedded necks and finally towards the tongue.
        prof = np.array([
            [.0,-.08], [.28,-.12], [.61,-.07], [.78,-.06], [.89,-.09],
            [.96,-.18], [1.02,-.165], [1.085,-.038], [1.135,.145], [1.177,.34],
            [1.187,.71], [1.168,1.11], [1.14,1.54], [1.153,1.85],
            [1.238,2.58], [1.309,3.47], [1.358,4.76], [1.402,6.45],
            [1.412,8.03], [1.345,9.57], [1.203,10.98], [.9,11.89],
            [.33,12.3], [-.34,12.24], [-.83,11.92], [-1.16,11.13],
            [-1.32,9.66], [-1.36,8.67], [-1.35,7.03], [-1.295,5.66],
            [-1.23,3.97], [-1.21,2.81], [-1.169,1.76], [-1.159,.91],
            [-1.127,.46], [-1.07,.115], [-.98,-.065], [-.92,-.111],
            [-.73,-.019], [-.56,.06], [-.33,.03]])
        span, lift = prof[:,0][None,:], prof[:,1][None,:]
        q = _ramp(lift,.06,7.65)
        r = 1.-.97*_ramp(a,edge+2.74,edge+4.89)
        delta = (w*.5-.58-.116*papilla+.27*_ramp(a,17.,29.))
        n = f-.5*w+delta*span*r
        n += (.75*lab+.75*ridge-.655*papilla)*_ramp(span,.23,.96)*(1.-.52*q)*r
        n += (.16-.71*_ramp(a,2.,21.))*_ramp(span,.56,1.0)*_ramp(lift,1.,6.)*r
        z0 = _lerp(margin, root*.89,q)
        z0 += lift + (.355*_ga(s,0.,.95)+.18*_ga(u,.12,.5))*_ramp(span,.31,1.)
        z0 = _lerp(root+3.,z0,r)
        z = occ+self.sign*z0
        pale = .325*_ga(lift,.29,.58)+.22*_ga(lift,3.15,1.63)+.12*papilla
        color = _lerp(_rgb((.215,.051,.040),1.-.26*q),
                      _rgb((.445,.152,.107),1.+.067*np.sin(.78*s)),pale[...,None])
        color *= (1.-.32*_ga(lift,-.085,.138))[...,None]
        return self.pos(s,n,z),color


def _dorsum():
    # Swept transverse sections. The superior surface is asymmetric, convex
    # and grooved. The root tapers posteriorly into the dark floor of mouth.
    guide = np.array([
        # posterior distance, half-width, superior and inferior Z
        [13.54,.48,-77.96,-78.33], [13.63,1.36,-77.65,-78.68],
        [14.08,3.04,-76.96,-79.48], [15.22,5.48,-76.32,-81.2],
        [17.96,8.57,-74.96,-84.3], [21.04,10.72,-73.69,-86.11],
        [25.67,12.54,-72.89,-87.9], [32.93,14.16,-71.47,-89.11],
        [39.8,16.21,-70.80,-89.70], [46.0,17.68,-69.93,-90.75],
        [52.5,18.61,-69.31,-91.11], [58.73,18.05,-70.75,-91.24],
        [64.78,15.31,-74.18,-90.65], [69.22,11.68,-78.31,-89.48],
        [72.51,7.51,-81.16,-88.71], [74.3,3.37,-84.19,-87.35],
        [74.7,.65,-85.73,-86.4]])
    # Cosine sampling spends more loops around the tip.
    t = np.linspace(0.,pi,124)[:,None]
    b = _lerp(guide[0,0],guide[-1,0],.5-.5*np.cos(t))
    w, top, bot = (_cubic(b,guide[:,0],v) for v in guide.T[1:])
    phi = np.linspace(0.,2*pi,128,endpoint=False)[None,:]
    # Spend additional loops on the narrow ventral fold.
    phi += .21*np.sin(2.*phi)-.23*np.cos(phi)
    u, v = _superellipse(phi,2.22+.34*_ga(b,33.,18.))
    x = w*u-.46+.46*np.sin((b-16.)*.099)
    d = -b-.125*np.sin(.327*x)*_ga(b,15.,2.7)-.14*_ga(x,-.48,1.59)*_ga(b,13.,2.4)
    z = _lerp(bot,top,.5+.5*v)
    center = -.33+.41*np.cos(.227*b)+.19*np.sin(.363*b)
    live = _ramp(v,.08,.96)*_ramp(b,13.5,17.)*(1.-_ramp(b,58.,74.))
    mid = _ga(x,center,1.4+.041*(b-13.5))
    furrow = (.18*_ga(x,center,.33+.012*b)+.47*mid)*_ramp(b,16.,29.)
    z -= live*furrow
    z += live*(.17*np.sin(.43*x+.17*b)+.138*np.cos(.354*b-.07*x))
    relief = np.zeros_like(z)
    for s in (-1,1):
        for j in range(5):
            l = 19.+j*6.35+(s+1)*.61+.46*(x*s)+1.08*np.sin(.29*x*s+2.4*j)
            relief += (.17+.09*(j%2))*_ga(b,l,.48+.06*j)*_ga(x,s*(4.4+.59*j),3.22)
    z -= live*relief
    wash = _ramp(v,.06,.96)*_ga(b,42.,22.)
    col = _lerp(_rgb((.318,.073,.061),.9+.14*np.cos(.22*x)),
                np.array((.451,.167,.131)),wash[...,None])
    col *= (1.-.19*mid-.37*relief)[...,None]
    tip = (1.-_ramp(b,14.,42.))**1.6
    # The ventral surface is smoother, with two low vascular ridges and
    # a narrow, elastic median fold rising from the floor of the mouth.
    underside = _ramp(v,-.41,-.98)*_ramp(b,14.6,19.)*(1.-_ramp(b,31.,46.))
    vessels = np.zeros_like(x)
    paired = np.zeros_like(x)
    for side in (-1,1):
        offset=3.96+.157*(b-19.)+.45*np.sin(.68*b+.85*side)+.26*np.cos(1.311*b-.36*side)
        q=side*(x+.23)-offset
        vessels += _ga(q,0.,.41+.14*np.cos(.74*b+side))*(.825+.175*np.sin(.61*b-.72*side))
        vessels += .31*_ga(q,.69+.44*np.sin(.41*b+side),.33)
        for j in range(3):
            by=18.+.63*side+4.17*j
            sep=.535*(b-by)+.31*np.cos(.98*b+.57*side)
            vessels += .47*_ga(q,sep*(-1)**j,.385)*_ga(b,by+2.,2.1)
        paired += _ga(q,1.84,.74)*(.825+.26*np.sin(1.31*b-side))
    col *= (1.+(vessels*underside)[...,None]*np.array([-.37,-.065,.14]))
    col *= (1.+(paired*underside)[...,None]*np.array([.16,.32,.11]))
    z -= underside*(.195*vessels+.42*paired)
    tether = _ga(w*u,0.,.76+.51*_ramp(b,21.,27.))*_ramp(v,-.88,-.99)
    tether *= _ramp(b,16.72,23.46)*(1.-_ramp(b,32.,43.))
    col += (tether*underside)[...,None]*np.array([.041,.027,.019])
    z -= tether*(.63+2.73*_ga(b,20.,5.))
    d += (2.78*tether-.69*np.sin(tether*pi))*_ga(b,21.2,6.4)
    geo = _xyz(x,d-1.62*tip,z)
    # Deltas are expressed in the mandibular frame, attached to this mesh.
    middle = _ramp(b,17.82,37.65)*(1.-_ramp(b,37.,64.))
    # Flex the back while the thin anterior fold still has room to slide.
    ventral = 1.-_ramp(-v,.28,.86)*(1.-_ramp(b,25.,36.))
    dome = middle*(.82+.18*_ramp(v,-.43,.89))*(1.-.192*_ramp(np.abs(u),.48,1.))*ventral
    cinch = _ramp(b,14.,33.)*(1.-_ramp(b,38.,65.))
    # As the visible blade extends, redistribute a little volume from
    # the posterior body. Keep the contact area at the floor in place.
    flatten = _ga(b,49.,13.)*_ramp(v,-.21,.8)
    compress = _ga(b,41.,14.)*_ramp(v,.11,-.67)
    keys = {
        TONGUE_KEYS[0]:_xyz((-.22-.037*x)*tip, .09*tip, 15.94*tip-1.73*flatten),
        TONGUE_KEYS[1]:_xyz(-.06*x*tip, 1.94*tip, -.61*tip),
        TONGUE_KEYS[2]:_xyz(-(.135*cinch+.054*_ga(b,46.,11.))*x, -.32*middle, 12.86*dome+2.15*compress),
        TONGUE_KEYS[3]:_xyz(-.045*x*live, .09*live, live*_ramp(b,17.6,29.)*(.85-3.31*_ga(x,center,5.96))),
        TONGUE_KEYS[4]:_xyz(3.55*tip, -.164*x*tip, -.063*x*tip)}
    root_foot = _ga(w*u,0.,3.29)*_ramp(v,-.61,-.98)
    root_foot *= _ramp(b,26.,35.5)*(1.-_ramp(b,56.,67.))
    free=(1.-tether)*(1.-root_foot)
    keys = {name:delta*free[...,None] for name,delta in keys.items()}
    return geo,col,keys,free,_ramp(v,-.18,.69)


def _palate():
    # The rugae start on both sides of a low raphe, inside the upper arch.
    y = np.linspace(9.51,65.,89)[:,None]
    w = _cubic(y,[10.55,11.82,16.,24.,34.,45.,54.,65.],
               [1.34,10.08,15.97,20.63,24.3,25.56,26.72,18.0])
    a = np.linspace(0.,2*pi,84,endpoint=False)[None,:]
    u,v = _superellipse(a,2.36)
    x = -.61+u*w
    d = -y
    z = -58.8+7.24*_ga(y,35.,22.)+4.24*v-4.54*u*u
    raphe = .62*_ga(x,-.61,.69)*_ga(y,24.,15.)
    folds = np.zeros_like(x)
    for s in (-1,1):
        for j in range(5):
            line = 13.1+3.08*j+.41*s+.26*x*s+.44*np.sin(1.21*j+.8*s*x)
            folds += (.54-.048*j)*_ga(y,line,.635+.052*j)*_ga(x,(-.61+s*(4.0+j*.79)),3.68)
    z -= (raphe+folds)*_ramp(-v,.15,.87)
    color = _rgb((.171,.038,.029),1.+.11*raphe+.29*folds)
    return _xyz(x,d,z),color


def _floor():
    # Sublingual tissue joins the inferior surface of the tongue behind the
    # mobile tip. Its buried rim meets the inside of the mandibular gingiva.
    b = np.linspace(10.76,74.3,81)[:,None]
    w = _cubic(b,[10.76,12.6,16.,21.,28.,39.,48.4,55.,68.,74.3],
               [1.33,7.62,11.53,14.48,17.59,20.73,22.6,22.04,14.69,1.6])
    a = np.linspace(0.,2*pi,72,endpoint=False)[None,:]
    u,v = _superellipse(a,2.44)
    x = -.29+u*w
    z = -89.+4.6*v+2.14*u*u+1.18*_ga(b,36.,17.)
    dorsal = _ramp(v,.24,.89)
    median = _ga(x,-.31,1.39)*_ga(b,19.8,5.6)
    folds = np.zeros_like(x)
    for side in (-1.,1.):
        dist=(x+.29)*side
        bulge=1.65+.35*(b-16.4)+.21*np.sin(.57*b+side)
        folds += .68*_ga(dist,bulge,.87)*_ga(b,23.,8.)
        folds += .84*_ga(dist,1.58,.62)*_ga(b,16.7+.32*side,1.41)
    z += dorsal*(1.26*median+folds+.153*np.sin(.71*x))
    color = _rgb((.195,.041,.034),.84+.1*v+.25*median+.21*folds)
    return _xyz(x,-b,z),color


def _recess(rim_count=464):
    # A light trap inside the cheeks, well behind the visible lips. The
    # entrance stays open. Concentric sections close softly at the pharynx.
    p = np.array([
        # transverse radius, depth, vertical radius, height
        [38.9,-21.,25.8,-73.55], [39.35,-22.,25.65,-73.57],
        [39.9,-24.08,25.72,-73.59], [40.4,-26.13,25.76,-73.60],
        [40.86,-28.46,25.84,-73.54], [41.2,-34.56,25.91,-73.56],
        [41.1,-41.51,25.89,-73.52], [40.,-48.63,25.87,-73.62],
        [38.15,-54.,25.74,-73.67], [36.23,-58.,25.62,-73.98],
        [32.9,-62.76,25.1,-74.32], [29.04,-66.41,24.37,-74.85],
        [25.32,-69.25,23.22,-75.19], [21.11,-72.99,20.36,-75.55],
        [16.5,-75.35,17.12,-75.92], [11.3,-76.78,13.13,-75.93],
        [5.24,-77.55,6.92,-75.94], [1.,-77.78,1.19,-75.96]])
    a = np.linspace(0.,2*pi,rim_count,endpoint=False)[None,:]
    b,c = _superellipse(a,2.5)
    w,d,h,z = (x[:,None] for x in p.T)
    x = b*w-.61
    y = d+(1.-np.abs(b)**2)*6.1*_ramp(d,-30.,-13.)
    z = z+c*h
    col = _rgb((.062,.0105,.0082), .47+.53*_ramp(y,-58.,-14.))
    return _xyz(x,y,z),col


def _hinge_mesh(obj, lower, weights, label='Mandible'):
    """Blend a tissue surface toward either jaw, bound in the rest pose."""
    import bpy
    bpy.context.view_layer.update()
    group=obj.vertex_groups.new(name=label)
    levels = 1024
    weights=np.rint(weights*levels).astype('int16').ravel()
    for level in np.unique(weights):
        if level > 0:
            group.add(np.flatnonzero(weights==level).tolist(),float(level)/levels,'REPLACE')
    mod=obj.modifiers.new(label+'  /  support','HOOK')
    mod.vertex_group=group.name
    mod.object=lower
    mod.matrix_inverse=lower.matrix_world.inverted()@obj.matrix_world
    mod.falloff_type='NONE'
    mod.strength=1.
    return mod


def _drive_by_key(dst, prop, key, source='value'):
    """Direct dependency on a key block with no Python expression."""
    drv=dst.driver_add(prop).driver
    drv.type='AVERAGE'
    var=drv.variables.new()
    var.name='amount'
    var.type='SINGLE_PROP'
    var.targets[0].id_type='KEY'
    var.targets[0].id=key.id_data
    var.targets[0].data_path=key.path_from_id(source)


def _material(name, kind):
    import bpy
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    nodes, links = tree.nodes, tree.links
    bs = next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
    bs.location=(420,240)
    next(n for n in nodes if n.type=='OUTPUT_MATERIAL').location=(735,240)
    # radius in optical mean free path fractions, scale and texture in metres
    # (rough, specular level, SSS, radius scale, coat, colour, texture scale).
    props = {
        'tooth':(.257,.421,.224,.00218,.32,(.605,.466,.316),3340.),
        'gingiva':(.38,.41,.143,.00139,.31,(.267,.084,.062),2400.),
        'tongue':(.364,.411,.245,.00208,.45,(.317,.086,.069),2620.),
        'palate':(.45,.31,.09,.00155,.106,(.171,.044,.033),1860.),
        'lining':(.345,.379,.58,.00133,.073,(.257,.060,.057),1975.),
        'recess':(.57,.184,.023,.00144,.038,(.047,.012,.009),960.)}
    rough, spec, weight, scale, coat, base, freq = props[kind]
    mat.diffuse_color = (*base,1.)
    mat.roughness = rough
    bs.inputs['Roughness'].default_value=rough
    bs.inputs['Specular IOR Level'].default_value=spec
    bs.inputs['Subsurface Weight'].default_value=weight
    bs.inputs['Subsurface Scale'].default_value=scale
    bs.inputs['Subsurface Radius'].default_value=(1.,.76,.39) if kind=='tooth' else (1.,.358,.212)
    bs.inputs['IOR'].default_value=1.483 if kind=='tooth' else 1.394
    bs.inputs['Coat Weight'].default_value=coat
    bs.inputs['Coat Roughness'].default_value=.131 if kind in ('tooth','tongue') else .221
    bs.inputs['Coat IOR'].default_value=1.337
    def make(typename, name, x,y):
        node = nodes.new('ShaderNode'+typename)
        node.label = name
        node.location=(x,y)
        return node
    col=make('Attribute','Intrinsic colour',-695,493)
    col.attribute_name=PIGMENT
    if kind=='recess':
        links.new(col.outputs['Color'],bs.inputs['Base Color'])
        return mat
    if kind in ('tongue', 'lining'):
        co=make('Attribute','Rest coordinates',-1160,-40)
        co.attribute_name=BIND
        space=co.outputs['Vector']
    else:
        co=make('TexCoord','Local millimetre field',-1160,-40)
        space=co.outputs['Object']
    noise=make('TexNoise','Scattering variation',-900,216)
    noise.inputs['Scale'].default_value=513. if kind=='tooth' else 394.
    noise.inputs['Detail'].default_value=3.4
    noise.inputs['Roughness'].default_value=.687
    links.new(space,noise.inputs['Vector'])
    bias=make('Math','Dampen contrast',-596,149)
    bias.operation='MULTIPLY_ADD'
    links.new(noise.outputs['Fac'],bias.inputs[0])
    bias.inputs[1].default_value=.217 if kind=='tooth' else .527
    bias.inputs[2].default_value=1.-bias.inputs[1].default_value*.5
    mix=make('MixRGB','Marbling',-238,444)
    mix.blend_type='MULTIPLY'
    mix.inputs[0].default_value=1.
    links.new(col.outputs['Color'],mix.inputs[1])
    links.new(bias.outputs[0],mix.inputs[2])
    if kind=='tooth':
        # Hairline craze in the enamel only. The signed line distance is
        # interpolated before thresholding so its width is independent of
        # the tessellation of a crown.
        attr=make('Attribute','Enamel field',-900,879)
        attr.attribute_name='Perikymata'
        field=make('SeparateXYZ','Depth and incidence',-656,891)
        links.new(attr.outputs['Vector'],field.inputs[0])
        mag=make('Math','Distance',-444,905)
        mag.operation='ABSOLUTE'
        links.new(field.outputs[0],mag.inputs[0])
        veil=make('Math','Polished fissure',-238,909)
        veil.operation='MULTIPLY_ADD'
        veil.inputs[1].default_value=-15.43
        veil.inputs[2].default_value=1.
        veil.use_clamp=True
        links.new(mag.outputs[0],veil.inputs[0])
        strength=make('Math','Edge fade',-33,886)
        strength.operation='MULTIPLY'
        links.new(veil.outputs[0],strength.inputs[0])
        links.new(field.outputs[1],strength.inputs[1])
        layer=make('MixRGB','Amber traces',173,736)
        layer.blend_type='MULTIPLY'
        layer.inputs[2].default_value=(.605,.445,.277,1.)
        links.new(strength.outputs[0],layer.inputs[0])
        links.new(mix.outputs[0],layer.inputs[1])
        links.new(layer.outputs[0],bs.inputs['Base Color'])
        links.new(field.outputs[2],bs.inputs['Subsurface Weight'])
    else:
        links.new(mix.outputs[0],bs.inputs['Base Color'])
    # Scales below 1 mm modulate wetness and the underlying surface.
    micro=make('TexNoise','Enamel relief' if kind=='tooth' else 'Stipple',-913,-143)
    micro.inputs['Scale'].default_value=freq
    micro.inputs['Detail'].default_value=2.73
    micro.inputs['Roughness'].default_value=.548
    links.new(space,micro.inputs['Vector'])
    gloss=make('Math','Salivary film',-315,69)
    gloss.operation='MULTIPLY_ADD'
    gloss.inputs[1].default_value=.239 if kind=='tooth' else .344
    gloss.inputs[2].default_value=rough-.5*gloss.inputs[1].default_value
    links.new(micro.outputs['Fac'],gloss.inputs[0])
    links.new(gloss.outputs[0],bs.inputs['Roughness'])
    bump=make('Bump','Microrelief',126,-228)
    bump.inputs['Distance'].default_value=.000018 if kind=='tooth' else .000073
    bump.inputs['Strength'].default_value=.23 if kind=='tooth' else .326
    if kind=='tooth':
        axial=make('VectorMath','Along crown',-882,-491)
        axial.operation='MULTIPLY'
        axial.inputs[1].default_value=(1.,1.,.126)
        links.new(space,axial.inputs[0])
        striae=make('TexNoise','Labial striae',-623,-491)
        striae.inputs['Scale'].default_value=3255.
        striae.inputs['Detail'].default_value=2.216
        links.new(axial.outputs[0],striae.inputs['Vector'])
        blend=make('MixRGB','Incisal polish',-324,-348)
        blend.inputs[0].default_value=.691
        links.new(micro.outputs['Fac'],blend.inputs[1])
        links.new(striae.outputs['Fac'],blend.inputs[2])
        links.new(blend.outputs[0],bump.inputs['Height'])
        bump.inputs['Distance'].default_value=.000042
        bump.inputs['Strength'].default_value=.31
    elif kind=='tongue':
        pap=make('TexVoronoi','Papillae',-909,-505)
        pap.distance='EUCLIDEAN'
        pap.voronoi_dimensions='3D'
        pap.feature='F1'
        pap.inputs['Scale'].default_value=1960.
        links.new(space,pap.inputs['Vector'])
        domes=make('Math','Filiform relief',-617,-444)
        domes.operation='MULTIPLY_ADD'
        domes.inputs[1].default_value=-.89
        domes.inputs[2].default_value=.85
        links.new(pap.outputs['Distance'],domes.inputs[0])
        blend=make('MixRGB','Fine stipple',-361,-325)
        blend.inputs[0].default_value=.6
        links.new(micro.outputs['Fac'],blend.inputs[1])
        links.new(domes.outputs[0],blend.inputs[2])
        links.new(blend.outputs[0],bump.inputs['Height'])
        bump.inputs['Distance'].default_value=.000152
        dorsal=make('Attribute','Dorsal surface',-600,-748)
        dorsal.attribute_name=DORSAL
        amp=make('Math','Papillary density',-223,-580)
        amp.operation='MULTIPLY_ADD'
        amp.inputs[1].default_value=.484
        amp.inputs[2].default_value=.134
        links.new(dorsal.outputs['Fac'],amp.inputs[0])
        links.new(amp.outputs[0],bump.inputs['Strength'])
    else:
        links.new(micro.outputs['Fac'],bump.inputs['Height'])
    links.new(bump.outputs['Normal'],bs.inputs['Normal'])
    if kind in ('tongue','gingiva','lining'):
        links.new(bump.outputs['Normal'],bs.inputs['Coat Normal'])
    return mat


def _pin_texture(mesh, local):
    # Soft tissues carry their texture through shape keys and jaw motion.
    attr=mesh.attributes.new(BIND,'FLOAT_VECTOR','POINT')
    attr.data.foreach_set('vector',np.ascontiguousarray(local,np.float32).ravel())


def _recess_mesh(parent,upper,lower,material,rim_count):
    """An open cheek wall with a capped back and a lip-matched front rim.

    Reduce samples per ring towards the pharynx to keep the final cap
    regular. The front edge shares all 464 samples of this portrait.
    """
    import bpy
    bowl,pigment=_recess(rim_count)
    sections=[]
    step=1
    for i in range(len(bowl)):
        if i in (2,4,7,14) and rim_count%(step*2)==0:
            step*=2
        sections.append(np.arange(i*rim_count,(i+1)*rim_count,step))
    ids=np.concatenate(sections)
    def reduce_rings(a):
        return np.vstack((a.reshape(-1,3)[ids],a[-1].mean(0)))
    points=reduce_rings(bowl)
    local=(points-points.mean(0))*MM
    faces=[]
    first=0
    for i,indices in enumerate(sections):
        n=len(indices)
        second=first+n
        for j in range(n):
            a,b=first+j,first+(j+1)%n
            if i+1==len(sections):
                faces.append((a,b,second))
            elif n==len(sections[i+1]):
                faces.append((a,b,b+n,a+n))
            elif j%2==0:
                c=first+(j+2)%n
                u,v=second+j//2,second+(j//2+1)%(n//2)
                faces.extend(((a,b,u),(b,v,u),(b,c,v)))
        first=second
    mesh=bpy.data.meshes.new('Buccal recess')
    mesh.from_pydata(local.tolist(),[],faces,shade_flat=False)
    mesh.materials.append(material)
    mesh.update()
    attr=mesh.color_attributes.new(name=PIGMENT,type='FLOAT_COLOR',domain='POINT')
    rgba=np.column_stack((reduce_rings(pigment),np.ones(len(points))))
    attr.data.foreach_set('color',np.ascontiguousarray(rgba,dtype=np.float32).ravel())
    obj=bpy.data.objects.new('Buccal recess',mesh)
    parent.objects.link(obj)
    obj.parent=upper
    obj.location=points.mean(0)*MM
    obj['oral_part']='recess'
    obj['oral_rim_count']=int(rim_count)
    _hinge_mesh(obj,lower,_ramp(points[:,2],-61.,-85.))
    return obj


def _mesh(name, collection, root, part, mat, grid, colors, keys=None, dorsal=None):
    """A swept ring grid with outward winding after portrait-space conversion."""
    import bpy
    from mathutils import Vector
    rows, cols, _ = grid.shape
    def capped(a):
        a = np.broadcast_to(a,grid.shape)
        return np.vstack((a.reshape(-1,3),a[-1].mean(0),a[0].mean(0)))
    points = capped(grid)
    n = rows*cols
    r = np.arange(n).reshape(rows,cols)
    q = r[:-1].ravel()
    q1 = np.roll(r[:-1],-1,axis=1).ravel()
    faces = np.stack((q,q1,q1+cols,q+cols),axis=1)
    pole = np.full(cols,n)
    last = np.stack((r[-1],np.roll(r[-1],-1),pole),axis=1)
    first = np.stack((np.roll(r[0],-1),r[0],pole+1),axis=1)
    caps = np.vstack((last,first))
    offset = points.mean(axis=0)
    local = (points-offset)*MM
    # Determine outward winding per piece.
    a,b,c,d = local[faces].transpose(1,0,2)
    volume6 = (a*(np.cross(b,c)+np.cross(c,d))).sum()
    if volume6 < 0:
        faces = faces[:,::-1]
        caps = caps[:,::-1]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(local.tolist(),[],faces.tolist()+caps.tolist(),shade_flat=False)
    mesh.materials.append(mat)
    mesh.update()
    atr=mesh.color_attributes.new(name=PIGMENT,type='FLOAT_COLOR',domain='POINT')
    col = capped(colors)
    rgba = np.column_stack((col,np.ones(len(col))))
    atr.data.foreach_set('color',np.ascontiguousarray(rgba,dtype=np.float32).ravel())
    if dorsal is not None:
        _pin_texture(mesh,local)
        mask=mesh.attributes.new(DORSAL,'FLOAT','POINT')
        values=np.r_[dorsal.ravel(),dorsal[-1].mean(),dorsal[0].mean()]
        mask.data.foreach_set('value',values.astype(np.float32))
    if part=='tooth':
        tooth = int(name[:2])
        half = cols//2
        tangent = grid[8,0]-grid[8,half]
        tangent[2]=0.
        tangent /= np.linalg.norm(tangent)
        across = (points-offset)@tangent
        direction = 1 if tooth<30 else -1
        z = points[:,2]*direction
        h = z-z.min()
        phase = tooth*1.416
        trace = across-(1.786*np.sin(phase)+.129*h-.009*h*h)
        trace += .042*np.sin(3.17*h+phase)+.021*np.sin(8.7*h+phase*.5)
        exposure = _ramp(h,.1,.87)*_ramp(h,6.41,3.97)
        exposure *= (.072+.131*np.sin(phase+.25)**2) if tooth%10<=3 else .027
        scatter = .158+.244*_ramp(h,5.,.39)
        crown = mesh.attributes.new('Perikymata','FLOAT_VECTOR','POINT')
        crown.data.foreach_set('vector',np.ascontiguousarray(_xyz(trace,exposure,scatter),np.float32).ravel())
    obj = bpy.data.objects.new(name,mesh)
    collection.objects.link(obj)
    obj.parent = root
    obj.location = Vector(offset*MM)-root.location
    obj['oral_part'] = part
    if keys:
        obj.shape_key_add(name='Basis',from_mix=False)
        for key,delta in keys.items():
            block=obj.shape_key_add(name=key,from_mix=False)
            pts = np.ascontiguousarray(local+capped(delta)*MM,dtype=np.float32)
            block.data.foreach_set('co',pts.ravel())
            if key==TONGUE_KEYS[-1]:
                block.slider_min=-1.
    sub=obj.modifiers.new('Polished limit surface','SUBSURF')
    sub.levels=0
    sub.render_levels=1
    sub.show_only_control_edges=True
    return obj


def _handle(name, collection, center):
    import bpy
    obj = bpy.data.objects.new(name,None)
    collection.objects.link(obj)
    obj.empty_display_type='PLAIN_AXES'
    obj.empty_display_size=.007
    obj.location=center*MM
    obj.show_in_front=False
    return obj


def build(parent, *, rim_count=464):
    """Build a complete mouth under parent, returning upper and lower handles.

    The lower handle has a rest transform of (0, .079, -.018) metres. Its
    positive local X rotation opens the bite. Each tooth pivots on its own
    centre and carries its FDI identifier, so it remains editable.
    rim_count must match the inner lip ring when binding a different head.
    """
    import bpy
    mats = {k:_material(name,k) for k,name in [
        ('tooth','Enamel  /  mature ivory'),
        ('gingiva','Gingiva  /  stippled'),
        ('tongue','Tongue  /  papillae'),
        ('palate','Palate  /  rugae'),
        ('recess','Oral recess  /  oxblood')]}
    upper = _handle('Maxilla  |  rest',parent,np.zeros(3))
    lower = _handle('Mandible  |  hinge',parent,HINGE)
    labels = ('Central','Lateral','Canine','First premolar','Second premolar',
              'First molar','Second molar')
    for handle, prefix, upper_arch in ((upper,'Upper',True),(lower,'Lower',False)):
        arc = _Arch(upper_arch)
        collection = bpy.data.collections.new(prefix+'  /  dental arch')
        parent.children.link(collection)
        for side in (-1,1):
            quadrant = ((1 if side<0 else 2) if upper_arch else (4 if side<0 else 3))
            for i,label in enumerate(labels):
                fdi = 10*quadrant+i+1
                obj = _mesh(f'{fdi:02d}  |  {label}',collection,handle,'tooth',
                            mats['tooth'],*arc.crown(side,i))
                obj['FDI'] = fdi
        _mesh(prefix+'  |  Gingival margin',collection,handle,'gingiva',
              mats['gingiva'],*arc.gingiva())
    _mesh('Palate  |  rugae',parent,upper,'palate',mats['palate'],*_palate())
    _recess_mesh(parent,upper,lower,mats['recess'],rim_count)
    _mesh('Sublingual floor',parent,lower,'floor',mats['palate'],*_floor())
    tongue_pts,rose,keys,free,dorsal=_dorsum()
    lingual=_mesh('Tongue  |  articulation',parent,lower,'tongue',mats['tongue'],tongue_pts,rose,keys,dorsal=dorsal)
    # The posterior tongue remains partially supported when opening the jaw.
    rest=_ramp(-tongue_pts[...,1],14.,52.)*(1.-_ramp(-tongue_pts[...,1],64.,76.))
    rest*=.39*(.82+.18*_ramp(tongue_pts[...,2],-89.,-73.))*free
    _hinge_mesh(lingual,upper,np.r_[rest.ravel(),rest[-1].mean(),rest[0].mean()],'Lingual root')
    # During an alveolar articulation the free tongue rises toward a target
    # in the upper arch instead of falling with the open lower jaw.
    depth=-tongue_pts[...,1]
    reach = np.minimum(1.-rest,(1.-_ramp(depth,16.,45.))*free)
    # At the back, high vowels aim toward the vault without dragging
    # the tongue root out of the moving floor.
    vault = _ramp(depth,16.,22.)*(1.-_ramp(depth,42.,62.))
    vault *= (.95+.05*_ramp(tongue_pts[...,2],-85.,-76.))*free
    vault *= np.maximum(.984-rest-reach,0.)
    vault *= 1.-_ramp(-tongue_pts[...,2],78.,84.)*(1.-_ramp(depth,25.,36.))
    for mass,label,key in ((reach,'Tongue apex',TONGUE_KEYS[0]),
                           (vault,'Dorsal arch',TONGUE_KEYS[2])):
        weights=np.r_[mass.ravel(),mass[-1].mean(),mass[0].mean()]
        mod=_hinge_mesh(lingual,upper,weights,label)
        _drive_by_key(mod,'strength',lingual.data.shape_keys.key_blocks[key])
    return upper,lower


def line_lips(upper, lower, head, feat):
    """Optional inner cheek lining following the head's finished shape keys.

    Bind at the handles' rest transforms. feat is the portrait construction
    array indexed by head vertices. Only keys moving the inner lips are passed
    through, with built-in Blender property drivers (no scripted expressions).
    """
    import bpy
    bpy.context.view_layer.update()
    keys = head.data.shape_keys
    source = keys.reference_key.data if keys else head.data.vertices
    feat = np.asarray(feat)
    if len(feat)!=len(source):
        raise ValueError('Portrait feature indices do not match this head.')
    idx = np.flatnonzero((np.abs(feat[:,0])==2)&(np.abs(feat[:,1]+10.)<.01))
    prv = np.flatnonzero((np.abs(feat[:,0])==2)&(np.abs(feat[:,1]+8.)<.01))
    size = len(idx)
    if size<16 or size!=len(prv):
        raise ValueError('Missing inner lip return loops at -10 and -8 mm.')
    xf = np.array(upper.matrix_world.inverted()@head.matrix_world,dtype=float)
    def samples(data):
        positions=np.empty((len(data),3),dtype=np.float32)
        data.foreach_get('co',positions.ravel())
        pos=positions[np.vstack((idx,prv))]
        return (pos@xf[:3,:3].T+xf[:3,3])/MM
    basis=samples(source)
    recess=next(obj for obj in upper.children if obj.get('oral_part')=='recess')
    if recess['oral_rim_count']!=size:
        raise ValueError(f'This head requires build(parent, rim_count={size}).')
    # The mouth is traced clockwise from the anatomical right commissure.
    # Reuse the exact aperture, in reverse order, for the other boundary
    # of this ribbon. The two rings also have identical mandibular weights.
    idx_rear=(size//2-np.arange(size))%size
    aperture=_recess(size)[0]
    anchor=aperture[0][idx_rear]
    # Mirror the first cheek-wall derivative to prevent a sharp internal
    # ridge under grazing light. Extend the same tangent in the jaw weights.
    tangent=aperture[1][idx_rear]-anchor
    lead=.285
    ts=np.array([0.,.0,.010,.028,.064,.122,.214,.34,.486,.629,.756,.866,.949,1.])[:,None]
    turn=np.array([0.,.069,.076,.035]+[0.]*10)[:,None]
    def geometry(pair):
        edge, prev = pair
        d=anchor-edge
        corner=_ramp(np.abs(anchor[:,0]+.61),29.,38.21)
        travel=np.broadcast_to(ts[...,None],(len(ts),size,3)).copy()
        # First turn away from the oral opening, then round the fold in front
        # of the roots. This keeps the lining clear of exposed tooth surfaces.
        travel[:,:,1]=_ramp(ts,.692-.432*corner,1.)
        first=turn*(1.-.5*corner)
        q=edge[None]+travel*d[None]+first[...,None]*(edge-prev)
        # Retain vertical movement at the raised commissures before
        # easing into the fixed aperture of the buccal recess.
        q[...,2]+=.7*corner*(ts-_ramp(ts,.32,1.))*(edge[:,2]-basis[0,:,2])
        fold=.759*_ramp(ts,.012,.126)-2.4*corner*_ramp(ts,0.,.126)
        # At the lower root, forward travel changes from the lip keys to
        # the moving mandible. Avoid applying both offsets in full.
        fade=.43+.57*_ramp(anchor[:,2],-61.,-85.)
        carry=fade*ts*(edge[:,1]-basis[0,:,1])
        q[...,1]+=(fold-carry)*(1.-travel[:,:,1])
        q[...,1]-=.27*corner*_ramp(ts,0.,.021)*(1.-_ramp(ts,.043,.164))
        q[-2]=anchor-lead*tangent
        q[-1]=anchor
        return q
    grid=geometry(basis)
    shape=grid.shape
    pigment=_lerp(np.array([.257,.060,.057]),np.array([.062,.011,.008]),
                  _ramp(ts,.02,.95)[...,None])
    pigment=np.broadcast_to(pigment,shape)
    r=np.arange(np.prod(shape[:2])).reshape(-1,size)
    q=r[:-1].ravel()
    nxt=np.roll(r[:-1],-1,axis=1).ravel()
    faces=np.stack((q,q+size,nxt+size,nxt),axis=1)
    origin=grid.mean((0,1))
    local=(grid.reshape(-1,3)-origin)*MM
    name='Vestibule  |  inner lips'
    m=bpy.data.meshes.new(name)
    m.from_pydata(local.tolist(),[],faces.tolist(),shade_flat=False)
    _pin_texture(m,local)
    m.materials.append(_material('Mucosa  /  lip return','lining'))
    color=m.color_attributes.new(name=PIGMENT,type='FLOAT_COLOR',domain='POINT')
    rgba=np.column_stack((pigment.reshape(-1,3),np.ones(len(local))))
    color.data.foreach_set('color',np.ascontiguousarray(rgba,dtype=np.float32).ravel())
    m.update()
    ob=bpy.data.objects.new(name,m)
    upper.users_collection[0].objects.link(ob)
    ob.parent=upper
    ob.location=origin*MM
    ob['oral_part']='vestibule'
    if keys:
        ob.shape_key_add(name='Basis',from_mix=False)
        for key in keys.key_blocks:
            if key==keys.reference_key:
                continue
            ref=key.relative_key
            delta=samples(key.data)-(basis if ref==keys.reference_key else samples(ref.data))
            if key.vertex_group:
                group=head.vertex_groups.get(key.vertex_group)
                if group:
                    def weight(i):
                        return next((g.weight for g in head.data.vertices[i].groups
                                     if g.group==group.index),0.)
                    delta*=np.array([[weight(i) for i in row] for row in (idx,prv)])[...,None]
            if np.abs(delta).max()<1.e-5:
                continue
            new=ob.shape_key_add(name=key.name,from_mix=False)
            new.slider_min=key.slider_min
            new.slider_max=key.slider_max
            pos=(geometry(basis+delta).reshape(-1,3)-origin)*MM
            new.data.foreach_set('co',np.ascontiguousarray(pos,dtype=np.float32).ravel())
            _drive_by_key(new,'value',key)
            _drive_by_key(new,'mute',key,'mute')
    weights=_ramp(anchor[:,2],-61.,-85.)*ts
    behind=_ramp((anchor+tangent)[:,2],-61.,-85.)
    weights[-2]=np.clip(weights[-1]-lead*(behind-weights[-1]),0.,1.)
    _hinge_mesh(ob,lower,weights)
    # The two sides of the shared open edge must have the same limit curve.
    surface=next((m for m in head.modifiers if m.type=='SUBSURF'),None)
    if surface:
        for obj in (ob,recess):
            sub=obj.modifiers.new('Smooth wet margin','SUBSURF')
            sub.levels=surface.levels
            sub.render_levels=surface.render_levels
            sub.boundary_smooth=surface.boundary_smooth
            sub.show_viewport=surface.show_viewport
            sub.show_render=surface.show_render
            sub.show_only_control_edges=True
    return ob


_WET_COORD='Oral · lip depth'
_WET_RECESS=(.026,.0045,.0052)


def finish_lips(head,feat,lining=None):
    """Finish the portrait material on the inside of the rolled lip.

    Pass the object returned by line_lips as the third argument to carry
    the deep mucosal colour across the shared edge. No changes are made
    to grey studies that do not use the portrait's mucosal material.
    """
    import bpy
    mesh=head.data
    if len(mesh.materials)<3:
        return None
    feat=np.asarray(feat,dtype=float)
    if len(feat)!=len(mesh.vertices):raise ValueError('Expected head feature table')
    old=mesh.materials[2]
    if not old or 'Buccal lining' not in old.name:
        return None
    m=old.copy() if old.users>1 else old
    m.diffuse_color=(.162,.047,.043,1.)
    m.roughness=.344
    m.use_nodes=True
    nodes,links=m.node_tree.nodes,m.node_tree.links
    nodes.clear()
    # Intrinsic coordinates follow the rolled edge even as a lip stretches.
    idx=np.flatnonzero(abs(feat[:,0])==2)
    x=np.clip((feat[idx,2]+.58)/28.28,-1.,1.)
    y=np.sqrt(np.maximum(0.,1.-x*x))*np.sign(feat[idx,0])
    coords=np.zeros((len(feat),3),np.float32)
    coords[idx,0]=x*28.28
    coords[idx,1]=y*8.76
    coords[idx,2]=-feat[idx,1]
    attr=mesh.attributes.get(_WET_COORD) or mesh.attributes.new(_WET_COORD,'FLOAT_VECTOR','POINT')
    attr.data.foreach_set('vector',coords.ravel())
    def node(kind,name,x,y):
        nd=nodes.new('ShaderNode'+kind)
        nd.name=name
        nd.label=name
        nd.location=(x,y)
        return nd
    def linear(name,field,scale,offset,x,y,clamp=False):
        n=node('Math',name,x,y)
        n.operation='MULTIPLY_ADD'
        n.use_clamp=clamp
        n.inputs[1].default_value=scale
        n.inputs[2].default_value=offset
        links.new(field,n.inputs[0])
        return n.outputs[0]
    def noise(name,space,scale,detail,x,y):
        n=node('TexNoise',name,x,y)
        links.new(space,n.inputs['Vector'])
        n.inputs['Scale'].default_value=scale
        n.inputs['Detail'].default_value=detail
        n.inputs['Roughness'].default_value=.618
        return n.outputs['Fac']
    def multiply(name,color,factor,x,y):
        n=node('MixRGB',name,x,y)
        n.blend_type='MULTIPLY'
        n.inputs[0].default_value=1.
        links.new(color,n.inputs[1])
        links.new(factor,n.inputs[2])
        return n.outputs[0]
    def mix(name,a,b,t,x,y):
        n=node('MixRGB',name,x,y)
        if isinstance(t,float):n.inputs[0].default_value=t
        else:links.new(t,n.inputs[0])
        links.new(a,n.inputs[1])
        links.new(b,n.inputs[2])
        return n.outputs[0]
    co=node('Attribute','Rolled lip • millimetres',-1730,0)
    co.attribute_name=_WET_COORD
    sep=node('SeparateXYZ','Depth',-1480,624)
    links.new(co.outputs['Vector'],sep.inputs[0])
    r=sep.outputs[2]
    z=linear('Depth through mucosa',r,.1,0.,-1238,650,True)
    ramp=node('ValToRGB','Blood-rich return',-950,541)
    rr=ramp.color_ramp
    rr.interpolation='EASE'
    rr.elements[0].color=(.341,.104,.078,1.)
    rr.elements[1].color=(*_WET_RECESS,1.)
    for pos,col in [(.055,(.263,.062,.056)),(.141,(.162,.032,.031)),(.301,(.079,.016,.016)),(.54,(.048,.0081,.0092)),(.826,(.031,.0051,.0061))]:
        rr.elements.new(pos).color=(*col,1.)
    links.new(z,ramp.inputs[0])
    pigment=ramp.outputs[0]
    # Reuse the existing packed reflectance atlas to join the dry lip.
    source=mesh.materials[0]
    images=source.node_tree.nodes if source and source.node_tree else []
    src=next((n for n in images
        if n.type=='TEX_IMAGE' and n.image and ('eflectance' in n.label or 'pigment' in n.image.name)),None)
    if src and mesh.uv_layers.get('Portrait'):
        uv=node('UVMap','Facial atlas',-1240,1035)
        uv.uv_map='Portrait'
        tex=node('TexImage','Vermilion',-915,999)
        tex.image=src.image
        links.new(uv.outputs[0],tex.inputs[0])
        blend=linear('Join at wet line',r,1.52,.027,-648,786,True)
        pigment=mix('Wet border',tex.outputs[0],pigment,blend,-427,591)
    warp=node('VectorMath','Along the folds',-1450,6)
    warp.operation='MULTIPLY'
    warp.inputs[1].default_value=(.98,.9,.26)
    links.new(co.outputs['Vector'],warp.inputs[0])
    relief=noise('Vertical folds',warp.outputs[0],.79,3.12,-1170,-3)
    stipple=noise('Salivary film',co.outputs['Vector'],3.875,2.43,-1157,-414)
    shade=linear('Fold colour',relief,1.01,.495,-899,100)
    col=multiply('Tissue variation',pigment,shade,-202,484)
    height=mix('Fold profile',relief,stipple,.284,-652,-267)
    bump=node('Bump','Fold relief',-416,-315)
    bump.inputs['Distance'].default_value=.000154
    bump.inputs['Strength'].default_value=.332
    links.new(height,bump.inputs['Height'])
    gloss=linear('Film breakup',stipple,.19,.245,-377,74)
    bs=node('BsdfPrincipled','Mucosa',158,504)
    links.new(col,bs.inputs['Base Color'])
    links.new(gloss,bs.inputs['Roughness'])
    links.new(bump.outputs[0],bs.inputs['Normal'])
    links.new(bump.outputs[0],bs.inputs['Coat Normal'])
    for k,v in [('IOR',1.39),('Specular IOR Level',.285),('Coat Weight',.107),('Coat IOR',1.336),
                ('Coat Roughness',.263),('Subsurface Weight',.52),('Subsurface Scale',.00128),('Subsurface Radius',(1.,.42,.236))]:
        bs.inputs[k].default_value=v
    out=node('OutputMaterial','Surface',533,481)
    links.new(bs.outputs[0],out.inputs['Surface'])
    mesh.materials[2]=m
    if lining and lining.get('oral_part')=='vestibule':
        attr=lining.data.color_attributes[PIGMENT]
        n=len(attr.data)
        rgba=np.empty((n,4),np.float32)
        attr.data.foreach_get('color',rgba.ravel())
        rgba[:,:3]=_WET_RECESS
        # The last, buried strips also match the colour on the rear rim.
        count=np.count_nonzero(np.abs(feat[idx,1]+10.)<.01)
        if count and n%count==0:
            wall=_recess(count)[1][0][(count//2-np.arange(count))%count]
            t=_ramp(np.linspace(0.,1.,n//count),.69,.989)
            rgba[:,:3]=_lerp(np.array(_WET_RECESS),wall,t[:,None,None]).reshape(-1,3)
        attr.data.foreach_set('color',rgba.ravel())
        lining.data.update()
    mesh.update()
    return m
