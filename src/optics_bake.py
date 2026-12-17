"""Deterministic, stand-alone generation of all eye maps.

Run with regular Python (NumPy and OpenCV). No images, scans or model inputs.
Dimensions and optical relief are in millimetres. RGB pigment is encoded in
sRGB PNG, coverage and relief are data, without a display transfer function.
"""
from pathlib import Path
import sys
import math
import cv2 as cv
import numpy as np

OUT = Path(__file__).with_name("optics_maps")
OUT.mkdir(exist_ok=True)
TAU = 2.0 * np.pi
cv.setNumThreads(2)


def sat(v):
    return np.clip(v, 0., 1.)


def smooth(a, b, v):
    t = sat((v - a) / (b - a))
    return t * t * (3. - 2. * t)


def band(x, centre, width):
    return np.exp(-((x - centre) / width) ** 2)


def blend(x, y, f):
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    return x + (y - x) * f[..., None]


def rgb(x):
    return np.array(x, np.float32)


def write(file, matrix, linear=False, bits=8):
    data = sat(matrix)
    if linear:
        data = np.where(data < .0031308, data * 12.92,
                        1.055 * np.power(data, 1/2.4) - .055)
    if data.ndim == 3:
        data = data[:, :, ::-1]
    data = np.rint(data * (2**bits-1)).astype(np.uint8 if bits == 8 else np.uint16)
    ok = cv.imwrite(str(OUT / (file + ".png")), data,
                    [cv.IMWRITE_PNG_COMPRESSION, 6])
    assert ok
    print(file, data.shape, data.dtype, flush=True)


class Field:
    """Periodic spline noise. Axis u runs around the eye."""
    def __init__(self, w, h, seed):
        self.w, self.h = w, h
        self.rng = np.random.default_rng(seed)
        self.u, self.v = np.meshgrid(
            (np.arange(w, dtype=np.float32) + .5) / w,
            1 - (np.arange(h, dtype=np.float32) + .5) / h)

    def noise(self, nu, nv=None, u=None, v=None):
        rng = self.rng
        u = self.u if u is None else u
        v = self.v if v is None else v
        if nv is None:
            tex = rng.standard_normal((1, nu), dtype=np.float32)
            if u is self.u:
                return cv.remap(tex, u[:1]*nu, np.zeros_like(u[:1]),
                                cv.INTER_CUBIC, borderMode=cv.BORDER_WRAP)
            return cv.remap(tex, u*nu, np.zeros_like(u),
                            cv.INTER_CUBIC, borderMode=cv.BORDER_WRAP)
        tex = rng.standard_normal((nv+5, nu), dtype=np.float32)
        return cv.remap(tex, u*nu, v*nv+2.,
                        cv.INTER_CUBIC, borderMode=cv.BORDER_WRAP)


def hollows(field, u, v, collar):
    """Open lacunae in the anterior stroma and splay neighbouring fibres."""
    w, h = field.w, field.h
    rng = field.rng
    hole = np.zeros((h, w), np.float32)
    bend = np.zeros_like(hole)
    rim = np.zeros_like(hole)
    def carve(cx, cy, dx, dy, depth, slant=0.):
        # Only work over a local window. Periodic indexing at the azimuth seam.
        xx = np.arange(int(w*(cx-2.7*dx)), int(w*(cx+2.7*dx))) % w
        yy = np.arange(max(0, int(h*(1-cy-2.1*dy))), min(h, int(h*(1-cy+2.1*dy))))
        if not (len(xx) and len(yy)):
            return
        ij = np.ix_(yy, xx)
        y = (v[ij] - cy) / dy
        x = (((u[ij]-cx+.5) % 1.) - .5)/dx - y*slant
        q = x*x + y*y + .073*np.sin(11*x-3.7*y) + .086*np.sin(8*y-2.8*x)
        soft = np.exp(-q*.62)
        bend[ij] -= .57*x*soft*dx
        hole[ij] = np.maximum(hole[ij], depth*smooth(1.33, .20, q))
        rim[ij] = np.maximum(rim[ij], .86*depth*band(q, 1.12, .43))

    # Long, sinuous windows and smaller perforations near the collarette.
    for i in range(27):
        cx = (i+rng.uniform(-.451,.451))/27
        cy = collar[0, int(cx*w)%w] + rng.uniform(-.036,.126)
        dx = rng.uniform(.0036, .0136)
        dy = rng.uniform(.041, .120)
        carve(cx, cy, dx, dy, rng.uniform(.35,.91), rng.normal(0,.39))
        if rng.random() < .63:
            carve(cx+dx*.25, cy+dy*.68, dx*.51, dy*.68, .56, rng.normal(0,.4))
    for count, y0, y1, amp in [(92,.56,.84,.56), (55,.13,.52,.8)]:
        for _ in range(count):
            carve(rng.random(), rng.uniform(y0, y1), rng.uniform(.0018,.0058),
                  rng.uniform(.015,.062), rng.uniform(.22, amp), rng.normal(0,.34))
    return hole, bend, rim


def stromal_lace(flow, seed):
    """Warp fine tracer paths into the larger collagen folds."""
    H,W = flow.shape
    rng = np.random.default_rng(seed)
    tracer = np.zeros((H,W),np.uint8)
    # A smooth guide keeps each strand coherent over many texels.
    guide = cv.GaussianBlur(np.pad(flow,((0,0),(16,16)),mode='wrap'),
                           (0,0),sigmaX=3.,sigmaY=3.5)[:,16:-16]
    def interp(theta,t):
        x = (theta*W-.5) % W
        i = x.astype(np.int32)
        y = np.clip(np.rint((1-t)*H-.5).astype(np.int32),0,H-1)
        return guide[y,i]*(1.-(x-i)) + guide[y,(i+1)%W]*(x-i)
    for j in range(160):
        x0 = ((j+rng.uniform(-.46,.46))/160.) % 1.
        t0 = rng.uniform(.017,.17) if j%3 else rng.uniform(.14,.52)
        t1 = min(.87,t0+rng.uniform(.19,.69))
        birth = rng.uniform(-.0057,.0057)
        arc = rng.uniform(-.002,.002)
        w = rng.uniform(.4,.9)
        phase = rng.uniform(0.,TAU,3)
        for k in range(int(rng.integers(1,5))):
            start = max(.011,t0+rng.uniform(-.071,.071))
            end = min(.89,t1+rng.uniform(-.11,.11))
            if end-start < .12:
                continue
            s = np.linspace(0,1,round((end-start)*111)+1)
            t = start+s*(end-start)
            phi = (x0 + birth*(t-t0) + arc*np.sin(phase[0]+t*13.) +
                   .00087*np.sin(phase[1]+t*43.) + .00033*np.sin(phase[2]+t*96.))
            phi += rng.uniform(-.00127,.00127)+rng.uniform(-.0023,.0023)*s
            phi += rng.uniform(.00012,.00043)*np.sin(rng.uniform(0,TAU)+t*65.)
            theta = phi - w*interp(phi,t)
            theta = .61*theta+.39*(phi - w*interp(theta,t))
            thick = int(rng.choice([1,1,1,2,2,3,4]))
            strength=rng.uniform(.30,.91)
            fall = smooth(0.,.19,s)*smooth(1.,.75,s)
            points = np.stack([theta*W-.5,(1-t)*H-.5],axis=1)
            for dx in [-W,0,W]:
                if points[:,0].max()+dx < -3 or points[:,0].min()+dx > W+3:
                    continue
                ints = np.rint((points+[dx,0])*64).astype(np.int32)
                for i in range(len(ints)-1):
                    cv.line(tracer,tuple(ints[i]),tuple(ints[i+1]),
                            round(255*strength*fall[i]),thick,cv.LINE_AA,6)
    out = cv.GaussianBlur(np.pad(tracer,((0,0),(8,8)),mode='wrap'),
                          (0,0),sigmaX=.76,sigmaY=.83)[:,8:-8]
    return out.astype(np.float32)/255.


def iris(side):
    key = "L" if side == 1 else "R"
    f = Field(3072, 768, 30199 + 57*side)
    n, rng = f.noise, f.rng
    u, v = f.u, f.v
    # Distortion at five scales, widening from the pupil towards the limbus.
    warp = (.0044 * n(12, 3) + .0031 * n(29, 6) +
            .0016 * n(68, 9) + .00068 * n(136, 17) + .00028 * n(350, 50))
    jag = (.011*n(26,4) + .007*n(61,8) + .0045*n(122,20) +
           .0029*n(290,45) + .0016*n(654,125))
    collar = .245 + .036*n(10) + .023*n(31) + .011*n(77) + .005*n(170)
    crypt, flow, web = hollows(f, u + warp*.59, v + jag, collar)
    ang = u + warp + flow
    pos = v + jag
    # Collagen bundles split and cross in a shallower, second layer.
    bundle = .60*n(144, 7, ang, pos) + .42*n(273, 10, ang, pos)
    loose = .68*n(38,3,ang,pos) + .47*n(92,6,ang,pos)
    threads = .77*n(514,15,ang,pos) + .56*n(1080,27,ang,pos)
    fly = ang + .0039*n(39,4) + .0015*n(80,8)
    net = .7*n(605,12,fly,pos) + .43*n(325,7,fly,pos)
    fine = .74*n(1370,82,ang,pos) + .44*n(1880,223,ang,pos)
    tangles = .54*n(182,26) + .44*n(490,128) + .31*n(1340,365)
    fluff = .48*n(94,19) + .29*n(430,97)
    # Narrow branching fibres, interleaved with shadowed spaces.
    tendon = smooth(.38, 1.65, threads + .38*bundle)
    crossing = smooth(.49, 1.45, net + .22*loose) * smooth(-.9,.85,fluff)
    # Short protein bundles sway and branch over the larger stromal bays.
    sway = .00117*n(31,15) + .00067*n(74,26) + .00036*n(123,48)
    tube = band(n(482,5,ang+sway,pos),0.,.24)
    under = band(n(223,7,fly-sway,pos),0.,.27)
    mesh = band(n(366,11,u+warp*.76+sway,pos),0.,.24)
    lace = (.43*tube+.27*under+.31*mesh)
    lace *= smooth(-1.24,.86, .67*loose+.42*fluff + .42*n(79,9))
    sphincter = band(n(194,10,u+.35*warp+.00094*n(42,6),pos),0.,.332)
    sphincter *= smooth(.28,.08,pos)*smooth(.02,.054,pos)
    strings = stromal_lace(warp+flow,8810+71*side)
    collar_off = pos - collar
    ring = band(collar_off, .0, .019)
    ring2 = band(collar_off, .013, .046)
    edge = band(collar_off, -.023, .025)
    root = smooth(.047,.145,v)
    # Broken contraction furrows. They share a large curvature but are
    # independent in length, bevel width, phase and depth.
    groove = np.zeros_like(u)
    swell = np.zeros_like(u)
    long = .021*n(7) + .008*n(17) + .0018*n(85)
    for i, radius in enumerate((.515,.582,.617,.656,.718,.771,.816,.849)):
        span = sat(.125+.33*n(8)+.21*n(21))
        y = radius + .011*n(10) + .005*n(37)+long+jag*.36
        width = rng.uniform(.0044,.0111)
        groove += span * band(v,y,width)
        swell += span * band(v,y+.011,width*1.28)
    # Occasional pale and umber pigment islands in the ciliary zone.
    nevi = np.zeros_like(v)
    fleck = np.zeros_like(v)
    for i in range(30):
        a = rng.random()
        t = rng.uniform(.175,.77) if i < 10 else rng.uniform(.53,.77)
        x = ((ang-a+.5)%1. - .5) / rng.uniform(.0016,.0054)
        y = (pos-t) / rng.uniform(.008,.031)
        q = np.exp(-(x*x+y*y)*.76)
        if i < 10:
            nevi += q*rng.uniform(.15,.70)
        else:
            fleck += q*rng.uniform(.25,.88)
    # Relief. Store a signed interval [-.20, +.20] mm in a 16-bit map.
    relief = (.018*loose + .012*bundle + .006*threads + .011*tendon +
              .004*fine + .007*tangles + .012*crossing + .006*fluff + .019*lace + .014*sphincter + .027*strings)
    relief = (relief*root*(1.-.62*crypt) + .048*ring2 + .019*ring -
              .086*crypt + .020*web - .029*groove + .017*swell -
              .009*edge + .01*fleck + .005*nevi)
    relief *= smooth(.005,.031,v) * smooth(.965,.78,v)
    # Slate blue in neutral light with muted sea glass and ochre flecks.
    # Colours represent diffuse pigments, not a photograph or baked light.
    base = rgb([.138,.211,.302] if side == 1 else [.148,.216,.289])
    tint = blend(base, [.202,.297,.298], smooth(-1.,1.55,n(13,2)+.22*n(32,6))* .7)
    tide = smooth(.04,.23,v + .025*loose)
    tint = blend([.062,.088,.127], tint, tide)
    pool = .52*band(collar_off,.04,.177)+.48*band(v,.26,.19)
    mineral = sat(.42+.26*n(12,2)+.27*loose + .25*bundle)
    tint = blend(tint, [.314,.26,.171], sat(pool*(.47*mineral+.11*ring)))
    # Cool wedges and warm mineral deposits break up the annulus.
    albedo = (.867 + .153*loose + .146*bundle + .107*threads + .22*tendon +
              .29*crossing + .067*tangles + .065*fine + .084*fluff +
              .14*ring2 + .19*ring - .13*edge - .28*groove + .12*swell + .62*lace + .39*sphincter + .719*strings)
    color = tint * np.clip(albedo,.24,2.26)[...,None]
    color = blend(color, [.039,.069,.108], sat(crypt*.80))
    color = blend(color, [.36,.45,.459], sat(.24*web + .47*fleck + .35*lace*crypt+.236*strings))
    color = blend(color, [.117,.073,.041], sat(nevi))
    outer = smooth(.584,.856,v + .036*loose + .013*n(14))
    color = blend(color, [.024,.037,.058], .963*outer)
    color = blend([.012,.008,.007], color, smooth(.009,.053,v+.006*threads+.009*bundle))
    write("Iris_"+key, color, linear=True)
    write("Stroma_"+key, relief/.4+.5, bits=16)



def blood_vessels(f, fine=False):
    """Tapering, gently sinuous branching trees in an azimuthal map."""
    rng = f.rng
    N = f.w*2
    scale = N / 40.
    origin = np.array([N/2, N/2], np.float64)
    buf = np.zeros((N, N), np.uint8)

    def branch(start, angle, reach, diameter, tint, stop, rank):
        steps = max(11, int(reach*rng.uniform(9.,15.)))
        dt = reach / steps
        t = np.linspace(0,1,steps+1)
        # Avoid uniformly wiggly vessels. The broad meander and local
        # deviations are independent along each vessel segment.
        a = rng.uniform(0,TAU,4)
        amp = rng.uniform(.64,1.21)
        yaw = (angle + amp*(.30*np.sin(a[0]+t*reach*1.26) +
                              .19*np.sin(a[1]+t*reach*3.55) +
                              .14*np.sin(a[2]+t*reach*7.65) +
                              .077*np.sin(a[3]+t*reach*13.08))
               + rng.normal(0,.105,t.size))
        walk = np.stack([np.cos(yaw), np.sin(yaw)],axis=1)
        pt = start + np.cumsum(walk,0)*dt
        dist = np.linalg.norm(pt,axis=1)
        cut = np.where((dist < stop) | (dist > 19.9))[0]
        q = cut[0] if len(cut) else len(pt)-1
        if q < 4:
            return
        tapered = (1-t*.82)*diameter*scale*(1+.055*np.sin(t*6.4+a[0]))
        falloff = smooth(0.,.13,t) if rank == 0 else 1.
        intensity = np.rint(255*tint*sat(tapered)*smooth(1.,.87,t)*falloff*smooth(q+1,q*.86,np.arange(t.size)))
        coords = ((pt*scale + origin)*64).astype(np.int32)
        for j in range(q):
            cv.line(buf, tuple(coords[j]), tuple(coords[j+1]),
                    int(intensity[j]), max(1,round(tapered[j]-.48)), cv.LINE_AA,6)
        if rank < 2 and reach > 1.6:
            for _ in range(int(rng.integers(2,5) if rank==0 else rng.integers(1,3))):
                k = int(rng.uniform(.09,.81)*q)
                sign = 1 if rng.random()>.5 else -1
                branch(pt[k]-walk[k]*dt*.35, yaw[k]+sign*rng.uniform(.35,1.01),
                       reach*rng.uniform(.23,.61), diameter*rng.uniform(.32,.62),
                       tint*rng.uniform(.63,.91), stop+rng.uniform(-.2,.42),rank+1)

    if fine:
        # Superficial capillaries. Several short delicate branches end near
        # the limbus, rather than all radiating from the equatorial plexus.
        for i in range(47):
            theta = (i+rng.random())/47*TAU
            start = rng.uniform(8.31,14.8)
            stop = rng.uniform(6.43, min(start-.7, 8.93))
            point = np.array([np.cos(theta), np.sin(theta)])*start
            branch(point, theta+np.pi+rng.normal(0,.52),
                   (start-stop)*rng.uniform(.84,1.8),
                   rng.uniform(.012,.041),rng.uniform(.29,.81),stop,0)
        return cv.resize(buf, (f.w,f.h), interpolation=cv.INTER_AREA).astype(np.float32)/255.

    for i in range(58):
        theta = (i+rng.random())/58*TAU
        start = rng.uniform(12.8,18.9)
        stop = rng.uniform(6.29,9.62)
        diameter = rng.uniform(.026,.069)
        if i % 12 == 1:
            diameter *= 1.25
        amp = rng.uniform(.26,.75)
        point = np.array([np.cos(theta), np.sin(theta)])*start
        branch(point, theta+np.pi+rng.normal(0,.30), (start-stop)*rng.uniform(.80,1.5),
               diameter, amp, stop, 0)
    # A second bed runs round the limbus, with its own finer interconnections.
    for i in range(25):
        theta = (i+rng.random())/25*TAU
        start = rng.uniform(8.2,13.1)
        point = np.array([np.cos(theta), np.sin(theta)])*start
        sense = -1 if i%2 else 1
        branch(point, theta+sense*rng.uniform(1.43,2.26),rng.uniform(2.1,5.2),
               rng.uniform(.019,.048), rng.uniform(.24,.62),6.52,0)
    return cv.resize(buf, (f.w,f.h), interpolation=cv.INTER_AREA).astype(np.float32)/255.


def globe(side):
    key = "L" if side == 1 else "R"
    f = Field(1792, 1792, 49009 + 35*side)
    n = f.noise
    x, z = (f.u-.5)*40., (f.v-.5)*40.
    d = np.hypot(x,z)
    theta = np.arctan2(x,z)
    brow = smooth(0.,1.,np.abs(z)/np.maximum(.01,d))
    pole = smooth(14.5,18.8,d)
    grain = n(72,72)*.40 + n(141,141)*.26 + n(370,370)*.18 + n(776,776)*.17
    mottles = .49*n(9,10) + .28*n(26,25) + .17*n(93,94) + grain*.21
    # Subtle vertical flattening. Keep the apparent limbus asymmetric.
    r = (12.1*np.sin(d/12.1) + .156*brow + .028*mottles +
         .012*grain + .041*np.sin(3*theta+.9*side) + .018*np.sin(theta*9+side))
    # Wet conjunctiva. Visible branches are superimposed on the capillary blush.
    bed = blood_vessels(f) * smooth(6.0,6.6,r)
    diffuse = cv.GaussianBlur(bed,(0,0),sigmaX=3.9)
    flush = cv.GaussianBlur(bed,(0,0),sigmaX=10)
    blood = cv.GaussianBlur(bed,(0,0),sigmaX=.54)
    sclera = blend([.452,.419,.388],[.386,.264,.245],
                   smooth(7.8,17.,d + 1.22*mottles + 1.35*brow))
    sclera = blend(sclera, [.460,.351,.318], sat(.128+.57*flush+.155*mottles))
    # Faint age-related warm plaques, biased to the medial limbus.
    patch = band(x,-side*7.17,.84)*band(z,.04,.89) + .47*band(x,side*7.34,1.28)*band(z,-.29,1.33)
    patch = sat(patch*(.59+.26*mottles+.18*grain))
    sclera = blend(sclera, [.479,.383,.197], .64*patch)
    sclera = blend(sclera, [.402,.142,.126], sat(1.48*diffuse + .84*flush))
    sclera = blend(sclera, [.280,.050,.053], sat(.750*blood))
    sclera *= (1. + .041*mottles + .011*grain)[...,None]
    # Arcus is a translucent pearl fringe inside a darker limbal contour.
    limbus = smooth(5.83,6.56,r+.041*mottles)
    pigment = blend([.047,.059,.077], sclera, limbus)
    arc_center = 5.225 + .037*np.sin(2.5*side+theta*3.) + .021*mottles
    arc_shape = band(r,arc_center,.214+.048*brow+.022*grain)
    arcus = arc_shape * (.148+.136*brow+.042*mottles+.013*grain)
    pigment = blend([.324,.356,.387], pigment, smooth(5.33,5.74,r))
    pigment = blend(pigment, [.441,.254,.243], pole)
    weight = smooth(5.53,5.99,r + .014*grain)
    weight = np.maximum(weight, arcus)
    # Height encoded over 36 microns. The cornea has a much smoother tear film.
    cornea = .0085*n(11,12) + .0024*n(19,25)
    relief = (.5 + cornea + smooth(5.2,6.65,r) *
              (.149*mottles+.076*grain+.18*blood+.151*diffuse+.20*patch))
    relief = .5 + (relief-.5)*(1.-pole)
    rough = .029 + (.096+.018*grain+.028*mottles)*smooth(5.31,6.23,r)
    rough = rough*(1.-pole)+.142*pole
    # A separate vascular density map permits an adjustable accent without
    # changing the underlying neutral pigment or its original vessel pattern.
    fine = blood_vessels(f, fine=True) * smooth(6.03,6.5,r)
    vascular = .78*blood + 1.29*fine + .83*diffuse + .21*flush
    vascular = cv.GaussianBlur(vascular,(0,0),sigmaX=.46)
    write("Capillary_"+key, vascular*(1.-pole))
    write("Tunic_"+key, pigment, linear=True)
    write("Interface_"+key, np.stack((weight,relief,rough),axis=-1))


if __name__ == "__main__":
    tasks = sys.argv[1:]
    for side in [-1,1]:
        if not tasks or "iris" in tasks:
            iris(side)
        if not tasks or "globe" in tasks:
            globe(side)
