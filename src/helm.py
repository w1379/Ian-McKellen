"""The helmet. An editable, layered hard-surface study for Blender / Cycles.

build(parent) puts a single static assembly in an existing Blender collection.
Construction is in millimetres, conversion to SI happens only on creating meshes.
+Y points towards the occiput. The origin is halfway between the corneal apices.
No imported geometry, images, or add-ons. The shape was designed from film stills
and measured, multi-angle product photography of the Doomsday costume.
"""
from math import pi, radians
from functools import lru_cache
import numpy as np
import bpy
import bmesh


# ---- Piecewise cubic design curves --------------------------------------

def _hermite(keys, at):
    """PCHIP tangents keep narrow notches, flat ledges and inflections intact."""
    k = np.asarray(keys, dtype=float)
    x, y = k[:, 0], k[:, 1:]
    dx = np.diff(x)[:, None]
    d = np.diff(y, axis=0) / dx
    g = np.zeros_like(y)
    g[0], g[-1] = d[0], d[-1]
    a, b = d[:-1], d[1:]
    w1, w2 = 2 * dx[1:] + dx[:-1], dx[1:] + 2 * dx[:-1]
    np.divide((w1 + w2) * a * b, w1 * b + w2 * a, out=g[1:-1], where=a * b > 0.)
    u = np.clip(np.asarray(at, dtype=float), x[0], x[-1])
    i = np.clip(np.searchsorted(x, u) - 1, 0, len(x) - 2)
    f = ((u - x[i]) / (x[i + 1] - x[i]))[..., None]
    r = f * f * (3. - 2. * f)
    q = y[i] * (1. - r) + y[i + 1] * r
    q += f * (1. - f) * dx[i] * ((1. - f) * g[i] - f * g[i + 1])
    return q[..., 0] if q.shape[-1] == 1 else q


@lru_cache(maxsize=48)
def _curvature(keys, level):
    k = np.asarray(keys, dtype=float)
    x, y = k[:, 0], k[:, 1:]
    dt = np.diff(x)
    n = len(x)
    m = np.zeros((n, n))
    a = np.zeros_like(y)
    d = np.diff(y, axis=0) / dt[:, None]
    i = np.arange(1, n - 1)
    m[i, i - 1], m[i, i + 1] = dt[:-1], dt[1:]
    m[i, i] = 2. * (dt[:-1] + dt[1:])
    a[i] = 6. * (d[1:] - d[:-1])
    m[0, 0] = m[-1, -1] = 1.
    if level:
        m[-1, -1], m[-1, -2] = 2 * dt[-1], dt[-1]
        a[-1] = -6 * d[-1]
    return x, y, np.linalg.solve(m, a)


def _silk(keys, at, level=False):
    """C2 continuity across wide highlights; option for zero slope at the end."""
    x, y, dd = _curvature(tuple(map(tuple, keys)), level)
    s = np.clip(at, x[0], x[-1])
    j = np.clip(np.searchsorted(x, s), 1, len(x) - 1)
    i = j - 1
    span = (x[j] - x[i])[..., None]
    u = (s - x[i])[..., None] / span
    w = 1. - u
    q = y[i] * w + y[j] * u + (span * span / 6.) * (w * (w*w - 1.) * dd[i] + u * (u*u - 1.) * dd[j])
    return q[..., 0] if q.shape[-1] == 1 else q


def _sample(nodes, step=1.0):
    """Exact knot interpolation with a maximum sample interval."""
    x = np.asarray(nodes)
    if x.ndim == 2:
        x = x[:, 0]
    return np.concatenate([np.linspace(a, b, max(1, int(np.ceil((b - a) / step))), endpoint=False)
                           for a, b in zip(x[:-1], x[1:])] + [x[-1:]])


def _xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), -1)


def _mix(a, b, t):
    return a * (1. - t) + b * t


# ---- Developed surfaces of the shell ------------------------------------

_EQUATOR, _CAP = 22., 94.
_GAUGE = 3.15
_POLE = _EQUATOR + (pi / 2) * _CAP
# z, transverse radius, front, back, near-frontal flattening
_BARREL = [
    (-130, 67., -6.4, 169., .045),
    (-117, 70.2, -9.25, 175., .063),
    (-100, 74.2, -14.7, 180., .098),
    (-82, 78.92, -18.63, 185., .135),
    (-64, 82.28, -19.62, 188.45, .136),
    (-45, 84.36, -20.28, 191., .133),
    (-25, 85.48, -22.16, 193.41, .139),
    (-3, 86.14, -23.03, 195.1, .111),
    (22, 86.48, -23.55, 196., .090),
]


def _meridian(z):
    z = np.asarray(z)
    return np.where(z <= _EQUATOR, z,
                    _EQUATOR + _CAP * np.arcsin(np.clip((z - _EQUATOR) / _CAP, 0, 1)))


def _section(m):
    """Continuous cross sections, from a tapered cheek guard into a domed cap."""
    m = np.asarray(m)
    lower = _silk(_BARREL, m, True)
    a = np.clip((m - _EQUATOR) / _CAP, 0, pi / 2)
    sn, cs = np.sin(a), np.cos(a)
    bulge = sn * sn
    x = 86.48 * cs * (1. + .216 * bulge)
    y = 87.75 - 3.8 * bulge
    r = 108.25 * cs * (1. + .103 * bulge)
    top = np.stack((x, y - r - 3.05 * cs ** 3, y + r, .090 * cs * cs), -1)
    sec = np.where((m <= _EQUATOR)[..., None], lower, top)
    return (*np.moveaxis(sec, -1, 0), np.where(m <= _EQUATOR, m, _EQUATOR + _CAP * sn))


def _skin(a, m, h=0.):
    """Angle from the forehead, meridian in mm, outward normal relief in mm."""
    a, m = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(m, dtype=float))
    rx, yf, yb, f, z = _section(m)
    s, c = np.sin(a), np.cos(a)
    cy, ry = .5 * (yf + yb), .5 * (yb - yf)
    q = 1. + f * s * s
    pos = _xyz(rx * s, cy - ry * c * q, z)
    if np.isscalar(h) and h == 0.:
        return pos
    da = _xyz(rx * c, ry * s * (q - 2 * f * c * c), 0.)
    dm = _skin(a, m + .01) - _skin(a, m - .01)
    normal = np.cross(da, dm)
    normal /= np.maximum(1.e-12, np.linalg.norm(normal, axis=-1, keepdims=True))
    normal = np.where((m >= _POLE - 1.e-6)[..., None], [0., 0., 1.], normal)
    return pos + np.asarray(h)[..., None] * normal


def _front_angle(x, z):
    r = _section(_meridian(z))[0]
    return np.arcsin(np.clip(np.asarray(x) / r, -.999999, .999999))


def _front(x, z, h=0.):
    return _skin(_front_angle(x, z), _meridian(z), h)


def _side(deg, z, h=0.):
    return _skin(np.deg2rad(deg), _meridian(z), h)


def _vault(beta, t, h=0.):
    """A second, pole-free atlas for flowing the inlays over the crown."""
    phi = np.arcsin(np.cos(beta) * np.sin(t))
    angle = np.arctan2(np.sin(beta), np.cos(beta) * np.cos(t))
    return _skin(angle, _EQUATOR + _CAP * phi, h)


# ---- Mesh assembly ------------------------------------------------------

_UV_JOBS = []


def _quads(idx, closed=False, wrap_rows=False):
    a = np.asarray(idx, dtype=np.int32)
    j = np.roll(a, -1, 1)
    q = np.stack((a, np.roll(a, -1, 0), np.roll(j, -1, 0), j), axis=-1)
    if not closed:
        q = q[:, :-1]
    if not wrap_rows:
        q = q[:-1]
    return q.reshape(-1, 4).tolist()


def _mesh(group, name, vertices, faces, mat=0, *, sharp=33, roundover=0.,
          pair=False, weld=False, wall=0., edge=None, segments=3, stride=0):
    """Convert design units to m. Weld charts, orient solids and finish edge breaks."""
    vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
    assert np.isfinite(vertices).all(), name
    ids = np.broadcast_to(mat, (len(faces),)).astype(np.int32)
    if pair:
        n = len(vertices)
        vertices = np.vstack((vertices, vertices * (-1., 1., 1.)))
        faces = list(faces) + [[i + n for i in reversed(f)] for f in faces]
        ids = np.tile(ids, 2)
    data = bpy.data.meshes.new(name)
    data.from_pydata((vertices * .001).tolist(), [], faces)
    used = set(np.unique(ids))
    if wall:
        used.update((LINING, GASKET))
    if edge is not None:
        used.add(edge)
    slots = np.zeros(len(_FINISH), dtype=np.int32)
    for slot, index in enumerate(sorted(used)):
        data.materials.append(_FINISH[index])
        slots[index] = slot
    data.polygons.foreach_set('material_index', slots[ids])
    bm = bmesh.new()
    bm.from_mesh(data)
    if weld:
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1.e-7)
        bmesh.ops.dissolve_degenerate(bm, edges=list(bm.edges), dist=3.e-8)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    if wall:
        # The dome is one continuous skin. Only genuinely open border edges
        # become the cut lip. A second surface follows its smooth inward offset.
        top = max(bm.faces, key=lambda f: f.calc_center_median().z)
        if top.normal.z < 0.:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        bm.normal_update()
        border = [(e.link_loops[0].vert, e.link_loops[0].link_loop_next.vert)
                  for e in bm.edges if len(e.link_loops) == 1]
        fs, vs = list(bm.faces), list(bm.verts)
        inside = {v: bm.verts.new(v.co - v.normal * (wall * .001)) for v in vs}
        for face in fs:
            bm.faces.new([inside[v] for v in reversed(list(face.verts))]).material_index = int(slots[LINING])
        for a, b in border:
            bm.faces.new((b, a, inside[a], inside[b])).material_index = int(slots[GASKET])
    bm.normal_update()
    for face in bm.faces:
        face.smooth = True
    limit = float(np.cos(np.deg2rad(sharp)))
    # A longitudinal edge can flatten almost completely as a detail tapers.
    # Treat the entire run consistently, so reflections do not break wherever
    # an angle happens to cross the threshold in the middle of a ribbon.
    runs = [[] for _ in range(stride)]
    for e in bm.edges:
        if e.is_manifold:
            e.smooth = e.link_faces[0].normal.dot(e.link_faces[1].normal) > limit
            if stride:
                a, b = e.verts[0].index, e.verts[1].index
                if abs(a - b) == stride:
                    runs[a % stride].append(e)
    if stride and roundover:
        for run in runs:
            curved = sum(e.smooth for e in run) > len(run) * .5
            for e in run:
                e.smooth = curved
        weight = bm.edges.layers.float.new("bevel_weight_edge")
        for e in bm.edges:
            e[weight] = 0. if e.smooth else 1.
    if wall:
        # Newly added vertices can reuse slots vacated by the weld.
        bm.verts.index_update()
        origin = np.empty(len(bm.verts), dtype=np.int32)
        for a, b in inside.items():
            origin[a.index] = origin[b.index] = a.index
    bm.to_mesh(data)
    bm.free()
    data.update()
    ob = bpy.data.objects.new(name, data)
    group.objects.link(ob)
    if roundover:
        mod = ob.modifiers.new("Edge break • %.2f mm" % roundover, 'BEVEL')
        mod.affect = 'EDGES'
        mod.limit_method = 'WEIGHT' if stride else 'ANGLE'
        mod.angle_limit = radians(sharp)
        mod.segments = segments
        mod.width = roundover * .001
        mod.use_clamp_overlap = True
        mod.harden_normals = True
        mod.miter_outer = 'MITER_ARC'
        if edge is not None:
            mod.material = int(slots[edge])
    return (ob, origin) if wall else ob


def _tube(group, name, points, mats=0, *, cap=None, loop=False, density=1., **kwargs):
    p = np.asarray(points)
    rows, cols = p.shape[:2]
    idx = np.arange(rows * cols).reshape(rows, cols)
    faces = _quads(idx, closed=True, wrap_rows=loop)
    ids = np.broadcast_to(mats, (rows if loop else rows - 1, cols)).ravel().tolist()
    if not loop:
        faces.extend((idx[0].tolist(), idx[-1, ::-1].tolist()))
        seal = ids[0] if cap is None else cap
        ids.extend((seal, seal))
    ob = _mesh(group, name, p, faces, ids, stride=cols, **kwargs)
    _UV_JOBS.append((_sweep_charts, ob, (rows, cols), loop, kwargs.get('pair', False), density))
    return ob


def _band(group, name, paths, profile, *, mode=_front, lift=0., pair=True, **kwargs):
    """A closed, swept moulding. The profile includes its own faces and finishes."""
    p = np.asarray(paths)
    a, b, h = np.moveaxis(np.asarray(profile), -1, 0)[:3]
    t = np.asarray(a)[None, :]
    r = _mix(p[:, 0:1], p[:, 2:3], t)
    s = _mix(p[:, 1:2], p[:, 3:4], t)
    heights = b[None, :] + np.asarray(lift)
    points = mode(r, s, heights)
    return _tube(group, name, points, np.asarray(h, dtype=int), pair=pair, **kwargs)


def _smooth_path(keys, step=1.):
    """Corresponding inner and outer guide points, with a shared arc parameter."""
    p = np.asarray(keys, dtype=float)
    seg = np.diff(p[:, :4], axis=0).reshape(-1, 2, 2)
    length = np.linalg.norm(seg, axis=-1).max(axis=-1)
    t = np.r_[0., np.cumsum(np.maximum(length, .001))]
    return _hermite(np.column_stack((t, p)), _sample(t, step))


def _mirror_path(path):
    return np.concatenate((path[:0:-1] * (-1., 1., -1., 1.), path), axis=0)


# ---- Metal and paint stack -----------------------------------------------

RED, OXIDE, STEEL, BRIGHT, BLUE, GASKET, LINING, BURNISH = range(8)
_FINISH = []
_RIM = 'Rim distances (mm)'
_CLOTH = 'Textile runs (mm)'


def _material_set():
    global _FINISH
    # All pieces have the same object origin and scale. Object coordinates therefore
    # produce a consistent grain size on long channels, tiny edges and the large dome.
    group = bpy.data.node_groups.new("Helmet  |  enamel, flake & handling", 'ShaderNodeTree')
    for name in ("Flake", "Wear", "Micro relief", "Orange peel", "Fissures", "Dust"):
        group.interface.new_socket(name=name, in_out='OUTPUT', socket_type="NodeSocketFloat")

    for name, description in (
            ('Edge polish', 'Polish and broken oxide on exposed metal ridges'),
            ('Hairlines', 'Fine intermittent scratches in the clear coat'),
            ('Dusting', 'Small specks resting on the surface')):
        s = group.interface.new_socket(name=name, in_out='INPUT', socket_type="NodeSocketFloat")
        s.subtype = 'FACTOR'
        s.min_value, s.max_value = 0., 1.
        s.default_value = 1.
        s.description = description

    def node(tree, kind, x, y, label):
        n = tree.nodes.new(kind)
        n.location = x, y
        n.label = label
        n.select = False
        n.width = max(n.width, 173 if len(label) >= 15 else 154)
        return n

    link = group.links.new
    vector = node(group, 'ShaderNodeTexCoord', -2110, 65, 'Common stock coordinates').outputs['Object']
    final = node(group, 'NodeGroupOutput', 1850, 669, 'Surface layers')

    def noise(x, y, label, scale, detail, roughness, source=vector, distort=0.):
        n = node(group, 'ShaderNodeTexNoise', x, y, label)
        link(source, n.inputs[0])
        for k, v in [('Scale', scale), ('Detail', detail), ('Roughness', roughness), ('Distortion', distort)]:
            n.inputs[k].default_value = v
        return n.outputs['Fac']

    def math(op, x, y, label, a, b, c=None, *, tree=group):
        n = node(tree, 'ShaderNodeMath', x, y, label)
        n.operation = op
        for i, f in enumerate([a, b, c]):
            if f is not None:
                if isinstance(f, (int, float)):
                    n.inputs[i].default_value = f
                else:
                    tree.links.new(f, n.inputs[i])
        return n

    def clipped(op, x, y, label, a, b, c=None):
        n = math(op, x, y, label, a, b, c)
        n.use_clamp = True
        return n.outputs[0]

    def amount(name, value, x, y):
        control = node(group, 'NodeGroupInput', x - 243, y - 252, 'Finish controls')
        for socket in control.outputs:
            if socket.name and socket.name != name:
                socket.hide = True
        return math('MULTIPLY', x, y, name, value, control.outputs[name]).outputs[0]

    def cells(y, label, scale, feature):
        n = node(group, 'ShaderNodeTexVoronoi', -1560, y, label)
        n.voronoi_dimensions = '3D'
        n.feature = feature
        link(vector, n.inputs[0])
        n.inputs['Scale'].default_value = scale
        return n.outputs['Distance']

    grain = noise(-1560, 1490, "Pearlescent grain", 7620., 1.35, .52)
    haze = noise(-1560, 995, "Handling", 83., 5.25, .66, distort=.24)
    peel = noise(-1560, 500, "Flow", 1415., 3.55, .59)
    v = node(group, 'ShaderNodeVectorMath', -1842, -50, "Wipe direction")
    v.operation = 'MULTIPLY'
    v.inputs[1].default_value = (.77, 1.27, 18.42)
    link(vector, v.inputs[0])
    rub = noise(-1560, 5, "Wipe marks", 434., 1.55, .60, v.outputs[0], .23)
    mask = clipped('MULTIPLY_ADD', -1290, -60, 'Sparse scuffs', rub, 12.8, -8.71)
    wiped = math('MULTIPLY', -1030, -82, 'Intermittent', mask, haze).outputs[0]

    # A narrow plane inside a small 3D cell scribes a short hairline mark.
    # Independent plane directions prevent the joins from forming a network.
    nick = cells(-490, "Scribed lines", 211., 'F1')

    def vector_math(op, x, y, label, arg, arg2=None):
        v = node(group, 'ShaderNodeVectorMath', x, y, label)
        v.operation = op
        link(arg, v.inputs[0])
        if arg2 is not None:
            if isinstance(arg2, tuple):
                v.inputs[1].default_value = arg2
            else:
                link(arg2, v.inputs[1])
        return v.outputs[1 if op == 'DOT_PRODUCT' else 0]

    delta = vector_math('SUBTRACT', -1290, -490, 'Centre', vector, nick.node.outputs['Position'])
    raw = vector_math('SUBTRACT', -1290, -768, 'Local orientation', nick.node.outputs['Color'],
                      (.5, .5, .5))
    axis = vector_math('NORMALIZE', -1030, -768, 'Plane normal', raw)
    s = vector_math('DOT_PRODUCT', -770, -745, 'Plane distance', axis, delta)
    dist = math('ABSOLUTE', -510, -736, 'Offset', s, None).outputs[0]
    line = clipped('MULTIPLY_ADD', -250, -721, 'Line width', dist, -26300., 1.15)
    limit = clipped('MULTIPLY_ADD', -1030, -1040, 'Fade at endpoints', nick, -5.2, 2.35)
    spot = noise(-1560, -985, "Disturbed patches", 301., 1.77, .58)
    cover = clipped('MULTIPLY_ADD', -1290, -1125, 'Break lines', spot, 10., -5.6)
    fade = math('MULTIPLY', -770, -1098, 'Reach', limit, cover).outputs[0]
    cuts = math('MULTIPLY', 9, -716, 'Nicks in the glaze', line, fade).outputs[0]
    # Handling polishes the most exposed quarter-millimetre of a bevel.
    # Scatter a few irregular losses of the blue oxide at its very edge.
    rim = node(group, 'ShaderNodeAttribute', -1560, 2450, 'Longitudinal ridges')
    rim.attribute_name = _RIM
    axes = node(group, 'ShaderNodeSeparateXYZ', -1290, 2450, 'From each rim')
    link(rim.outputs['Vector'], axes.inputs[0])
    gap = math('MINIMUM', -1030, 2450, 'Edge distance', axes.outputs[0], axes.outputs[1]).outputs[0]
    near = clipped('MULTIPLY_ADD', -770, 2450, 'Polish width', gap, -3.8, 1.18)
    exposed = math('MULTIPLY', -510, 2448, 'Rails only', near, axes.outputs[2]).outputs[0]
    exposed = amount('Edge polish', exposed, -251, 2448)
    marks = noise(-1560, 1985, "High points", 1816., 2.47, .645, distort=.125)
    bare = clipped('MULTIPLY_ADD', -1290, 1950, 'Oxide loss', marks, 11.4, -7.02)
    shine = math('MULTIPLY', 9, 1972, 'Contact', bare, exposed).outputs[0]
    cuts = amount('Hairlines', cuts, 252, -716)
    nicks = clipped('MULTIPLY_ADD', 503, -560, 'Metal flecks', shine, .82, cuts)
    scuff = math('MULTIPLY_ADD', 770, -353, 'Clear coat', nicks, 1.15, wiped).outputs[0]

    # A second, much finer field of isolated deposits breaks up the gloss.
    pits = cells(-1480, "Traces", 593., 'F1')
    r = math('MULTIPLY_ADD', -1290, -1480, 'Size', peel, .138, -.013).outputs[0]
    dust = math('SUBTRACT', -1030, -1480, 'Section', r, pits).outputs[0]
    residue = clipped('MULTIPLY', -770, -1480, 'Dust', dust, 19.5)
    residue = amount('Dusting', residue, -510, -1480)
    grain_floor = math('MULTIPLY', -1290, 1387, 'Flake', grain, .74).outputs[0]
    variation = math('MULTIPLY_ADD', -1030, 1309, 'Pigment', haze, .26, grain_floor).outputs[0]
    glint = math('MULTIPLY_ADD', -510, 1255, 'Edge glints', wiped, .23, variation).outputs[0]
    color = math('MULTIPLY_ADD', 508, 1320, 'Burnishing', exposed, .104, glint).outputs[0]
    satin = math('MULTIPLY_ADD', -1290, 964, 'Uneven gloss', haze, .211, -.1055).outputs[0]
    waviness = math('MULTIPLY_ADD', -1290, 492, 'Satin scatter', peel, .138, -.069).outputs[0]
    wear = math('ADD', -1030, 787, 'Mottling', satin, waviness).outputs[0]
    gloss = math('MULTIPLY_ADD', 1034, 882, 'Abrasion', scuff, .178, wear).outputs[0]
    dry = math('MULTIPLY_ADD', 1294, 829, 'Settled', residue, .28, gloss).outputs[0]
    friction = math('MULTIPLY_ADD', 1554, 772, 'Polishing', exposed, -.018, dry).outputs[0]
    relief = math('MULTIPLY_ADD', 1034, 535, 'Micro relief', wiped, -.39, grain).outputs[0]
    skin = math('MULTIPLY_ADD', 1034, 167, 'Glaze', scuff, -.63, peel).outputs[0]
    glaze = math('MULTIPLY_ADD', 1294, 102, 'Raised', residue, .29, skin).outputs[0]
    flow = noise(1294, -205, "Levelling", 216., 2.88, .54, distort=.13)
    finish = math('MULTIPLY_ADD', 1554, 68, 'Uneven film', flow, 2.24, glaze).outputs[0]
    for output, source in zip(final.inputs, [color, friction, relief, finish, nicks, residue]):
        link(source, output)

    def weave(tree, under):
        """Alternating bands of over-and-under yarn on the contact pads."""
        link = tree.links.new
        a = node(tree, 'ShaderNodeAttribute', -1815, -946, 'Unrolled cushion')
        a.attribute_name = _CLOTH
        split = node(tree, 'ShaderNodeSeparateXYZ', -1597, -956, 'Cloth axes')
        link(a.outputs['Vector'], split.inputs[0])

        def m(op, x, y, label, a, b=None, c=None):
            return math(op, x, y, label, a, b, c, tree=tree).outputs[0]

        def yarn(label, y, axis, interval):
            phase = m('MULTIPLY', -1375, y, label, axis, pi / interval)
            return m('COSINE', -1155, y, 'Profile', phase)

        u = yarn('Warp, 0.35 mm', -903, split.outputs[0], .35)
        v = yarn('Weft, 0.31 mm', -1355, split.outputs[1], .31)
        interlace = m('MULTIPLY', -934, -1123, 'Crossings', u, v)
        high = m('MULTIPLY_ADD', -705, -995, 'Over', interlace, .32, .68)
        low = m('MULTIPLY_ADD', -705, -1251, 'Under', interlace, -.32, .68)
        warp = m('MULTIPLY', -448, -895, 'Warp', high, m('ABSOLUTE', -932, -871, 'Wrap', u))
        weft = m('MULTIPLY', -448, -1311, 'Weft', low, m('ABSOLUTE', -932, -1354, 'Wrap', v))
        top = m('MAXIMUM', -223, -1114, 'Nap', warp, weft)
        layer = node(tree, 'ShaderNodeBump', 174, -603, 'Cloth relief')
        layer.inputs['Strength'].default_value = .30
        layer.inputs['Distance'].default_value = .000091
        link(top, layer.inputs['Height'])
        link(under, layer.inputs['Normal'])
        return layer.outputs[0]

    def make(name, rgb, metallic, rough, coat, clear, grain_um, peel_um,
             variation=.35, sheen=0., bare=.32):
        mat = bpy.data.materials.new("Helmet  |  " + name)
        if mat.node_tree is None:
            mat.use_nodes = True
        mat.diffuse_color = (*rgb, 1.)
        mat.metallic, mat.roughness = metallic, rough
        t = mat.node_tree
        t.nodes.clear()
        ln = t.links.new
        output = node(t, 'ShaderNodeOutputMaterial', 928, 0, 'Cycles')
        p = node(t, 'ShaderNodeBsdfPrincipled', 532, 0, name)
        p.inputs["Metallic"].default_value = metallic
        p.inputs["Coat Weight"].default_value = coat
        p.inputs["Coat Roughness"].default_value = clear
        p.inputs["Sheen Weight"].default_value = sheen
        p.inputs["IOR"].default_value = 1.49
        ln(p.outputs[0], output.inputs['Surface'])
        stock = node(t, 'ShaderNodeGroup', -963, 30, 'Surface in SI units')
        stock.node_tree = group
        stock.width = 231
        stock.use_custom_color = True
        stock.color = (.147, .245, .332)
        if sheen:
            stock.inputs['Hairlines'].default_value = .0
            stock.inputs['Edge polish'].default_value = .0
        tint = node(t, 'ShaderNodeMixRGB', -621, 333, 'Pigment range')
        tint.inputs[1].default_value = (*[a * (1. - variation) for a in rgb], 1.)
        tint.inputs[2].default_value = (*[a * (1. + variation) for a in rgb], 1.)
        ln(stock.outputs['Flake'], tint.inputs[0])

        def spot(input_color, socket, x, y, tint_rgb, opacity):
            n = node(t, 'ShaderNodeMixRGB', x, y, socket)
            n.inputs[2].default_value = (*[a + opacity * (b - a) for a, b in zip(rgb, tint_rgb)], 1.)
            ln(stock.outputs[socket], n.inputs[0])
            ln(input_color, n.inputs[1])
            return n.outputs[0]

        paint = tint.outputs[0]
        if metallic > .52:
            paint = spot(paint, 'Fissures', -400, 333, (.241, .236, .229), bare)
            paint = spot(paint, 'Dust', -173, 333, (.301, .267, .214), .296)
            accretion = node(t, 'ShaderNodeMath', 67, 205, 'Substrate')
            accretion.operation = 'MULTIPLY_ADD'
            accretion.inputs[1].default_value = -metallic * .82
            accretion.inputs[2].default_value = metallic
            ln(stock.outputs['Dust'], accretion.inputs[0])
            ln(accretion.outputs[0], p.inputs['Metallic'])
        ln(paint, p.inputs['Base Color'])
        r = node(t, 'ShaderNodeMath', -405, -6, 'Nominal roughness')
        r.operation = 'ADD'
        r.inputs[1].default_value = rough
        ln(stock.outputs['Wear'], r.inputs[0])
        ln(r.outputs[0], p.inputs['Roughness'])

        def bump(name, x, y, um):
            b = node(t, 'ShaderNodeBump', x, y, name)
            b.inputs['Strength'].default_value = .25
            b.inputs['Distance'].default_value = um * 1.e-6
            ln(stock.outputs[name], b.inputs['Height'])
            return b

        texture = bump('Micro relief', -60, -327, grain_um)
        finish = bump('Orange peel', -295, -557, peel_um)
        ln(finish.outputs[0], texture.inputs['Normal'])
        normal = texture.outputs[0]
        if sheen:
            normal = weave(t, normal)
            p.inputs['Sheen Roughness'].default_value = .68
            p.inputs['Sheen Tint'].default_value = (.42, .48, .61, 1.)
        ln(normal, p.inputs['Normal'])
        if coat:
            gallery = node(t, 'ShaderNodeMath', 48, -52, 'Seal roughness')
            gallery.operation = 'MULTIPLY_ADD'
            gallery.inputs[1].default_value = .79
            gallery.inputs[2].default_value = clear
            ln(stock.outputs['Wear'], gallery.inputs[0])
            ln(gallery.outputs[0], p.inputs['Coat Roughness'])
            ln(finish.outputs[0], p.inputs['Coat Normal'])
        t.nodes.active = stock
        return mat

    _FINISH = [
        make("Ox-blood enamel", (.104, .0118, .0181), .637, .359, .201, .283, 23., 55., .39, bare=.395),
        make("Claret returns", (.079, .0095, .015), .58, .387, .21, .298, 17., 43.),
        make("Blued titanium", (.074, .088, .133), .925, .323, .18, .273, 18., 29., .32),
        make("Polished facets", (.145, .167, .223), .953, .270, .11, .256, 12., 19., .26),
        make("Midnight anodising", (.037, .044, .069), .91, .373, .15, .297, 19., 34., .36),
        make("Recesses", (.006, .0075, .011), .42, .456, .035, .37, 16., 31.),
        make("Padded lining", (.008, .009, .012), .0, .68, .0, .5, 105., 147., .58, .127),
        make("Chamfer glints", (.148, .169, .216), .94, .253, .12, .26, 11., 16., .31),
    ]


# ---- Crown, eye opening, neck sweep -------------------------------------

# The line over the eyes deliberately sits higher than on the miniature.
_BROW = [
    (0., 14.6, 21.15), (1.0, 14.70, 21.32), (2.5, 15.17, 21.97),
    (8., 17.68, 24.6), (20., 23.08, 30.4), (30., 27.42, 36.29),
    (34.9, 28.98, 39.96), (35.45, 29.11, 40.14),
    (36.25, 29.30, 38.55), (37.8, 29.64, 38.28),
    (45., 30.87, 38.84), (55.5, 31.64, 39.81),
    (64., 32.10, 42.45), (69.9, 32.35, 49.45)
]
# Visible steel covers the edge of this cut-out, including its return on the inside.
_ORBIT = [
    (-113.4, 30.8), (-99., 36.82), (-82., 43.52), (-66., 49.64),
    (-52., 53.2), (-39., 55.04), (-32., 55.04), (-25.8, 53.7),
    (-23., 53.55), (-20., 56.87), (-14., 63.62), (-6., 69.43), (4., 73.25),
    (14., 74.0), (24., 73.2), (31., 71.25), (34.6, 69.94)
]
_NECK_EDGE = [
    (0., -120.5), (25., -113.4), (40., -102.6), (59., -91.36), (78., -80.),
    (100., -69.), (128., -62.), (155., -59.6), (178., -59.), (180., -59.)
]


def _neck(angle):
    start = np.rad2deg(_front_angle(_ORBIT[0][1], _ORBIT[0][0]))
    keys = list(_NECK_EDGE)
    keys[1] = (float(start), _ORBIT[0][0])
    return _silk(keys, angle, True)


def _shell(group):
    z0, x0 = _ORBIT[-1]
    z1, x1 = _ORBIT[0]
    corner = _front_angle(x0, z0)
    n = 106
    u = np.linspace(0., 1., n + 1)
    # Upper chart starts on the brow line and ends in a single, welded pole.
    arc = np.linspace(0., corner, 53)
    angle = np.r_[arc[:-1], _mix(corner, pi, u)]
    z = np.full_like(arc, z0)
    for _ in range(4):
        x = _section(_meridian(z))[0] * np.sin(arc)
        z = _brow_cut(x)[0] + 2.25
    start = _meridian(np.r_[z[:-1], np.full_like(u, z0)])
    crown = _skin(angle[None], _mix(start[None], _POLE, np.linspace(0., 1., 73)[:, None]))
    # Second chart wraps around the sides. Warp the vertical spacing towards
    # the lower rim so the neck opening can sweep upwards behind the jaw.
    z = _sample(_ORBIT, 1.72)[::-1, None]
    fraction = (z - z0) / (z1 - z0)
    a = _front_angle(_hermite(_ORBIT, z), z)
    ang = _mix(a, pi, u[None])
    zz = z + np.power(fraction, 1.48) * (_neck(np.rad2deg(ang[-1:])) - z1)
    guard = _skin(ang, _meridian(zz))
    coords = np.vstack((crown.reshape(-1, 3), guard.reshape(-1, 3)))
    n_top = crown.size // 3
    faces = (_quads(np.arange(n_top).reshape(crown.shape[:2])) +
             _quads(np.arange(n_top, len(coords)).reshape(guard.shape[:2])))
    body, origin = _mesh(group, '01  ·  Pressed carapace', coords, faces, RED, pair=True,
                         weld=True, wall=_GAUGE, roundover=.24, edge=OXIDE, sharp=32)
    _UV_JOBS.append((_body_charts, body, origin, angle, _mix(start, _POLE, 12. / 72.)))
    body["Construction"] = "Continuous inner and outer walls with a single eye and neck opening."
    body["Nominal wall (mm)"] = _GAUGE
    return body, origin


def _brow_cut(x):
    curve = _silk([(a, b) for a, b, c in _BROW], x)
    peak = _silk([(a, c) for a, b, c in _BROW if a <= 35.45], x)
    wing = _silk([(a, c) for a, b, c in _BROW if a >= 36.25], x)
    blend = np.clip((x - 35.45) / .8, 0., 1.)
    return curve, _mix(peak, wing, blend)


def _brow(group):
    # Both ends of the brow have a narrow transverse score just inboard of
    # the tip. Explicit stations keep its groove and eased corners editable.
    score = [(67.97, 0.), (68.15, .035), (68.24, .137), (68.32, .387),
             (68.54, .411), (68.65, .134), (68.76, .035), (68.94, 0.)]
    x = _sample(sorted([a for a, b, c in _BROW] + [a for a, b in score]), .66)
    y, z = _brow_cut(x)
    # A lifted temple tip and fine clipped step mark the corner of each insert.
    path = _mirror_path(np.column_stack((x, y, x + (np.maximum(x - 53., 0.) / 16.9) ** 2 * 1.966, z)))
    r = np.abs(path[:, :1]) / 70.
    profile = [
        (.035, -4.4, BLUE), (0., -3.95, BLUE), (0., -.53, STEEL),
        (.042, .60, STEEL), (.312, 3.42, BRIGHT), (.395, 3.80, BRIGHT),
        (.456, 3.83, STEEL), (.932, 2.28, BURNISH), (1., 1.90, BLUE),
        (1., -.72, BLUE), (.64, -.72, GASKET), (.597, -4., GASKET),
        (.486, -4.4, LINING)]
    # Additional projection towards the bridge of the nose, fading into the temples.
    lift = np.asarray([0., 0., .24, .5, .97, 1., 1., .95, .92, 0., 0., 0., 0.])[None]
    lift = lift * (3.6 * np.exp(-np.square(r / .448)) + .57)
    # The high step only affects the upper lip of the moulding. Let the long
    # polished bevel run smoothly underneath without copying that notch.
    nominal = _silk([(a, c) for a, b, c in _BROW if a < 34.9 or a >= 37.8],
                    np.abs(path[:, 0]))
    t, base, material = np.asarray(profile).T
    t = t[None]
    px = _mix(path[:, :1], path[:, 2:3], t)
    pz = _mix(path[:, 1:2], path[:, 3:4], t)
    pz += (nominal[:, None] - path[:, 3:4]) * np.where(t < .8, t, 0.)
    relief = _hermite(score, np.abs(path[:, :1])) * np.array(
        [0., 0., .09, .73, 1., 1., 1., 1., .91, .14, 0., 0., 0.])[None]
    # Ease only the underside where the raised medial brow passes under the rim.
    clearance = .65 * np.exp(-np.power(r / .317, 4.)) * (base[None] < -3.)
    points = _front(px, pz, base[None] + lift - relief + clearance)
    paint = np.broadcast_to(material, (len(path) - 1, len(material))).astype(int)
    mid = np.abs(.5 * (path[1:, 0] + path[:-1, 0]))
    paint[(mid > 68.24) & (mid < 68.65), 3:9] = GASKET
    brow = _tube(group, "02  ·  Brow / continuous vee", points, paint,
                 sharp=22, roundover=.064, cap=BLUE)
    # Allow for simultaneous lifting and drawing together of the medial brows.
    extra = 1.90 * np.exp(-np.power(r / .281, 4.)) * (base[None] < -3.)
    fitted = _front(px, pz, base[None] + lift - relief + clearance + extra)
    return brow, fitted


def _underbrow(wall, trim):
    """Relieve the concealed return after the original finish is UV mapped.

    The cut follows both surface normals. Exterior vertices, atlas and painted
    edge distances are preserved. At least 2.2 mm remains on the central shell.
    """
    body, origin = wall
    vertices = body.data.vertices
    p = _array(vertices, 'co', 3, np.float32).astype(float)
    j = np.flatnonzero(origin != np.arange(len(p)))
    outer = p[origin[j]]
    x, y, z = outer.T * 1000.
    depth = .91 * np.exp(-((x / 20.5)**4 + ((z-21.) / 13.)**4)) * (y < 0.)
    p[j] += (outer-p[j]) * (depth / _GAUGE)[:,None]
    vertices.foreach_set('co', p.astype(np.float32).ravel())
    body.data.update()
    brow, fitted = trim
    brow.data.vertices.foreach_set('co', (fitted*.001).astype(np.float32).ravel())
    brow.data.update()


def _cheeks(group):
    """One bright cutting edge flows unbroken from each temple to the jaw."""
    # Depth below the eyes, inner and outer X. Break the inside tangent only at
    # the sharp point of the cheek, preserving C2 curves above and below it.
    socket = [
        (-38.71, 67.44, 70.33), (-34.4, 68.45, 71.68),
        (-26.18, 69.95, 73.46), (-15.61, 70.94, 74.65),
        (-5.19, 70.41, 74.2), (2., 68.12, 72.31),
        (8.54, 63.75, 68.34), (14.39, 57.64, 63.26),
        (19.83, 51.04, 58.17), (22.26, 47.45, 55.34),
    ]
    chin = [
        (23.11, 47.40, 55.27), (28.66, 49.29, 56.23),
        (35.45, 50.36, 56.52), (47.2, 49.26, 55.74),
        (58.75, 46.85, 53.55), (70.12, 43.27, 50.95),
        (82.25, 38.43, 46.75), (97.64, 32.73, 40.83),
        (109.33, 28.62, 35.0), (115.38, 26.49, 30.91),
        (116.40, 26.47, 30.24), (116.75, 26.58, 29.62)
    ]
    d = _sample(socket + [(22.62, 47.27, 55.18)] + chin, .73)
    x, f = _mix(_silk(socket, d), _silk(chin, d), (d > 22.62)[:, None]).T
    x[d == 22.62], f[d == 22.62] = 47.27, 55.18
    back = _silk([
        (-38.71, 71.78), (-35.60, 73.64), (-28.70, 76.12),
        (-18.55, 77.28), (-8.35, 76.92), (-.9, 75.24), (7.8, 72.08),
        (15.45, 68.69), (22.5, 64.28), (27.56, 60.32),
        (31.28, 59.36), (37.5, 59.24), (47.67, 58.74),
        (59.25, 56.50), (71.21, 53.64), (85.33, 49.43),
        (100., 43.5), (111.96, 36.64), (116.45, 30.91)
    ], d)
    # Recessed step runs behind the high rim. The cheek dart sits across it.
    path = np.column_stack((_mix(x, f, .6), -d, back, -d))
    profile = [(0., -3.62, LINING), (0., 1.68, GASKET), (.29, 1.89, GASKET),
               (.40, 1.98, BLUE), (.815, 1.63, STEEL), (.94, 1.42, BLUE),
               (.985, 1.16, BLUE), (1., .63, GASKET), (1., -.77, GASKET),
               (.87, -1.70, GASKET), (.71, -3.59, LINING)]
    path = path[d <= 114.6]
    _band(group, "03  ·  Orbital returns", path, profile, roundover=.088, sharp=25, cap=BLUE)
    # The forward bevel catches a narrow strip of light down to the chin.
    path = np.column_stack((x, -d, f, -d))
    profile = [
        (0., -4.24, BLUE), (0., -.66, STEEL), (.035, .12, STEEL),
        (.358, 3.28, BRIGHT), (.414, 3.63, BRIGHT), (.487, 3.73, STEEL),
        (.831, 3.11, STEEL), (.947, 2.63, BLUE), (1., 2.14, BLUE),
        (1., .50, GASKET), (1., -.47, GASKET), (.87, -.61, LINING),
        (.87, -4.2, LINING), (.10, -4.53, BLUE)]
    strength = _silk([(-38.71, -.49), (-11., -.34), (8.54, .12), (20., .34),
                      (34., .34), (55., .22), (84., .23), (109., .23), (116.45, -.16)], d)
    blend = np.asarray([0., 0., .10, .98, 1., 1., .79, .57, .12, 0., 0., 0., 0., 0.])[None]
    _band(group, "04  ·  Malar bevels", path, profile, lift=strength[:, None] * blend,
          cap=STEEL, roundover=.110, sharp=26)
    # The small hook at each cheek tucks under the main ridge and
    # turns down past the recessed shoulder. Sink its heel into the shell.
    spur = _smooth_path([
        (61.66, -12.29, 62.56, -12.33),
        (60.86, -13.2, 62.69, -13.29),
        (59.45, -15.13, 62.69, -15.32),
        (58.17, -17.21, 62.56, -17.42),
        (57.76, -18.82, 62.31, -19.1),
        (58.08, -19.53, 62.17, -19.82),
        (58.55, -20.53, 61.99, -20.82),
        (59.28, -23.23, 61.64, -23.52),
        (60.1, -26.48, 61.26, -26.56),
        (60.61, -28.35, 60.92, -28.39)
    ], .63)
    section = [(0., .76, BLUE), (0., 2.26, STEEL), (.12, 3.07, STEEL),
               (.69, 3.75, STEEL), (.814, 3.88, BURNISH), (.928, 3.60, STEEL),
               (.993, 3.03, BLUE), (1., 1.17, GASKET), (.89, -.38, GASKET), (.16, -.38, GASKET)]
    _band(group, "05  ·  Zygomatic spurs", spur, section, roundover=.051, sharp=23, cap=BLUE)


def _neckband(group):
    a = _sample([24.49, 26.54, 31., 36., 48., 64., 81., 122., 161., 180.], .92)
    u = _hermite([(24.49, -115.56, 1.58), (26.54, -115.81, 4.43),
                  (31., -114.3, 7.26), (36., -110.85, 8.33), (48., -102.8, 9.55),
                  (64., -93.24, 10.20), (81., -83.11, 10.78), (122., -67.1, 10.95),
                  (161., -63.22, 10.28), (180., -63.1, 9.6)], a)
    edge, height = u.T
    paths = np.column_stack((a, edge, a, edge + height))
    other = paths[-2::-1] * (-1., 1., -1., 1.) + (360., 0., 360., 0.)
    paths = np.vstack((paths, other))
    profile = [
        (0., -3.94, BLUE), (0., -.57, BLUE), (.07, .23, STEEL), (.34, 1.89, STEEL),
        (.75, 2.33, STEEL), (.854, 2.28, BRIGHT), (.903, 2.1, BLUE), (.966, 1.29, BLUE),
        (1., .62, GASKET), (1., -1.2, LINING), (.944, -3.32, LINING), (.762, -4.58, LINING),
        (.268, -4.71, LINING)]
    _band(group, "06  ·  Nape cuff", paths, profile, mode=_side, pair=False, cap=BLUE,
          roundover=.054, sharp=25)


_PARTING = [
        (27.44, -112.91, 2.1), (31., -108.80, 4.82),
        (39., -99.3, 7.4), (50., -85.9, 6.8), (57.3, -75.80, 5.82),
        (62., -68.8, 4.95), (68., -58.5, 4.25), (73., -45.7, 4.05),
        (77., -32.12, 4.), (82., -12.88, 4.12), (89., 10.45, 4.34),
        (96.3, 32.4, 4.7), (104.4, 48.45, 5.1),
        (116., 58.65, 5.38), (127., 61.1, 5.54), (140., 55., 5.43),
        (158., 43.3, 5.30), (177., 32.17, 5.05), (180., 31.52, 5.)
    ]


def _channel(group):
    # Long rising split in the enamel, pinched into the two lower points.
    guide = _PARTING
    a = _sample(guide, .62)
    z, width = _silk(guide, a, True).T
    slope = np.gradient(z, a) / 1.73
    norm = np.sqrt(1. + slope * slope)
    # A centre spine sits between a thin channel and a satin bevel.
    da, dz = -.5 * width * slope / (1.73 * norm), .5 * width / norm
    paths = np.column_stack((a + da, z + dz, a - da, z - dz))
    paths[-1, ::2] = 180.
    paths = np.vstack((paths, paths[-2::-1] * (-1., 1., -1., 1.) + (360., 0., 360., 0.)))
    profile = [
        (0., -.64, GASKET), (0., .22, GASKET), (.148, .43, BLUE), (.218, 1.48, STEEL),
        (.29, 1.95, BRIGHT), (.355, 2.10, STEEL), (.721, 1.78, BLUE), (.833, .43, GASKET),
        (.978, .215, GASKET), (1., -.61, GASKET)]
    lift = np.array([0., .03, .05, .55, .87, 1., .83, .32, .15, 0.])[None]
    strength = _hermite([(-118., .26), (-105., .71), (-97., 1.4), (-74., .48), (-52., .14),
                         (-38., .0), (40., .0), (70., .08)], .5 * (paths[:, 1] + paths[:, 3]))
    _band(group, "07  ·  Parting sweep", paths, profile, lift=lift * strength[:, None],
          mode=_side, pair=False, sharp=23, roundover=.073, cap=BLUE, density=.90)
    overlap = _smooth_path([
        (24.63, -116.16, 24.94, -116.17), (29.54, -108.48, 31.32, -114.04),
        (38.41, -97.47, 40.98, -106.93), (47.42, -87.66, 50.88, -99.22),
        (56.77, -75.37, 59.28, -79.26), (59.55, -71.8, 59.87, -72.4)
    ], .84)
    section = [(0., -.8, BLUE), (.01, 3.11, STEEL), (.066, 4.12, BURNISH), (.092, 4.28, STEEL),
               (.75, 3.58, BLUE), (1., 2.57, GASKET), (1., -.84, GASKET)]
    _band(group, "08  ·  Jaw lances", overlap, section, mode=_side, cap=BLUE,
          roundover=.035, sharp=26)


# ---- Inlays developed across the compound curvature of the crown ---------

_RAILS = [
    (0., .398, .825), (.18, .411, .841), (.33, .419, .87530),
    (.48, .427, .92105), (.59, .444, .95259), (.666, .469, .97011),
    (.725, .509, .98141), (.789, .559, .99185), (.86, .598, 1.00146),
    (1., .626, 1.011), (1.14, .623, 1.005), (1.34, .574, .986),
    (1.61, .472, .959), (1.87, .425, .941), (2.11, .411, .919),
    (2.48, .42, .893), (2.84, .464, .84), (pi, .53, .77)
]


def _vault_band(group, name, dev, *, sharp=26, edge=None, ro=.05):
    """Mapped longitudinal band. Millimetre offsets keep the reveals even."""
    fraction, offset, high, palette = np.asarray(dev).T

    def beta(t):
        a, b = np.moveaxis(_silk(_RAILS, t), -1, 0)
        return _mix(a, b, fraction) + offset / 92.

    def cut(t, back):
        b = beta(t)
        p = _vault(b, t)
        if back:
            deg = np.rad2deg(np.arctan2(np.sin(b), np.cos(b) * np.cos(t)))
            return p[..., 2] - _silk(_PARTING, deg, True)[..., 0]
        return _hermite([(0., 18.), (14., 22.7), (26., 29.3), (34., 33.69),
                         (45., 35.66), (57., 37.1), (63., 38.8), (74., 44.8)], p[..., 0]) - p[..., 2]

    def bisect(lo, hi, back):
        for _ in range(17):
            mid = .5 * (lo + hi)
            positive = cut(mid, back) > 0.
            lo, hi = np.where(positive, mid, lo), np.where(positive, hi, mid)
        return .5 * (lo + hi)

    start = bisect(.002, .68, False)
    stop = bisect(1.94, pi, True)
    t = _mix(start[None], stop[None], np.linspace(0., 1., 233)[:, None])
    points = _vault(beta(t), t, high[None])
    return _tube(group, name, points, palette.astype(int), pair=True, cap=GASKET,
                 roundover=ro, sharp=sharp, edge=edge)


def _inlays(group):
    _vault_band(group, "09  ·  Crown / swept inserts", [
        (0., -1.22, -.43, GASKET), (0., -1.20, .32, GASKET), (0., -.51, .46, BLUE),
        (0., -.12, 1.78, BURNISH), (0., .38, 2.126, BURNISH),
        (0., .77, 2.18, STEEL), (0., 2.79, 1.85, STEEL), (0., 3.33, 1.54, BLUE),
        (0., 3.77, .245, GASKET), (0., 4.49, .245, GASKET),
        (0., 4.89, .924, BLUE), (0., 5.27, 1.13, BLUE),
        (0., 6., 1.16, BLUE), (.22, 0., 1.26, BLUE), (.31, 0., 1.35, BLUE),
        (.40, 0., 1.395, BLUE), (.50, 0., 1.405, BLUE), (.60, 0., 1.37, BLUE),
        (.69, 0., 1.27, BLUE), (.76, 0., 1.17, BLUE),
        (1., -6.89, 1.01, BLUE), (1., -6.47, .80, BLUE), (1., -6.10, .226, GASKET),
        (1., -5.28, .226, GASKET), (1., -4.92, .90, BLUE), (1., -4.60, 1.14, STEEL),
        (1., -2.61, 1.43, BURNISH), (1., -2.36, 1.43, STEEL),
        (1., -1.93, 1.28, BLUE), (1., -1.56, .48, GASKET), (1., -.86, .29, GASKET),
        (1., -.855, -.54, GASKET),
        (.805, 0., -.61, GASKET), (.61, 0., -.67, GASKET), (.4, 0., -.69, GASKET),
        (.2, 0., -.59, GASKET)
    ])
    _vault_band(group, "10  ·  Crown / engraved reveal", [
        (0., -8.91, -.35, OXIDE), (0., -8.9, .124, OXIDE),
        (0., -8.63, .158, GASKET), (0., -7.92, .126, OXIDE),
        (0., -7.61, .264, RED), (0., -7.21, .131, RED), (0., -7.03, -.27, GASKET)
    ], ro=.035)
    # Lancets on the lateral edges of the insert. Upper points nest into
    # the main blue-black plate; the broad heels terminate under the visor.
    lance = _smooth_path([
        (52.15, 36.52, 55.7, 37.10),
        (55.73, 43.68, 63.71, 41.04),
        (60.42, 49.75, 66.83, 46.19),
        (65.72, 55.39, 69.73, 52.44),
        (71.17, 61.39, 72.93, 59.66),
        (74.45, 65.51, 75.02, 65.24)], .84)
    section = [
        (0., -.3, GASKET), (0., 1.91, STEEL), (.090, 2.78, BURNISH), (.144, 2.98, STEEL),
        (.79, 2.20, STEEL), (.914, 1.91, BLUE), (1., .37, GASKET), (1., -.32, GASKET)]
    _band(group, "11  ·  Temple lancets", lance, section, cap=BLUE, sharp=18, roundover=.053)


# ---- Forehead insignia ----------------------------------------------------

def _escutcheon(group, name, sections, cuts, *, keel=False, bevel=.18):
    """Explicit planes. Each row defines z, half span, ridge and shoulder depth."""
    levels = np.array(sections, dtype=float)
    z, radius, ridge, side = levels.T[:, :, None]
    cuts = np.array(cuts, dtype=float)
    t, slope, material = cuts.T
    linear_x = np.r_[-t[:0:-1], t]
    linear_y = np.r_[slope[:0:-1], slope]
    u, v = linear_x[None], linear_y[None]
    if not keel:
        # The polished rail has a finite radius even at the two tips.
        # Keep room for the rolled edges as the plate converges to a point.
        scale = np.power(1. + (7.46 / radius) ** 6, 1. / 6.)
        shoulder = t[-3]
        k = (1. - (1. - shoulder) * scale) / shoulder
        wide = abs(u) >= shoulder
        u = np.where(wide, np.sign(u) * (1. - (1. - abs(u)) * scale), u * k)
        v = np.where(wide, 1. - (1. - v) * scale, v * k)
    x = radius * u
    y = _mix(ridge, side, v)
    relief = z
    if keel:
        v = np.abs(linear_x[None])
        relief = z + (v - .62) * _silk([(21., 0.), (30., 1.87), (36., 1.02),
                                       (45., -.41), (52., -.64), (64., 0.), (72., 0.)], z)
    front = _xyz(x, y, relief)
    if keel:
        back = _xyz(x[:, ::-1] * .976, -25.4 + np.maximum(z - 51., 0.) * .29, z)
    else:
        back = _front(x[:, ::-1] * .974, z, -.0)
        back[..., 1] += 1.3
    ids = np.r_[material[-2::-1], material, np.repeat(BLUE, len(linear_x) - 1), material[-1]]
    return _tube(group, name, np.concatenate((front, back), axis=1), ids.astype(int),
                 sharp=10, roundover=bevel, cap=STEEL, edge=BURNISH)


def _horn(group, name, guide, facet, bevel, *, darker=False, sharp=22):
    """A tapering chased horn. Paired XZ splines carry separately sculpted depths."""
    p = _smooth_path(guide, .65)
    u, rise = np.asarray(facet, dtype=float)[:, :2].T
    x = _mix(p[:, 0:1], p[:, 2:3], u[None])
    z = _mix(p[:, 1:2], p[:, 3:4], u[None])
    y = _mix(p[:, 4:5], p[:, 5:6], u[None])
    y = y + rise[None] * p[:, 6:7]
    if not darker:
        # Blend a second guide through the outer ridge to isolate the angular
        # step in the inner rim. The high specular line stays uninterrupted.
        s = np.asarray(guide[4:7] + guide[11:])
        smooth = _silk(np.column_stack((s[:, 3], s)), p[:, 3])
        weight = _hermite([(56., 0.), (59.13, .03), (62.0, 1.),
                           (69., 1.), (72.42, .14), (75., 0.)], p[:, 3:4])
        blend = weight * np.clip((u[None] - .07) / .641, 0., 1.)
        a, b, c, d, e, f, g = np.moveaxis(smooth[:, None, :], -1, 0)
        x = _mix(x, _mix(a, c, u[None]), blend)
        z = _mix(z, _mix(b, d, u[None]), blend)
        y = _mix(y, _mix(e, f, u[None]) + rise[None] * g, blend)
    mat = np.asarray(facet, dtype=int)[:, 2]
    return _tube(group, name, _xyz(x, y, z), mat, cap=BLUE if darker else STEEL,
                 roundover=bevel, pair=True, sharp=sharp, edge=STEEL if darker else None)


def _emblem(group):
    # Cast backplate. It keys into the dome, the lowest point just above the visor.
    _escutcheon(group, "12  ·  Crest / shield", [
        (20.67, 1.18, -28.73, -28.376), (21.61, 2.97, -28.77, -27.879),
        (23.88, 7.84, -28.88, -26.528), (29.74, 18.95, -29.16, -23.475),
        (30.87, 19.62, -29.22, -23.334), (46.50, 20.81, -29.94, -23.697),
        (51.71, 20.68, -30.18, -23.976), (54.35, 19.45, -29.46, -23.625),
        (69.24, 6.46, -24.24, -22.302), (71.16, 5.12, -23.41, -21.87),
        (72.14, 3.44, -22.8, -21.77), (72.53, 1.94, -22.38, -21.80)
    ], [(0., 0., BLUE), (.46, .46, BLUE), (.920, .920, STEEL),
        (.962, .969, BURNISH), (1., 1.029, BLUE)], bevel=.078)
    # Broad lower pair of leaves, with the two short counter-points on their edges.
    _horn(group, "13  ·  Crest / lower leaves", [
        (3.6, 42.35, 4.5, 30.3, -29.39, -26.61, 1.0),
        (8.83, 45.68, 9.23, 33.8, -28.73, -26.51, 1.0),
        (14.10, 48.7, 17.23, 38.15, -27.91, -24.86, 1.0),
        (17.62, 51.07, 22.34, 41.16, -27.04, -23.37, 1.0),
        (20.03, 54.4, 26.84, 45.3, -25.81, -21.81, 1.0),
        (21.18, 57.9, 28.99, 50.53, -24.88, -20.64, 1.0),
        (21.23, 59.02, 29.64, 55.11, -24.42, -19.58, .97),
        (22.13, 59.61, 29.65, 57.97, -23.53, -19.16, .90),
        (25.99, 60.32, 30.04, 60.14, -21.76, -19.10, .78),
        (28.37, 61.23, 29.90, 61.21, -20.14, -19.18, .73),
        (28.82, 61.63, 29.72, 61.72, -19.88, -19.23, .72)
    ], [(0., 5.8, BLUE), (0., .91, BLUE), (.066, .12, STEEL), (.44, -.97, STEEL),
        (.529, -1.11, BLUE), (.87, -.36, BLUE), (.958, -.03, STEEL),
        (1., .51, BLUE), (1., 4.73, BLUE)], .055, darker=True)
    # Swept prongs over the leaves. Breaks in the inside profile are intentional.
    _horn(group, "14  ·  Crest / recurved prongs", [
        (4.2, 43.82, 5.09, 35.22, -30.15, -29.09, 1.01),
        (7.5, 45.86, 8.06, 38.14, -29.68, -28.95, 1.0),
        (12.02, 48.15, 14.6, 42.32, -28.26, -27.76, 1.0),
        (16.3, 51.07, 20.84, 46.3, -27.24, -26.04, 1.0),
        (18.3, 53.31, 23.87, 50.22, -26.28, -24.66, 1.0),
        (18.92, 56.18, 24.88, 54.71, -25.46, -23.10, .948),
        (18.39, 59.51, 24.72, 59.13, -24.31, -22.04, .92),
        (16.47, 65.06, 23.35, 64.54, -22.37, -20.63, .90),
        (16.58, 65.39, 23.17, 64.96, -22.10, -20.54, .88),
        (18.1, 66.17, 23.00, 65.53, -21.50, -20.25, .86),
        (17.99, 67.27, 22.58, 66.75, -21.29, -19.94, .84),
        (16.65, 72.48, 20.41, 72.42, -19.45, -18.71, .77),
        (14.59, 77.08, 16.91, 77.14, -17.37, -17.12, .65),
        (14.27, 78.18, 15.68, 78.23, -16.91, -16.60, .59),
        (14.45, 78.75, 15.21, 78.78, -16.63, -16.52, .55)
    ], [(0., 4.18, BLUE), (0., .43, BLUE), (.105, -.35, STEEL),
        (.291, -.98, STEEL), (.73, -1.74, STEEL), (.816, -1.76, BRIGHT),
        (.883, -1.61, BURNISH), (.951, -.86, STEEL), (1., .79, BLUE), (1., 4.1, BLUE)],
        .050, sharp=18)
    _escutcheon(group, "15  ·  Crest / keel", [
        (21.46, .73, -29.40, -28.55), (23.70, 1.84, -30.78, -28.13),
        (29.5, 5.10, -33.18, -28.12), (32.5, 6.14, -33.95, -28.18),
        (35.04, 6.27, -34.29, -28.24), (39.21, 6.19, -34.60, -28.39),
        (43.36, 6.54, -34.92, -28.63), (46.67, 7.64, -35.21, -28.81),
        (50.89, 9.26, -35.47, -28.63), (51.72, 9.44, -35.33, -28.42),
        (53.19, 9.21, -34.81, -28.08),
        (65.89, 4.65, -29.43, -24.80), (66.66, 4.49, -28.84, -24.51),
        (67.11, 4.38, -28.75, -24.40), (70.76, 3.85, -25.52, -23.31),
        (71.46, 3.37, -24.82, -23.05), (71.70, 2.36, -24.51, -23.1)
    ], [(0., 0., STEEL), (.68, .38, STEEL), (.755, .489, BURNISH),
        (.83, .60, BLUE), (1., 1., GASKET)], keel=True, bevel=.117)


# ---- Interior contact pads ----------------------------------------------


def _pad(group, name, path, squash, *, ring=False, pair=False):
    """Rolled felt welt, recessed stitching channel, gently domed centre."""
    section = np.array([
        (0., -.07, LINING), (.013, .145, LINING), (.033, .424, LINING),
        (.058, .650, LINING), (.096, .793, LINING), (.128, .852, LINING),
        (.150, .864, LINING), (.166, .848, GASKET), (.181, .795, GASKET),
        (.198, .817, LINING), (.227, .884, LINING), (.295, .947, LINING),
        (.405, .986, LINING), (.533, 1., LINING), (.666, .99, LINING),
        (.768, .942, LINING), (.87, .823, LINING), (.936, .684, LINING),
        (.976, .451, LINING), (.994, .17, LINING), (1., -.075, LINING),
        (.77, -.125, LINING), (.51, -.164, LINING), (.26, -.125, LINING)
    ])
    t, depth, mate = section.T
    a, z, b, w = np.asarray(path).T
    points = _side(_mix(a[:, None], b[:, None], t[None]),
                   _mix(z[:, None], w[:, None], t[None]),
                   -3.06 - depth[None] * np.asarray(squash)[:, None])
    _tube(group, name, points, mate.astype(int), cap=LINING, loop=ring, pair=pair, sharp=65, density=.42)


def _upholstery(group):
    # A single headband, cut high in front to clear the frontalis and brows.
    a = np.linspace(-180., 180., 301)[:-1]
    fields = [(0., 24.65, 54., 3.88), (8., 27.85, 54., 4.32),
              (21., 34.72, 55., 4.64), (36., 38.89, 57., 4.69),
              (47., 40.75, 57., 4.08), (56., 41.1, 55., 3.68),
              (63., 38.45, 53.23, 3.37), (69., 31.22, 51., 3.49),
              (75., 20.21, 49.6, 4.38), (83., 14.94, 47., 5.65),
              (99., 8.9, 44., 7.11), (120., 3.55, 39.45, 7.35),
              (143., 1.43, 36.27, 6.84), (163., 1.09, 34.66, 5.41),
              (180., 1., 33.7, 4.46)]
    lo, hi, depth = _silk(fields, np.abs(a), True).T
    _pad(group, "16  ·  Sweatband", np.column_stack((a, lo, a, hi)), depth, ring=True)

    # Side pads sit in the shadow of the orbital bevels. Compression changes
    # at the temple, the zygomatic arch and the back of the jaw.
    z = np.linspace(-84., 38., 94)
    edge = np.rad2deg(_front_angle(_hermite(_ORBIT, z), z))
    reach, depth = _silk([
        (-84., 6., .42), (-81., 11., 2.56), (-72., 15., 4.10),
        (-56., 18., 4.38), (-43., 18., 3.71), (-32., 17., 2.76),
        (-22., 17., 2.51), (-14., 18., 3.75), (-5., 18.55, 5.22),
        (9., 18., 5.82), (23., 16., 5.55), (29., 14., 4.71),
        (35., 11., 2.89), (38., 7., .34)], z).T
    inset = 1.45 + .25 * np.maximum(0., 8.8 - reach)
    path = np.column_stack((edge - inset, z, edge + reach, z))
    _pad(group, "17  ·  Temple pads", path, depth, pair=True)

    # Nape cushion follows the compound lift of the neck opening.
    a = np.linspace(62., 298., 159)
    t = np.minimum(a, 360. - a)
    edge = _neck(t) + 2.35
    span, depth = _silk([
        (62., 9.5, .38), (64., 14.2, 3.26), (71., 20., 5.18),
        (90., 24., 5.2), (118., 26., 5.09), (149., 27., 5.08),
        (180., 27., 4.83)], t, True).T
    _pad(group, "18  ·  Nape roll", np.column_stack((a, edge, a, edge + span)), depth)


# ---- Parameter-based UVs -------------------------------------------------

def _array(items, key, columns=1, dtype=np.int32):
    out = np.empty(len(items) * columns, dtype=dtype)
    items.foreach_get(key, out)
    return out.reshape(-1, columns) if columns > 1 else out


def _flatten_cap(mesh, face, points):
    normal = np.asarray(face.normal)
    basis = np.cross(np.eye(3)[np.argmin(abs(normal))], normal)
    basis /= np.linalg.norm(basis)
    uv = points @ np.column_stack((basis, np.cross(normal, basis)))
    # A cap on a tight curved end can contain a sliver whose orthogonal
    # projection is almost a straight line. Keep a micron of altitude so
    # float32 rounding cannot turn that triangle over during packing.
    first = face.loop_start - 2 * face.index
    tris = mesh.loop_triangles[first:first + face.loop_total - 2]
    for tri in tris:
        ids = np.asarray(tri.loops) - face.loop_start
        p = uv[ids]
        k = np.argmax(np.sum((np.roll(p, -1, 0) - p) ** 2, axis=1))
        a, b, c = ids[k], ids[(k + 1) % 3], ids[(k + 2) % 3]
        x, y = uv[b] - uv[a]
        up = np.array([-y, x]) / np.hypot(x, y)
        uv[c] += up * max(0., .001 - np.dot(up, uv[c] - uv[a]))
    return uv


def _sweep_charts(add, ob, shape, loop, pair, density):
    """Open each moulding along its concealed edge, separate the cap faces."""
    rows, cols = shape
    mesh = ob.data
    verts = _array(mesh.vertices, 'co', 3, float) * 1000.
    v = _array(mesh.loops, 'vertex_index')
    points = verts[:rows * cols].reshape(rows, cols, 3)
    # The U-axis is physical mean length along the sweep. V is measured
    # around each cross section, so a taper actually tapers on the map too.
    step = np.linalg.norm(np.roll(points, -1, 0) - points, axis=2).mean(axis=1)
    run = np.r_[0., step.cumsum()]
    width = np.linalg.norm(np.roll(points, -1, 1) - points, axis=2)
    girth = np.column_stack((np.zeros(rows), width.cumsum(axis=1)))
    girth -= girth[:, -1:] * .5
    n = (rows if loop else rows - 1) * cols
    face = _array(mesh.polygons, 'loop_start')
    # For the edge finish record the physical distance to each adjacent
    # machined edge. Carry both distances, even on a single broad quad.
    weights = mesh.attributes.get('bevel_weight_edge')
    if weights is not None:
        edges = _array(mesh.edges, 'vertices', 2)
        sharp = _array(weights.data, 'value', dtype=np.float32) > .5
        along = abs(edges[:, 0] - edges[:, 1]) == cols
        cols_sharp = np.unique(edges[sharp & along, 0] % cols)
        anchors = np.r_[cols_sharp - cols, cols_sharp, cols_sharp + cols]
    attr = np.zeros((len(v), 3), dtype=np.float32)
    for side in range(1 + int(pair)):
        first = side * (n if loop else n + 2)
        index = face[first:first + n, None] + np.arange(4)[None]
        # Normals may have been reversed. Recover the actual corners on
        # either side of each parametric seam from vertex incidence.
        i, j = np.divmod(np.arange(n)[:, None], cols)
        ri, rj = np.divmod(v[index] % (rows * cols), cols)
        x, y = i + (ri != i), j + (rj != j)
        u, w = run[x], girth[ri, y]
        if weights is not None and len(cols_sharp) > 1:
            r = np.searchsorted(anchors, j, side='right')
            base = girth[ri, anchors[r - 1] % cols]
            end = girth[ri, anchors[r] % cols]
            circumference = girth[ri, -1] - girth[ri, 0]
            # Use a small tolerance to resolve the coincident closing station.
            attr[index, 0] = np.remainder(w - base + 1.e-5, circumference)
            attr[index, 1] = np.remainder(end - w + 1.e-5, circumference)
            attr[index, 2] = 1.
        elif weights is None:
            # Physical warp and weft coordinates, before any UV packing.
            # Close a whole number of thread repeats around the sweatband.
            factor = .70 * round(run[-1] / .70) / run[-1] if loop else 1.
            attr[index, 0], attr[index, 1] = u * factor, w
            attr[index, 2] = 1.
        turn = (u[:, 1] - u[:, 0]) * (w[:, 2] - w[:, 0])
        turn -= (w[:, 1] - w[:, 0]) * (u[:, 2] - u[:, 0])
        if np.median(turn) < 0.:
            w *= -1.
        add(mesh, index.ravel(), np.column_stack((u.ravel(), w.ravel())), density)
        if not loop:
            for f in mesh.polygons[first + n:first + n + 2]:
                idx = np.asarray(f.loop_indices)
                add(mesh, idx, _flatten_cap(mesh, f, verts[v[idx]]), density * .72)
    field = mesh.attributes.new(_RIM if weights is not None else _CLOTH,
                                type='FLOAT_VECTOR', domain='CORNER')
    field.data.foreach_set('vector', attr.ravel())


def _body_charts(add, ob, origin, arc, join):
    """Azimuthal dome, continuous unrolled skirt and one continuous cut edge."""
    mesh = ob.data
    # The wall was offset as a copy. Both faces can use the same design chart.
    pos = _array(mesh.vertices, 'co', 3, float) * 1000.
    x, y, z = pos.T
    meridian = _meridian(z)
    rx, yf, yb, k, _ = _section(meridian)
    s = np.clip(x / np.maximum(rx, 1.e-5), -1., 1.)
    c = (yf + yb - 2. * y) / (np.maximum(yb - yf, 1.e-5) * (1. + k * s * s))
    a = np.arctan2(s, c)
    polar = np.column_stack((.935 * np.sin(a), -1.058 * np.cos(a))) * (_POLE - meridian[:, None])
    barrel = np.column_stack((a * 95., z))
    v = _array(mesh.loops, 'vertex_index')
    start = _array(mesh.polygons, 'loop_start')
    num = np.diff(np.r_[start, len(v)])
    face = np.repeat(np.arange(len(num)), num)
    vertex = origin[v]
    inside = np.add.reduceat((v != vertex).astype(int), start)
    mcut = np.interp(abs(a), arc, join)
    cap = np.add.reduceat((meridian - mcut)[vertex], start) > 0.
    rear = np.add.reduceat(x[vertex], start) < 0.
    for interior, density in ((False, 1.), (True, .49)):
        valid = inside == (num if interior else 0)
        for crown, uv in ((True, polar), (False, barrel)):
            index = np.flatnonzero(valid[face] & (cap[face] == crown))
            values = uv[vertex[index]].copy()
            if not crown:
                # Split the barrel once, at the back of the head.
                back = abs(values[:, 0]) > 95. * (pi - 1.e-5)
                values[back, 0] = np.where(rear[face[index[back]]], -95. * pi, 95. * pi)
            if interior:
                values[:, 0] *= -1.
            add(mesh, index, values, density)
    # Follow the return around the eye and neck aperture, opening it at the midline.
    lip = start[(inside > 0) & (inside < num), None] + np.arange(4)[None]
    exterior = v[lip] == vertex[lip]
    anchor = np.argmax(exterior & np.roll(exterior, -1, axis=1), axis=1)
    lip = np.take_along_axis(lip, (anchor[:, None] + np.arange(4)[None]) % 4, axis=1)
    cut = v[lip]
    order = {p[0]: i for i, p in enumerate(cut)}
    step = np.linalg.norm(pos[cut[:, 1]] - pos[cut[:, 0]], axis=1)
    u = np.empty(len(step))
    i, dist = int(np.argmin(abs(pos[cut[:, 0], 0]))), 0.
    for _ in step:
        u[i] = dist
        dist += step[i]
        i = order[cut[i, 1]]
    strip = np.column_stack((u, u + step, u + step, u))
    left = pos[cut[:, 0], 0] + pos[cut[:, 1], 0] < 0.
    for m in (left, ~left):
        ids = lip[m].ravel()
        add(mesh, ids, np.column_stack((strip[m].ravel(), _GAUGE * (v[ids] != origin[v[ids]]))), .75)


def _atlas(jobs):
    """Pack one shared tile, with independent, right-handed, millimetre charts."""
    pieces = []
    buffer = {}
    margin = 1.34

    def add(mesh, index, values, scale):
        # Keep a common texel density on the visible surfaces, saving space
        # on the inside. Rotate long charts without changing their handedness.
        if mesh not in buffer:
            buffer[mesh] = np.full((len(mesh.loops), 2), np.nan, dtype=np.float32)
        w, h = np.ptp(values, axis=0)
        if h > w:
            values = np.column_stack((-values[:, 1], values[:, 0]))
        values = (values - values.min(axis=0)) * scale + margin
        pieces.append((mesh, index, values, values.max(axis=0) + margin))

    for chart, *spec in jobs:
        chart(add, *spec)
    # Place long strips and broader panels on a variable skyline. Evaluate
    # alternative square sizes so the crown always gets a clean, uncut chart.
    extent = np.array([p[3] for p in pieces])
    lower = max(float(extent.max()), np.sqrt(np.prod(extent, axis=1).sum()))
    best = float('inf')
    for rank in (extent[:, 1], np.prod(extent, axis=1), extent[:, 0], extent.sum(axis=1)):
        order = np.argsort(-rank, kind='stable')
        for limit in np.linspace(lower, 1.46 * lower, 13):
            if limit > best * 1.02:
                continue
            a = np.zeros((len(extent) + 2, 4))
            a[1, 0] = limit
            a[1, 2] = limit
            layout = []
            for j, k in enumerate(order):
                left, _, right, top = a[:j + 2].T
                options = []
                for rotated in (False, True):
                    w, h = extent[k, ::-1] if rotated else extent[k]
                    x = np.concatenate((right, left - w))
                    x = x[(x > -1.e-6) & (x + w <= limit + 1.e-6)]
                    collide = (left < x[:, None] + w - 1.e-6) & (right > x[:, None] + 1.e-6)
                    y = np.max(np.where(collide, top, 0.), axis=1)
                    q = int(np.argmin(y + x * .001))
                    options.append((y[q] + h, x[q], y[q], w, rotated))
                v, x, y, w, rotated = min(options)
                layout.append((x, y, rotated))
                a[j + 2] = x, y, x + w, v
                if v > best:
                    break
            score = a.max()
            if score < best and len(layout) == len(extent):
                best, indices, coords = score, order, layout
    for i, (x, y, rotated) in zip(indices, coords):
        mesh, index, values, size = pieces[i]
        if rotated:
            values = np.column_stack((size[1] - values[:, 1], values[:, 0]))
        buffer[mesh][index] = (values + (x, y)) / best
    for mesh, uv in buffer.items():
        assert np.isfinite(uv).all(), mesh.name
        layer = mesh.uv_layers.new(name="Helmet • atlas", do_init=False)
        layer.uv.foreach_set('vector', uv.ravel())
        # Mark the actual seams, including returns and tiny end caps.
        vertex = _array(mesh.loops, 'vertex_index')
        edge = _array(mesh.loops, 'edge_index')
        begin = _array(mesh.polygons, 'loop_start')
        ids = np.arange(len(vertex))
        nex = ids + 1
        nex[np.r_[begin[1:], len(ids)] - 1] = begin
        forward = vertex < vertex[nex]
        ref = np.empty(len(mesh.edges), dtype=np.int32)
        ref[edge] = ids
        seam = np.zeros(len(mesh.edges), dtype=bool)
        for ends in (np.where(forward, ids, nex), np.where(forward, nex, ids)):
            mismatch = np.max(abs(uv[ends] - uv[ends[ref[edge]]]), axis=1) > 1.e-7
            seam[edge[mismatch]] = True
        mesh.edges.foreach_set('use_seam', seam)
        mesh.update()


def _branch(parent, title):
    child = bpy.data.collections.new(title)
    parent.children.link(child)
    return child


def build(parent):
    """Construct the complete static helmet under a caller-owned collection."""
    _UV_JOBS.clear()
    try:
        _material_set()
        housing = _branch(parent, "A  |  Enamel shell")
        edging = _branch(parent, "B  |  Retaining strips")
        crown = _branch(parent, "C  |  Crown channels")
        crest = _branch(parent, "D  |  Brow insignia")
        wall = _shell(housing)
        trim = _brow(edging)
        _cheeks(edging)
        _neckband(edging)
        _channel(edging)
        _inlays(crown)
        _emblem(crest)
        _upholstery(_branch(parent, "E  |  Contact pads"))
        _atlas(_UV_JOBS)
        _underbrow(wall, trim)
    finally:
        _UV_JOBS.clear()
    return parent


# ---- Fit the resting groom to the contact surfaces -----------------------

def settle(helmet_collection, hair_objects, margin_mm=.16, *, studies=None, evaluate=None):
    """Fit generated grooms once, after build(), with the face in its rest pose.

    Shorten individual fibres grazing the metal or lining. Reparameterizing the
    existing spline keeps root attachments, the curl, taper and pigment intact.
    The optional studies argument accepts resolved shape-key weights. With an
    evaluate callback it accepts pose names instead, and tests the actual
    evaluated grooms after each callback. Restore the desired pose afterwards.
    Returns a per-object count. Leaves node trees and attachments unchanged.
    """
    from mathutils.bvhtree import BVHTree

    graph = bpy.context.evaluated_depsgraph_get()
    # Only inward-facing parts are reachable by facial hair. The rest of
    # the decorative work sits on the far side of the uninterrupted shell.
    vertices, triangles, offset = [], [], 0
    for obj in helmet_collection.all_objects:
        if obj.type != 'MESH' or obj.name[:2] not in ('01', '02', '03', '04', '06', '16', '17', '18'):
            continue
        ev = obj.evaluated_get(graph)
        mesh = ev.data
        matrix = np.asarray(ev.matrix_world)
        v = _array(mesh.vertices, 'co', 3, np.float32)
        vertices.append(v @ matrix[:3, :3].T + matrix[:3, 3])
        triangles.append(_array(mesh.loop_triangles, 'vertices', 3) + offset)
        offset += len(mesh.vertices)
    if not vertices:
        return {}
    obstacle = BVHTree.FromPolygons(
        np.concatenate(vertices).tolist(), np.concatenate(triangles).tolist(), all_triangles=True)

    def sample(p, t):
        """Evaluate a bundle of equal-length Catmull-Rom splines."""
        n, k, _ = p.shape
        strand = np.arange(n)[:, None]
        seg = np.clip(np.floor(t).astype(int), 0, k - 2)
        f = (t - seg)[..., None]
        a, b, c, d = (p[strand, (seg + i).clip(0, k - 1)] for i in (-1, 0, 1, 2))
        return b + .5 * f * ((c - a) + f * (2*a - 5*b + 4*c - d + f * (3*(b - c) + d - a)))

    def near(p, gap):
        # Reject complete strands using a sphere around their control points.
        c = .5 * (p.min(axis=1) + p.max(axis=1))
        r = np.linalg.norm(p - c[:, None, :], axis=2).max(axis=1)
        return np.asarray([i for i in range(len(p))
                           if obstacle.find_nearest(c[i], 1.4 * r[i] + gap[i])[0] is not None], dtype=int)

    def test(p, gap, limit):
        keys = p.shape[1]
        ids = near(p, gap)
        if not len(ids):
            return
        t = np.linspace(0., keys - 1., 4 * (keys - 1) + 1)
        dense = sample(p[ids], t[None, :])
        # Half a step on either side covers contacts between two samples.
        reach = .5 * np.linalg.norm(np.diff(dense, axis=1), axis=2)
        band = np.zeros(dense.shape[:2])
        band[:, 1:] = reach
        band[:, :-1] = np.maximum(band[:, :-1], reach)
        clear = gap[ids, None] + band
        for i, path, limits in zip(ids, dense, clear):
            for j, point in enumerate(path):
                if obstacle.find_nearest(point, limits[j])[0] is not None:
                    # A root already inside the shell needs the face pose checked.
                    if j > 1:
                        limit[i] = min(limit[i], t[j - 1])
                    break

    def coordinates(ev, count, keys):
        m = np.asarray(ev.matrix_world)
        pos = _array(ev.data.attributes['position'].data, 'vector', 3, np.float32)
        return (pos @ m[:3, :3].T + m[:3, 3]).reshape(count, keys, 3)

    bundles = {}
    for obj in getattr(hair_objects, 'all_objects', hair_objects):
        if obj.type != 'CURVES' or not obj.data.curves or 'radius' not in obj.data.attributes:
            continue
        ev = obj.evaluated_get(graph)
        g = ev.data
        count = len(g.curves)
        if not count or len(obj.data.curves) != count:
            continue
        keys = len(g.points) // count
        if keys < 2 or len(g.points) != len(obj.data.points):
            continue
        if np.any(np.diff([s.value for s in g.curve_offset_data]) != keys):
            continue
        radius = _array(g.attributes['radius'].data, 'value', dtype=np.float32)
        size = radius.reshape(count, keys).max(axis=1) * np.max(np.abs(ev.matrix_world.to_scale()))
        state = coordinates(ev, count, keys), size + margin_mm * .001, np.full(count, keys - 1.)
        bundles[obj] = state
        test(*state)

    if studies is not None and evaluate is not None:
        for study in studies:
            evaluate(study)
            graph = bpy.context.evaluated_depsgraph_get()
            for obj, (p, gap, limit) in bundles.items():
                test(coordinates(obj.evaluated_get(graph), *p.shape[:2]), gap, limit)
    elif studies is not None:
        for obj, deltas in _root_moves(bundles, studies):
            p, gap, limit = bundles[obj]
            # Bound the complete range before sampling the individual poses.
            ids = near(p, gap + np.max(np.linalg.norm(deltas, axis=2), axis=0))
            target = limit[ids]
            for move in deltas[:, ids, :]:
                if np.any(move):
                    test(p[ids] + move[:, None, :], gap[ids], target)
            limit[ids] = target

    jobs, report = [], {}
    for obj, (p, gap, limit) in bundles.items():
        count, keys = p.shape[:2]
        affected = np.flatnonzero(limit < keys - 1.)
        if len(affected):
            report[obj.name] = len(affected)
            local = _array(obj.data.attributes['position'].data, 'vector', 3, np.float32)
            local = local.reshape(count, keys, 3)
            u = limit[affected, None] * np.linspace(0., 1., keys)[None]
            local[affected] = sample(local[affected], u)
            jobs.append((obj, local))
    for obj, points in jobs:
        obj.data.attributes['position'].data.foreach_set('vector', points.ravel())
        obj.data.update_tag()
    return report


def _root_moves(bundles, studies):
    """Estimate each strand's displacement from existing keys and root weights."""
    poses = list(studies)
    if not poses:
        return
    heads = {ob.data.surface for ob in bundles if ob.data.surface}
    for head in heads:
        keys = head.data.shape_keys
        if not keys:
            continue
        groups = [ob for ob in bundles if ob.data.surface == head and 'root.a' in ob.data.attributes]
        if not groups:
            continue
        bindings = []
        mix = []
        for obj in groups:
            a = obj.data.attributes
            bindings.append(np.stack([_array(a['root.' + k].data, 'value') for k in 'abc'], axis=1))
            mix.append(_array(a['mix'].data, 'vector', 3, np.float32))
        ids = np.concatenate(bindings)
        weights = np.concatenate(mix)[:, :, None]
        ref = _array(keys.reference_key.data, 'co', 3, np.float32)
        # Accumulate only root motion. No additional pose meshes are built.
        delta = np.zeros((len(poses), len(ids), 3), dtype=np.float32)
        for key in keys.key_blocks:
            value = np.asarray([p.get(key.name, 0.) for p in poses], dtype=np.float32)
            active = np.flatnonzero(value)
            if len(active):
                d = _array(key.data, 'co', 3, np.float32) - ref
                driven = (d[ids] * weights).sum(axis=1)
                for i in active:
                    delta[i] += value[i] * driven
        delta = delta @ np.asarray(head.matrix_world, dtype=np.float32)[:3, :3].T
        cuts = np.cumsum([len(b) for b in bindings])[:-1]
        for obj, offsets in zip(groups, np.split(delta, cuts, axis=1)):
            yield obj, offsets
