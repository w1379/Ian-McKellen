"""Optional surface history for the static, procedural helmet.

Call apply(shell_collection, 'screen') after helm.build. Reapply with
'original' for the untreated finish, 'subtle' to reduce the treatment,
or 'weathered' for an intentionally duller and more abraded surface.
Changes no positions, topology, shape keys, UVs, lights or camera settings.
The tiny RGB marking atlas is drawn from scratch here, then packed.
"""
from math import sin, cos, radians
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree


_LAYER = "Workshop  |  surface history"
_FIELD = "Wear • stroke UV, seam"
_ATLAS = "Helmet  |  isolated scuffs"
# Blend, enamel roughness lift, steel roughness lift, cut exposure.
_PROFILES = {
    'original': (0., .062, .058, .73),
    'subtle': (.62, .062, .058, .73),
    'screen': (1., .062, .058, .73),
    'weathered': (1., .093, .077, 1.),
}
_MATERIALS = {
    'Ox-blood enamel': 'paint', 'Claret returns': 'paint',
    'Midnight anodising': 'oxide', 'Blued titanium': 'steel',
    'Polished facets': 'facet', 'Chamfer glints': 'facet'
}
_PORTS = {
    'Base Color': 'Color', 'Metallic': 'Float', 'Roughness': 'Float',
    'Coat Weight': 'Float', 'Coat Roughness': 'Float',
    'Normal': 'Vector', 'Coat Normal': 'Vector'
}

# Local brush placements in mm. Centre, outward normal, width, angle, strength.
# The stronger marks are on the high right dome, the cheeks and the brow.
# The smaller accents are deliberately distributed asymmetrically.
_SPOTS = [
    ((26., 14., 91.), (.31, -.59, .75), 28., -14., 1.0),
    ((-31., 6.7, 83.), (-.36, -.66, .66), 23., -42., .82),
    ((-12., 36., 106.), (-.15, -.40, .91), 34., 12., .41),
    ((-71., 24., -47.), (-.9, -.45, -.11), 29., -38., .75),
    ((63., 9., -34.), (.81, -.58, -.08), 18., 19., .98),
    ((-78., 38., 40.), (-.92, -.34, .14), 26., 28., .45),
    ((58., 6., -63.), (.77, -.63, -.07), 21., -61., .7),
    ((-46., -9., 41.), (-.54, -.83, .17), 19., 21., .66),
    ((47., -3., 56.), (.56, -.76, .32), 21., -17., .45),
    ((-4.6, -30.3, 31.2), (-.86, -.41, -.30), 11., -34., .31),
    ((-46., -8., -80.), (-.72, -.66, -.21), 15., 71., .72),
    ((-49., -8., -24.), (.17, -.92, -.36), 13., 19., .69),
    ((55., -4., -18.), (-.06, -.63, .77), 14., 50., .41),
    ((32.5, -6.5, -104.), (-.35, -.93, -.08), 14., 57., .51),
    ((70.1, 154.2, 6.), (.87, .50, .0), 32., -44., .72),
    ((-36.1, 185.9, -23.), (-.41, .91, -.08), 28., 24., .42),
    ((2.2, -34.3, 52.9), (.38, -.87, .31), 16., -27., .46),
    ((-20.4, -27., 28.), (-.08, -.88, .46), 17., -12., .40),
    ((19.9, -27.3, 50.8), (.14, -.95, .27), 14., 52., .49),
    ((-6.5, -30.15, 44.3), (.07, -.95, .29), 12., -56., .31),
]
_ROWS = (len(_SPOTS)+3)//4


def _strokes():
    """Red exposes the substrate, green scuffs the clear coat, blue lifts grit."""
    size = 256
    atlas = np.zeros((_ROWS*size, 4*size, 4), dtype=np.float32)
    atlas[:, :, 3] = 1.
    for i, (_, _, breadth, _, gain) in enumerate(_SPOTS):
        rng = np.random.default_rng(291389 + 873 * i)
        rand = rng.uniform
        tile = atlas[(i//4)*size:(i//4+1)*size, (i%4)*size:(i%4+1)*size, :3]
        dust = rng.normal(0., .071, (size, size)).astype(np.float32)
        X = (np.arange(size, dtype=np.float32) + .5) / size - .5
        x, y = X[None], X[:, None]

        def field(n):
            # Continuous noise bands on the brush, each with a separate seed.
            h = rng.standard_normal((n+1, n+1)).astype(np.float32)
            t = (X + .5) * n
            a = np.floor(t).astype(int)
            t -= a
            t = t * t * (3. - 2.*t)
            r = h[:, a] * (1. - t) + h[:, a+1] * t
            return r[a] * (1. - t[:, None]) + r[a+1] * t[:, None]

        coarse, tooth, pores = field(9), field(37), field(103)
        skip = np.clip(.72 + .43*coarse + .42*tooth + .23*pores + dust, 0., 1.)
        tile[:, :, 1] = gain * np.exp(-((x/.32)**2 + (y/.21)**2)) * skip * .32

        def streak(x0, y0, angle, reach, width, curve, coverage):
            u = (x - x0) * cos(angle) + (y - y0) * sin(angle)
            v = (y - y0) * cos(angle) - (x - x0) * sin(angle)
            phase = u / reach
            v += curve * phase**2 + tooth * .0026 + pores * .00064
            tip = np.maximum(0., 1. - phase**2)
            w = width * (.36 + .64 * tip)
            body = np.clip((w - abs(v)) * size + .56, 0., 1.) * tip
            halo = np.exp(-((v / (.013 + 2.5*w))**2)) * tip
            flake = np.clip(skip + .19*tooth, .025, 1.)
            tile[:, :, 0] = np.maximum(tile[:, :, 0], coverage * body * flake)
            tile[:, :, 1] = np.maximum(tile[:, :, 1], coverage * (.43*halo + body) * (.32+skip))
            tile[:, :, 2] = np.maximum(tile[:, :, 2], .49 * coverage * (halo-body) * skip)

        for j in range(rng.integers(2, 5)):
            x0, y0 = rand(-.15, .15), rand(-.158, .158)
            angle = rand(-.31, .31)
            r, w, h = rand(.076, .24), rand(.060, .188)/breadth, rand(-.019, .019)
            power = gain * rand(.51, 1.)
            streak(x0, y0, angle, r, w, h, power)
            for _ in range(rng.integers(1, 5)):
                streak(x0+rand(-.055, .055), y0+rand(-.04, .04),
                       angle+rand(-.068, .068), r*rand(.28, .90), w*rand(.16, .68),
                       h+rand(-.01, .01), power*rand(.23, .83))

        # A few broken islands at the top, otherwise just pinpricks.
        count = 28 if i in (0, 4) else 14
        for j in range(count):
            r = (rand(.16, .63) if i in (0, 4) and j < 5 else rand(.026, .27)) / breadth
            u = (x - rand(-.216, .216)) / r
            v = (y - rand(-.192, .192)) / (r * rand(.44, 1.6))
            # Tiny islands shed irregular scales, with hard cuts on one side.
            x1 = .96*u+.31*v
            y1 = .96*v-.31*u
            rho = np.abs(x1)**1.48 + np.abs(y1)**1.68
            rho += tooth*.32 + pores*.56 + dust*2. - .18
            chip = np.clip((1.-rho)*3. + .45, 0., 1.)
            halo = np.clip(2.5-rho, 0., 1.)
            tile[:, :, 0] = np.maximum(tile[:, :, 0], gain*chip*rand(.45, .94)*(.79+.21*skip))
            tile[:, :, 1] = np.maximum(tile[:, :, 1], gain*halo*.65)
            tile[:, :, 2] = np.maximum(tile[:, :, 2], gain*(halo-chip)*skip*.69)
        tile *= np.clip((.44 - np.maximum(abs(x), abs(y))) * 21., 0., 1.)[:, :, None]
    image = bpy.data.images.new(_ATLAS, width=4*size, height=_ROWS*size, alpha=False)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(np.clip(atlas, 0., 1.).ravel())
    image.update()
    image.pack()
    return image


def _read(items, key, n=1, dtype=np.int32):
    a = np.empty(len(items) * n, dtype=dtype)
    items.foreach_get(key, a)
    return a if n == 1 else a.reshape(-1, n)


def _weight_fields(objects):
    """Place small, local brush charts without touching the object's UV map."""
    # The seam reserve is the distance from paint to the actual metalwork.
    vertices, faces, count = [], [], 0
    for obj in objects:
        if obj.name.startswith('01'):
            continue
        mesh = obj.data
        vertices.append(_read(mesh.vertices, 'co', 3, np.float32)*1000.)
        faces.append(_read(mesh.loop_triangles, 'vertices', 3) + count)
        count += len(mesh.vertices)
    if not vertices:
        raise ValueError("Helmet inserts are missing")
    inserts = BVHTree.FromPolygons(np.concatenate(vertices).tolist(),
                                   np.concatenate(faces).tolist(), all_triangles=True)
    for obj in objects:
        mesh = obj.data
        p = _read(mesh.vertices, 'co', 3, np.float32)*1000.
        v = _read(mesh.loops, 'vertex_index')
        start = _read(mesh.polygons, 'loop_start')
        count = np.diff(np.r_[start, len(v)])
        centre = np.add.reduceat(p[v], start, axis=0) / count[:, None]
        out = np.zeros((len(v), 3), dtype=np.float32)
        best = np.full(len(start), .53**2)
        for i, (origin, axis, span, angle, _) in enumerate(_SPOTS):
            # Exclude unrelated sides of the solid. A small margin on each
            # brush keeps UVs within a black border even after edge rolling.
            j = np.flatnonzero(np.max(abs(centre - origin), axis=1) < .69*span)
            if not len(j):
                continue
            z = np.array(axis) / np.linalg.norm(axis)
            x = np.cross((0., 0., 1.), z)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            a = radians(angle)
            u = cos(a)*x + sin(a)*y
            w = cos(a)*y - sin(a)*x
            P = np.column_stack((u, w, z*1.65)) / span
            d2 = np.square((centre[j] - origin) @ P).sum(axis=1)
            good = d2 < best[j]
            j, d2 = j[good], d2[good]
            if not len(j):
                continue
            best[j] = d2
            take = np.concatenate([np.arange(s, s+n) for s, n in zip(start[j], count[j])])
            uv = np.clip((p[v[take]] - origin) @ P[:, :2] + .5, .015, .985)
            out[take, :2] = (uv + [i%4, i//4]) / [4., _ROWS]
        if obj.name.startswith('01'):
            gap = np.fromiter((5. if d is None else d for d in
                               (inserts.find_nearest(x, 5.)[3] for x in p)), float)
            out[:, 2] = .995 * np.exp(-np.square(gap[v]/2.08))
        elif obj.name.startswith(('12', '15')):
            # The two chased centre plates carry a darker, matt oxide.
            # Negative weights share the channel reserved for seam dust.
            out[:, 2] = -.95 if obj.name.startswith('12') else -.79
        attr = mesh.attributes.get(_FIELD) or mesh.attributes.new(_FIELD, 'FLOAT_VECTOR', 'CORNER')
        attr.data.foreach_set('vector', out.ravel())
        mesh.update()


def _layer():
    tree = bpy.data.node_groups.new(_LAYER, 'ShaderNodeTree')
    link = tree.links.new
    for name in ('Amount', 'Scuff strength', 'Roughness lift', 'Tint'):
        kind = 'Color' if name == 'Tint' else 'Float'
        inp = tree.interface.new_socket(name=name, in_out='INPUT', socket_type='NodeSocket'+kind)
        inp.description = {
            'Amount': 'Overall blend from untreated stock to the selected finish',
            'Scuff strength': 'How much nickel is revealed by chips and rubbed edges',
            'Roughness lift': 'Baseline loss of gloss before the local variations',
            'Tint': 'Linear pigment multiplier for the substrate',
        }[name]
        if kind == 'Float':
            inp.subtype = 'FACTOR'
            inp.min_value, inp.max_value = 0., 1.
    for name, kind in _PORTS.items():
        tree.interface.new_socket(name=name, in_out='INPUT', socket_type='NodeSocket'+kind)
        tree.interface.new_socket(name=name, in_out='OUTPUT', socket_type='NodeSocket'+kind)

    def node(kind, name, row):
        n = tree.nodes.new(kind)
        n.select = False
        n.width = max(n.width, 171.)
        n.label = name
        n.location.y = row
        return n

    def connect(source, socket):
        if isinstance(source, bpy.types.NodeSocket):
            link(source, socket)
        else:
            socket.default_value = source

    def math(op, title, row, a, b=None, c=None, clamp=False):
        n = node('ShaderNodeMath', title, row)
        n.operation = op
        n.use_clamp = clamp
        for k, value in enumerate((a, b, c)):
            if value is not None:
                connect(value, n.inputs[k])
        return n.outputs[0]

    def mul(title, row, a, b):
        return math('MULTIPLY', title, row, a, b)

    def linear(title, row, a, b, c, clip=False):
        return math('MULTIPLY_ADD', title, row, a, b, c, clip)

    def mix(op, title, row, a, b, t):
        n = node('ShaderNodeMixRGB', title, row)
        n.blend_type = op
        for k, v in enumerate((t, a, b)):
            connect(v, n.inputs[k])
        return n.outputs[0]

    def channels(title, row, v):
        n = node('ShaderNodeSeparateXYZ', title, row)
        link(v, n.inputs[0])
        return n.outputs

    def noise(title, row, scale, detail, roughness, distort):
        n = node('ShaderNodeTexNoise', title, row)
        link(coord.outputs['Object'], n.inputs['Vector'])
        for k, f in [('Scale', scale), ('Detail', detail), ('Roughness', roughness),
                     ('Distortion', distort)]:
            n.inputs[k].default_value = f
        return n.outputs['Fac']

    def control(row, *names):
        n = node('NodeGroupInput', 'From the stock', row)
        for s in n.outputs:
            if s.name and s.name not in names:
                s.hide = True
        return [n.outputs[k] for k in names]

    coord = node('ShaderNodeTexCoord', 'Common object space', 50)
    final = node('NodeGroupOutput', 'To Principled', 235)
    # The three physical bands affect colour, the width of reflections, and
    # the clear coat normal in different proportions.
    bloom = noise('Patchy lacquer', 468, 60.5, 3.5, .46, .41)
    tooth = noise('Tooling', -54, 432., 2.56, .54, .183)
    grit = noise('Flaked oxide', 1011, 993., 2.68, .592, .14)
    ridge = node('ShaderNodeAttribute', 'Formed edges', 1665)
    ridge.attribute_name = 'Rim distances (mm)'
    a, b, valid = channels('Measured distances', 1650, ridge.outputs['Vector'])
    distance = math('MINIMUM', 'Nearest bevel', 1635, a, b)
    falloff = linear('Runout', 1629, distance, -1.58, 1.04, True)
    rim = mul('Exposed shoulders', 1610, valid, falloff)
    high = linear('High points', 1343, bloom, 4.9, -8.10)
    pits = linear('Broken oxide', 1242, grit, 9.15, high, True)
    bright = mul('Polished through', 1315, rim, pits)

    detail = node('ShaderNodeAttribute', 'Local brushwork', 2318)
    detail.attribute_name = _FIELD
    attr = detail.outputs['Vector']
    mask = node('ShaderNodeTexImage', 'Packed daubs', 2318)
    mask.image = _strokes()
    mask.interpolation = 'Linear'
    mask.extension = 'CLIP'
    link(attr, mask.inputs[0])
    r, g, w = channels('Chip / rub / deposit', 2250, mask.outputs['Color'])
    signed = channels('Contact / crest', 2635, attr)[2]
    seam = math('MAXIMUM', 'At metal seats', 2641, signed, 0.)
    crest = linear('Dark inlay', 2319, signed, -1., 0., True)
    broken = linear('Polished edges', 2142, rim, -.78, 1., True)
    chased = mul('Proud planes', 2119, broken, crest)
    deposit = linear('Seam colour', 2598, tooth, 1.22, -.38, True)
    residue = mul('Sheltered deposits', 2550, seam, deposit)
    dirt = linear('Dust', 2460, w, .56, residue, True)
    cut = linear('Substrate', 1937, bright, .75, r, True)
    strength, = control(1777, 'Scuff strength')
    marks = mul('Exposure', 1934, cut, strength)

    # Darken softened pigments. A touch of the neutral metal shows through
    # scratches; dust close to actual joints has a subdued warm hue.
    base, tint = control(796, 'Base Color', 'Tint')
    a = linear('Variability', 650, bloom, .217, .73)
    b = linear('Lacquer density', 717, tooth, .323, a)
    aged = linear('Honed grain', 772, grit, .413, -.2065)
    tint_lift = math('ADD', 'Pigment breakup', 778, aged, b)
    dyed = mix('MULTIPLY', 'Pigment drift', 819, base, tint, 1.)
    stock = mix('MULTIPLY', 'Rolled finish', 899, dyed, tint_lift, 1.)
    oxidised = mix('MULTIPLY', 'Black oxide', 977, stock, (.44, .45, .51, 1.), chased)
    exposed = mix('MIX', 'Nickel undercoat', 1077, oxidised, (.285, .264, .226, 1.), marks)
    haze = mul('Dry residue', 1290, dirt, .11)
    antique = mix('MIX', 'Crevices', 1080, exposed, (.073, .055, .041, 1.), haze)
    original, amount = control(1340, 'Base Color', 'Amount')
    colour = mix('MIX', 'Finish', 1030, original, antique, amount)

    # Surface roughness. Worn high spots polish bright, chipped spots matt.
    extra, = control(360, 'Roughness lift')
    low = linear('Binder', 463, bloom, .169, -.0845)
    mid = linear('Grain', 189, tooth, .185, -.0925)
    binder = math('ADD', 'Soft scatter', 356, low, mid)
    flecks = linear('Particle scatter', 358, aged, .53, binder)
    nominal = math('ADD', 'Base scatter', 391, extra, flecks)
    face = linear('Oxide bloom', 421, chased, .087, nominal)
    edge = linear('Bright ridge', 428, rim, -.074, face)
    powder = linear('Grit', 445, dirt, .113, edge)
    rubbed = linear('Dry marks', 461, g, .218, powder)
    lift = mul('Satin finish', 486, rubbed, amount)
    mat, rough, coat, sheen = control(-334, 'Metallic', 'Roughness', 'Coat Weight', 'Coat Roughness')
    roughness = math('ADD', 'Loss of gloss', 334, rough, lift, clamp=True)
    coat_rough = linear('Coat scatter', 136, lift, .95, sheen, True)
    loss = linear('Rubbed clear coat', -128, marks, -.20, -.68)
    gunmetal = linear('Dull inlay', -112, chased, -.21, loss)
    weight = linear('Retain glaze', -127, gunmetal, amount, 1., True)
    clear = mul('Clear coat', -128, coat, weight)
    veil = mul('Nonmetallic grit', 580, amount, dirt)
    dry = linear('Lacquer thinning', 663, mat, -.372, .372)
    extra_metal = linear('Reflectivity', 665, amount, dry, mat)
    metallic = linear('Oxidation', 675, veil, -.35, extra_metal, True)

    # Both normal layers receive pressure ripples and worn islands. Coarser
    # distortions remain legible in wide highlights after ray denoising.
    flow = linear('Spray flow', -733, bloom, 1.939, tooth)
    bump = linear('Tooth', -649, grit, .256, flow)
    key = linear('Crazing', -688, marks, -.59, bump)
    height = linear('Packed dirt', -717, dirt, .13, key)
    normal, coating, amt = control(-1213, 'Normal', 'Coat Normal', 'Amount')
    def enamel(title, row, previous, depth, ratio):
        strength = mul(title + ' level', row, amt, ratio)
        n = node('ShaderNodeBump', title, row)
        link(strength, n.inputs['Strength'])
        n.inputs['Distance'].default_value = depth*1.e-6
        link(height, n.inputs['Height'])
        link(previous, n.inputs['Normal'])
        return n.outputs[0]

    base_n = enamel('Undercoat', -465, normal, 92., .52)
    film_n = enamel('Outer film', -802, coating, 64., .37)
    for k, v in zip(_PORTS, (colour, metallic, roughness, clear, coat_rough, base_n, film_n)):
        link(v, final.inputs[k])
    _arrange(tree, final)
    return tree


def _arrange(tree, output):
    """Place upstream nodes to the left of every consumer, leaving work space."""
    columns = {}
    def position(n, col):
        if columns.get(n, -1) >= col:
            return
        columns[n] = col
        for s in n.inputs:
            for edge in s.links:
                position(edge.from_node, col+1)
    position(output, 0)
    for c in sorted(set(columns.values())):
        nodes = [n for n in columns if columns[n] == c]
        limit = 3200.
        for n in sorted(nodes, key=lambda n: -n.location.y):
            n.location = 1540.-c*268., min(n.location.y, limit)
            height = {'TEX_IMAGE': 465, 'TEX_NOISE': 443, 'GROUP_INPUT': 146,
                      'TEX_COORD': 282, 'ATTRIBUTE': 209, 'BUMP': 244}.get(n.type, 206)
            limit = n.location.y - height - 59.


def _install(material, layer):
    t = material.node_tree
    bsdf = next(n for n in t.nodes if n.type == 'BSDF_PRINCIPLED')
    n = t.nodes.new('ShaderNodeGroup')
    n.name = n.label = _LAYER
    n.node_tree = layer
    n.use_custom_color = True
    n.color = (.269, .171, .121)
    n.width = 253
    n.location = bsdf.location.x - 147., bsdf.location.y + 210.
    bsdf.location.x += 240.
    for out in (o for o in t.nodes if o.type == 'OUTPUT_MATERIAL'):
        out.location.x += 240.
    for port in _PORTS:
        socket = bsdf.inputs[port]
        if socket.is_linked:
            t.links.new(socket.links[0].from_socket, n.inputs[port])
        else:
            n.inputs[port].default_value = socket.default_value
    n.select = False
    t.nodes.active = n
    return n


def apply(shell_collection, profile='screen'):
    """Set an independent, reversible finish on the six exterior materials.

    Returns the number of treated materials. The 'original' profile restores
    the actual Principled input links while retaining an inert layer for
    immediate comparison. Skip this call for a file without the extra layer.
    """
    amount, enamel, steel, marks = _PROFILES[profile]
    objects = [o for o in shell_collection.all_objects if o.type == 'MESH'
               and o.name[:2].isdigit() and 1 <= int(o.name[:2]) <= 15
               and any(m and m.name.startswith('Helmet  |  ') for m in o.data.materials)]
    targets = {}
    for obj in objects:
        for mat in obj.data.materials:
            if mat is None or not mat.name.startswith('Helmet  |  '):
                continue
            for label, kind in _MATERIALS.items():
                if mat.name.startswith('Helmet  |  '+label):
                    targets[mat] = kind
                    break
    if not targets:
        return 0
    existing = [m.node_tree.nodes.get(_LAYER) for m in targets]
    group = next((n.node_tree for n in existing if n is not None), None)
    if not group:
        if amount <= 0.:
            return 0
        _weight_fields(objects)
        group = _layer()
    for mat, kind in targets.items():
        tree = mat.node_tree
        bsdf = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
        n = tree.nodes.get(_LAYER) or _install(mat, group)
        n.inputs['Amount'].default_value = amount
        n.inputs['Scuff strength'].default_value = marks
        n.inputs['Tint'].default_value = {
            'paint': (.888, 1.132, .926, 1.),
            'steel': (.859, .782, .726, 1.),
            'oxide': (.935, .914, .776, 1.),
            'facet': (.748, .666, .609, 1.),
        }[kind]
        n.inputs['Roughness lift'].default_value = enamel if kind == 'paint' else steel
        for port in _PORTS:
            dst = bsdf.inputs[port]
            src = n.inputs[port]
            if amount:
                tree.links.new(n.outputs[port], dst)
            elif src.is_linked:
                tree.links.new(src.links[0].from_socket, dst)
            elif dst.is_linked:
                tree.links.remove(dst.links[0])
        mat['Finishing profile'] = profile
    return len(targets)
