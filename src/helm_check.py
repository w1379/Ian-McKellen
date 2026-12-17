"""Static surface and fibre clearance tests for an assembled portrait.

blender -b work/g01.blend -t 3 -P src/helm_check.py
blender -b work/g01.blend -t 3 -P src/helm_check.py -- --detail joy laugh
blender -b work/g01.blend -t 3 -P src/helm_check.py -- --offset JawSlide=-1 rest

Tests the evaluated mesh and grooms in memory. Saves no scene or animation.
"""
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controls
import poses
from helm import _array


def _obstacle(collection, head, graph):
    """Build one triangle tree in head space and map triangle IDs to parts."""
    vertices, indices, tags, start = [], [], [], 0
    inv = head.matrix_world.inverted()
    for obj in collection.all_objects:
        if obj.type != 'MESH':
            continue
        ev = obj.evaluated_get(graph)
        basis = np.asarray(inv @ ev.matrix_world)
        mesh = ev.data
        co = _array(mesh.vertices, 'co', 3, np.float32)
        vertices.append(co @ basis[:3, :3].T + basis[:3, 3])
        tris = _array(mesh.loop_triangles, 'vertices', 3)
        indices.append(tris + start)
        tags.append(np.full(len(tris), int(obj.name[:2]), dtype=np.int32))
        start += len(co)
    v, f = np.concatenate(vertices), np.concatenate(indices)
    tree = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
    return tree, np.concatenate(tags)


def _range(x):
    return f"{(1000.*x.min(axis=0)).round(2)} to {(1000.*x.max(axis=0)).round(2)}"


def _skin(head, graph, tree, part):
    """Triangle intersections for all hard surfaces and cushions after modifiers."""
    skin = BVHTree.FromObject(head, graph)
    pairs = np.asarray(skin.overlap(tree), dtype=np.int32)
    if pairs.size == 0:
        return 0
    me = head.evaluated_get(graph).data
    for k in np.unique(part[pairs[:, 1]]):
        indices = np.unique(pairs[part[pairs[:, 1]] == k, 0])
        corners = np.array([me.polygons[i].center for i in indices])
        print(f'  skin | {k:02} | {len(indices)} faces | {_range(corners)}', flush=True)
    return len(pairs)


def _fibres(obj, graph, head, tree, part, steps, detail):
    ev = obj.evaluated_get(graph)
    g = ev.data
    count = len(g.curves)
    if not count:
        return 0
    keys = len(g.points) // count
    if np.any(np.diff([s.value for s in g.curve_offset_data]) != keys):
        raise ValueError(f"{obj.name} requires fixed-size strands")
    matrix = np.asarray(head.matrix_world.inverted() @ ev.matrix_world)
    pos = _array(g.attributes['position'].data, 'vector', 3, np.float32)
    co = (pos @ matrix[:3, :3].T + matrix[:3, 3]).reshape(count, keys, 3)
    radius = _array(g.attributes['radius'].data, 'value', dtype=np.float32).reshape(count, keys)
    # A loose bounding sphere encloses the complete interpolated strand.
    c = .5 * (co.min(axis=1) + co.max(axis=1))
    r = 1.4 * np.linalg.norm(co - c[:, None], axis=2).max(axis=1) + radius.max(axis=1)
    ids = np.asarray([i for i in range(count)
                      if tree.find_nearest(c[i], r[i])[0] is not None], dtype=int)
    if not len(ids):
        return 0
    # Segment-triangle tests along the Catmull-Rom centreline, supplemented
    # by radius checks at the same samples to detect glancing contacts.
    t = np.linspace(0., keys - 1., (keys - 1) * steps + 1)
    seg = np.minimum(t.astype(int), keys - 2)
    f = (t - seg)[None, :, None]
    a, b, d, e = (co[ids[:, None], (seg + j).clip(0, keys - 1)] for j in (-1, 0, 1, 2))
    dense = b + .5 * f * ((d - a) + f * (2*a - 5*b + 4*d - e + f * (3*(b - d) + e - a)))
    thickness = radius[ids[:, None], seg] * (1. - f[0, :, 0]) + radius[ids[:, None], seg + 1] * f[0, :, 0]
    seen = set()
    touches = {}
    for i, path, rad in zip(ids, dense, thickness):
        hits = {}
        points = [Vector(p) for p in path]
        for j, v in enumerate(points):
            if j+1 < len(points):
                u = points[j+1] - v
                hit, n, p, s = tree.ray_cast(v, u, u.length)
                if hit is not None:
                    hits.setdefault(part[p], []).append(('in' if n.dot(u) < 0 else 'out', j, np.array(hit)))
            hit, _, p, _ = tree.find_nearest(v, rad[j])
            if hit is not None:
                hits.setdefault(part[p], []).append(('edge', j, np.array(hit)))
        for k, contacts in hits.items():
            seen.add(i)
            x = np.asarray([val for mode, j, val in contacts])
            touches.setdefault(k, []).append((i, x, any(m != 'edge' for m, *_ in contacts)))
            if detail:
                print(f'    {obj.name} {i} part {k:02}', [(m,j) for m,j,_ in contacts],
                      _range(x), flush=True)
    for k, group in touches.items():
        centres = np.concatenate([h[1] for h in group])
        pierce = sum(h[2] for h in group)
        print(f'  {obj.name} | {k:02} | {len(group)} fibres, {pierce} cross | {_range(centres)}', flush=True)
    return len(seen)


def check(selection=(), amount=1., detail=False, steps=4, offsets=None, level=None, brows=False):
    head = bpy.data.objects['Ian   |   face']
    crown = bpy.data.collections['03  |  Corona']
    hair = [o for o in bpy.context.scene.objects if o.type == 'CURVES']
    master = bpy.data.objects[controls.MASTER]
    entries = list(poses.poses)
    origin = entries[master['Pose']], master['Amount']
    alternate = entries[master.get('Pose B', 0)]
    ratio = master.get('Mix', 0.)
    levels = [(m, m.levels, m.show_viewport) for m in head.modifiers if m.type=='SUBSURF']
    displacement = [(m, m.show_viewport) for m in head.modifiers if m.type=='DISPLACE']
    initial = {}
    for i, (group, fields) in enumerate(poses.GROUPS.items(), 1):
        sliders = bpy.data.objects[f'{i:02}   /   ' + group]
        initial.update({n: sliders[n] for field in fields for n in poses.names(field)})
    values = {} if offsets is None else dict(offsets)
    unknown = set(values) - set(initial)
    if unknown:
        raise ValueError(f'Unknown control(s): {sorted(unknown)}')
    try:
        if level is not None:
            for m, _, _ in levels:
                m.levels = level
                m.show_viewport = True
            for m, _ in displacement:
                m.show_viewport = True
        controls.set_pose('rest', extra=values)
        graph = bpy.context.evaluated_depsgraph_get()
        tree, part = _obstacle(crown, head, graph)
        results = {}
        tests = {k:(k, values) for k in selection or poses.poses}
        if brows:
            from loads import brow_limits
            tests.update({k:('rest', v) for k,v in brow_limits().items()})
        for name, (preset, overrides) in tests.items():
            t = time.perf_counter()
            controls.set_pose(preset, amount, extra=overrides)
            graph = bpy.context.evaluated_depsgraph_get()
            print('POSE', name, flush=True)
            faces = _skin(head, graph, tree, part)
            touched = sum(_fibres(o, graph, head, tree, part, steps, detail) for o in hair)
            print(f'  result {name} | {faces} skin contacts | {touched} fibres | {time.perf_counter()-t:.2f}s',
                  flush=True)
            results[name] = faces, touched
        print('SUMMARY', results, flush=True)
        return results
    finally:
        for m, value, visible in levels:
            m.levels, m.show_viewport = value, visible
        for m, visible in displacement:
            m.show_viewport = visible
        controls.set_pose(*origin, extra=initial, alternate=alternate, ratio=ratio)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--amount', type=float, default=1.)
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--brows', action='store_true', help='Also check three strong brow combinations.')
    parser.add_argument('--level', type=int, choices=(1, 2))
    parser.add_argument('--detail', action='store_true')
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--offset', action='append', default=[], metavar="CONTROL=VALUE")
    parser.add_argument('names', nargs='*')
    options = parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    offsets = {}
    for item in options.offset:
        field, value = item.rsplit('=', 1)
        for channel in poses.names(field):
            offsets[channel] = float(value)
    results = check(options.names, options.amount, options.detail, options.steps, offsets, options.level, options.brows)
    if options.strict and any(a or b for a,b in results.values()):
        raise RuntimeError('Helmet contacts detected')
