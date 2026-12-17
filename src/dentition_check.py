"""Pose-level oral geometry checks for the portrait (run in Blender).

    metrics = inspect(head, upper, lower, feat=face['feat'])

From the project root, substitute the path to the assembled portrait:
    blender -b --disable-autoexec portrait.blend --python-exit-code 1
        --python src/dentition_check.py -- --suite portrait --level 1 --deep --strict
Run as a single command. Add --output report.json for the full report or
--only Round vowelO for two studies. The scene provides its lip coordinates.

inspect() reads the current pose without mutations. A batch temporarily
applies independent control settings and restores them before returning.
Buried junctions are intentional where the tongue meets the floor, gingiva
surrounds each tooth neck, or the lining joins the rear of the mouth.
Distances are millimetres. Contacts count overlapping triangle pairs.
Lip and tongue distances use vertex-to-triangle samples. Both matched
boundaries also include the points added by the subdivision modifier.
"""

from pathlib import Path
from itertools import combinations
import argparse
import json
import sys

import bpy
from mathutils.bvhtree import BVHTree
import numpy as np


class _Surface:
    def __init__(self, obj, graph, basis, *, head=False):
        self.obj = obj
        self.label = str(obj.get('FDI',obj.get('oral_part','head')))
        self.kind = obj.get('oral_part','head')
        o = obj.evaluated_get(graph)
        mesh = o.data
        matrix = np.array(basis@o.matrix_world, dtype=float)
        xyz = np.empty((len(mesh.vertices),3),dtype=np.float32)
        mesh.vertices.foreach_get('co',xyz.ravel())
        xyz = (xyz@matrix[:3,:3].T+matrix[:3,3])*1000.
        tris = np.empty((len(mesh.loop_triangles),3),dtype=np.int32)
        mesh.loop_triangles.foreach_get('vertices',tris.ravel())
        self.full = xyz
        if head:
            # Restrict acceleration geometry to the maxillary and chin
            # region. Keep the complete loop indexing for the seam check.
            relevant = ((np.abs(xyz[:,0])<54.) & (xyz[:,1]>-28.) & (xyz[:,1]<100.)
                        & (xyz[:,2]>-161.) & (xyz[:,2]<-30.))
            tris = tris[np.any(relevant[tris],axis=1)]
            keep, inverse = np.unique(tris.ravel(),return_inverse=True)
            xyz=xyz[keep]
            tris=inverse.reshape(-1,3)
            self.original=keep
        self.triangles=tris
        self.xyz=xyz
        self.box=(xyz.min(0), xyz.max(0))
        self.tree=self.make_tree()

    def make_tree(self, valid=None):
        triangles=self.triangles if valid is None else self.triangles[valid]
        return BVHTree.FromPolygons(self.xyz.tolist(),triangles.tolist(),all_triangles=True)

    def contact(self, other):
        if np.any(self.box[0]>other.box[1]) or np.any(other.box[0]>self.box[1]):
            return 0
        return len(self.tree.overlap(other.tree))

    def self_contacts(self, valid=None):
        tris=self.triangles if valid is None else self.triangles[valid]
        if not len(tris):
            return 0
        tree=self.tree if valid is None else self.make_tree(valid)
        contacts=tree.overlap(tree)
        return sum(i<j and not any(e in tris[i] for e in tris[j]) for i,j in contacts)

    def boundary_loop(self, anchors):
        # After subdivision, extra vertices lie between the original lip
        # edge indices. Use incidence of undirected edges to find them.
        f=self.triangles.astype(np.int64)
        n=len(self.xyz)
        following=np.roll(f,-1,axis=1)
        code=np.minimum(f,following)*n+np.maximum(f,following)
        pair,count=np.unique(code.ravel(),return_counts=True)
        border=pair[count==1]
        a,b=border//n,border%n
        if hasattr(self,'original'):
            a,b=self.original[a],self.original[b]
        neighbors={}
        for i,j in zip(a.tolist(),b.tolist()):
            neighbors.setdefault(i,[]).append(j)
            neighbors.setdefault(j,[]).append(i)
        start=int(anchors[0])
        loop=[start]
        last=None
        current=start
        for _ in range(len(neighbors)):
            adj=neighbors.get(current,())
            if len(adj)!=2:
                raise ValueError('Open or branched inner-lip boundary.')
            nxt=adj[0] if adj[0]!=last else adj[1]
            if nxt==start:
                break
            loop.append(nxt)
            last,current=current,nxt
        step,extra=divmod(len(loop),len(anchors))
        if extra or not step:
            raise ValueError('Unevenly subdivided inner-lip boundary.')
        if loop[step]!=anchors[1]:
            loop=[start,*loop[:0:-1]]
        if not np.array_equal(loop[::step],anchors):
            raise ValueError('Unmatched lip loop ordering.')
        return np.array(loop,dtype=np.int32)


def _bound_lips(head):
    """Recover the lip loops from the wet-surface coordinates in the .blend."""
    attr=head.data.attributes.get('Oral · lip depth')
    if not attr or attr.domain!='POINT' or attr.data_type!='FLOAT_VECTOR':
        return None
    coords=np.empty((len(attr.data),3),dtype=np.float32)
    attr.data.foreach_get('vector',coords.ravel())
    # The intrinsic ellipse is centred 0.58 mm off the portrait midline.
    x,y,r=coords.T
    active=(x*x+y*y)>1.
    table=np.zeros_like(coords)
    table[active,0]=np.where(y[active]<0.,-2.,2.)
    table[active,1]=-r[active]
    table[active,2]=x[active]-.58
    return table


def inspect(head, upper, lower, feat=None, deep=False):
    """Return pose diagnostics without moving the rig.

    The optional feature array overrides the rolled lip coordinates stored
    by dentition.finish_lips. Subdivision retains the original vertex prefix and
    inserts new edge samples. deep=True also tests self-intersections
    of the oral components and the region around the lips.
    """
    bpy.context.view_layer.update()
    graph=bpy.context.evaluated_depsgraph_get()
    basis=upper.evaluated_get(graph).matrix_world.inverted()
    face=_Surface(head,graph,basis,head=True)
    parts=[_Surface(obj,graph,basis) for root in (upper,lower)
           for obj in root.children if obj.type=='MESH' and 'oral_part' in obj]
    teeth=[s for s in parts if s.kind=='tooth']
    expected={10*q+n for q in range(1,5) for n in range(1,8)}
    actual=[int(s.obj['FDI']) for s in teeth]
    warnings=[]
    if len(teeth)!=28 or set(actual)!=expected:
        warnings.append('Missing or duplicated tooth identifiers')
    component={s.kind:s for s in parts}
    for name in ('tooth','gingiva','tongue','recess','floor','palate','vestibule'):
        if name not in component:
            warnings.append('Missing '+name)
    contacts={}
    seated=set()
    gum_roots=[s.obj.parent for s in parts if s.kind=='gingiva']
    if len(gum_roots)!=2 or set(gum_roots)!={upper,lower}:
        warnings.append('Each dental arch needs its own gingival margin.')
    def record(a,b,count):
        if count:
            contacts[a+' / '+b]=int(count)
    for a,b in combinations(teeth,2):
        record(a.label,b.label,a.contact(b))
    tongue=component.get('tongue')
    for part in parts:
        if tongue and part.kind in ('palate','vestibule','recess','gingiva'):
            record('tongue',part.obj.name,tongue.contact(part))
        if part.kind=='gingiva':
            for crown in teeth:
                contact=part.contact(crown)
                if part.obj.parent!=crown.obj.parent:
                    record(part.obj.name,crown.label,contact)
                elif contact:
                    seated.add(crown.label)
                else:
                    warnings.append('Tooth '+crown.label+' detached from its gingival margin')
            side='palate' if part.obj.parent==upper else 'floor'
            if side in component and not part.contact(component[side]):
                warnings.append('Gingival margin detached from '+side)
        if part.kind!='vestibule':
            record('face',part.obj.name,face.contact(part))
        if part.kind in ('tongue','vestibule','recess'):
            for crown in teeth:
                record(part.label,crown.label,part.contact(crown))
        if deep:
            record(part.obj.name,'self',part.self_contacts())

    metrics = dict(tooth_count=len(teeth), seated_tooth_count=len(seated),
                   surface_count=len(parts), contacts=contacts, warnings=warnings,
                   seam_max_mm=None, closest_tooth_mm=None)
    if tongue and 'floor' in component and not tongue.contact(component['floor']):
        warnings.append('Tongue has separated from the sublingual floor')
    if deep and tongue and 'palate' in component:
        roof=component['palate'].tree
        gap=min(roof.find_nearest(v)[3] for v in tongue.xyz.tolist())
        metrics['tongue_palate_mm']=float(gap)
    if feat is None:
        feat=_bound_lips(head)
    if feat is not None:
        feat=np.asarray(feat)
        subdivided=len(feat)!=len(face.full)
        has_sub=any(m.type=='SUBSURF' and m.show_viewport and m.levels for m in head.modifiers)
        if (len(feat)!=len(head.data.vertices) or len(face.full)<len(feat)
                or (subdivided and not has_sub)):
            warnings.append('Head topology and feature table do not correspond.')
        else:
            lip=np.abs(feat[:,0])==2
            rim=np.flatnonzero(lip & (np.abs(feat[:,1]+10.)<.01))
            if not len(rim):
                warnings.append('Missing the innermost lip loop.')
            if len(rim):
                for k,label in ((0.,'lip_mid_mm'),(-2.,'inner_lip_mid_mm')):
                    row=np.abs(feat[:,1]-k)<.01
                    def center(sign):
                        side=np.flatnonzero(row & (feat[:,0]==sign))
                        return side[np.argmin(np.abs(feat[side,2]))] if len(side) else None
                    top,bottom=center(2),center(-2)
                    if top is not None and bottom is not None:
                        metrics[label]=float(face.full[top,2]-face.full[bottom,2])
                if deep:
                    if subdivided:
                        x,y,z=face.xyz.T
                        local=(np.abs(x)<40.)&(y<22.)&(z>-109.)&(z<-54.)
                    else:
                        local=(lip&(feat[:,1]<7.1))[face.original]
                    mask=local[face.triangles].all(axis=1)
                    record('lips','self',face.self_contacts(mask))
            if len(rim) and 'vestibule' in component:
                bridge=component['vestibule']
                try:
                    a=face.boundary_loop(rim) if subdivided else rim
                    b=np.arange(len(rim))
                    if len(bridge.full)!=len(bridge.obj.data.vertices):
                        b=bridge.boundary_loop(b)
                    if len(a)!=len(b):
                        raise ValueError('Mismatched subdivision of the inner-lip surfaces.')
                    seam=bridge.full[b]-face.full[a]
                    metrics['seam_samples']=len(a)
                    metrics['seam_max_mm']=float(np.linalg.norm(seam,axis=1).max())
                    if metrics['seam_max_mm']>.023:
                        warnings.append('Inner lip return has separated')
                    # Exclude only the triangles at the common boundary.
                    foreign=~np.isin(face.original,a)
                    off_seam=foreign[face.triangles].all(axis=1)
                    off_bridge=~np.isin(bridge.triangles,b).any(axis=1)
                    hits=bridge.tree.overlap(face.tree)
                    record('face','vestibule',sum(off_seam[i] or off_bridge[j] for j,i in hits))
                    recess=component.get('recess')
                    size=len(rim)
                    count=recess.obj.get('oral_rim_count') if recess else None
                    if count is not None and count!=size:
                        warnings.append('The opening and rear wall have different rim sizes.')
                    if count==size:
                        # Opposed boundary loops also join the rear of the mouth.
                        bottom=np.arange(len(bridge.obj.data.vertices)-size,len(bridge.obj.data.vertices))
                        rear=(size//2-np.arange(size))%size
                        c=bridge.boundary_loop(bottom)
                        d=recess.boundary_loop(rear)
                        if len(c)!=len(d):
                            raise ValueError('Mismatched subdivision of the rear surfaces.')
                        seam=bridge.full[c]-recess.full[d]
                        metrics['rear_seam_max_mm']=float(np.linalg.norm(seam,axis=1).max())
                        if metrics['rear_seam_max_mm']>.023:
                            warnings.append('The rear lining has separated')
                        off_b=~np.isin(bridge.triangles,c).any(axis=1)
                        off_r=~np.isin(recess.triangles,d).any(axis=1)
                        hits=bridge.tree.overlap(recess.tree)
                        record('recess','vestibule',sum(off_b[j] or off_r[i] for j,i in hits))
                except ValueError as err:
                    warnings.append(str(err))
            if teeth and len(rim):
                count=np.cumsum([0]+[len(t.xyz) for t in teeth])
                tris=np.concatenate([t.triangles+k for t,k in zip(teeth,count)])
                xyz=np.concatenate([t.xyz for t in teeth])
                crowns=BVHTree.FromPolygons(xyz.tolist(),tris.tolist(),all_triangles=True)
                chosen=face.full[:len(feat)][lip & (feat[:,1]<=0.)]
                nearest=min(crowns.find_nearest(v)[3] for v in chosen.tolist())
                metrics['closest_tooth_mm']=float(nearest)
    metrics['ok']=not contacts and not warnings
    return metrics


def _studies(suite, definitions):
    cases={}
    if suite in ('poses','portrait','all'):
        cases.update({name:(name,1.,{}) for name in definitions.poses})
    if suite in ('round','portrait','all'):
        cases.update({
            'Round':('rest',1.,{'Round':1.}),
            'RoundHalf':('rest',1.,{'Round':.5}),
            'RoundOpen':('rest',1.,{'Round':1.,'JawOpen':.57}),
            'RoundFunnel':('rest',1.,{'Round':1.,'JawOpen':.55,'Funnel':.78,'Purse':.43}),
            'vowelO':('vowelO',1.,{}),
            'vowelOhalf':('vowelO',.5,{}),
            'vowelORound':('vowelO',1.,{'Round':1.}),
            'vowelOForward':('vowelO',1.,{'JawForward':1.}),
            'vowelOLeft':('vowelO',1.,{'JawSlide':1.}),
            'vowelORight':('vowelO',1.,{'JawSlide':-1.}),
            'vowelOWide':('vowelO',1.,{'JawOpen':1.})
        })
    if suite in ('mouth','all'):
        for group in ('Mouth','Lips','Tongue'):
            for key in definitions.GROUPS[group]:
                names=definitions.names(key)
                for name in names:
                    lo,hi=definitions.channels[name]
                    cases[name]=('rest',1.,{name:hi})
                    if lo<0.:
                        cases[name+' negative']=('rest',1.,{name:lo})
                if len(names)>1:
                    cases[key+' both']=('rest',1.,{name:1. for name in names})
    return cases


def inspect_studies(head, upper, lower, feat=None, *, suite='portrait', deep=False, level=None, only=None):
    """Evaluate independent, static controls and restore the initial study.

    The matching controls.py and poses.py are required for a batch. Set
    level=1 to evaluate all oral meshes and the head at one subdivision.
    This does not change the stored scene or insert any keyframes.
    """
    from importlib import import_module
    controls=import_module('controls')
    definitions=import_module('poses')
    objs=bpy.data.objects
    master=objs[controls.MASTER]
    # An earlier portrait may have a shorter list saved in its RNA drivers.
    # Never attribute the neutral face of an out-of-range index to a preset.
    ui=master.id_properties_ui('Pose').as_dict()
    stored=int(ui['max'])+1
    current=list(definitions.poses)
    names=current[:stored]
    expected=[f'{i} {name}' for i,name in enumerate(names)]
    labels=[p.strip() for p in ui.get('description','').split('/')]
    if len(names)!=stored or labels!=expected:
        raise ValueError('The scene and poses.py use different preset names or ordering.')
    cases={label:data for label,data in _studies(suite,definitions).items() if data[0] in names}
    if only:
        cases={name:cases[name] for name in only}
    if not cases:
        raise ValueError('Choose at least one study')
    if feat is None:
        feat=_bound_lips(head)
        if feat is None:
            raise ValueError('Pass a matching face.npz or use the portrait with wet-lip coordinates.')
    sliders={}
    for count,(label,fields) in enumerate(definitions.GROUPS.items(),1):
        ob=objs[f'{count:02}   /   '+label]
        for key in fields:
            for item in definitions.names(key):
                if item not in ob:
                    raise ValueError(f'Missing {item}. Use the controls and poses matching this scene.')
                sliders[item]=ob[item]
    index=int(master['Pose'])
    original=list(definitions.poses)[index]
    amount=float(master['Amount'])
    levels=[]
    stats={}
    try:
        if level is not None:
            for obj in [head,*upper.children,*lower.children]:
                if obj!=head and not obj.get('oral_part'):
                    continue
                for modifier in obj.modifiers:
                    if modifier.type=='SUBSURF':
                        levels.append((modifier,modifier.levels,modifier.show_viewport))
                        modifier.show_viewport=True
                        modifier.levels=level
        for name,(key,weight,extra) in cases.items():
            controls.set_pose(key,amount=weight,extra=extra)
            result=inspect(head,upper,lower,feat,deep)
            stats[name]=result
            status='OK' if result['ok'] else 'FAIL'
            print('Mouth',name,status,json.dumps(result,ensure_ascii=False),flush=True)
    finally:
        for modifier,lvl,visible in levels:
            modifier.levels=lvl
            modifier.show_viewport=visible
        controls.set_pose(original,amount=amount,extra=sliders)
    failed=[name for name,result in stats.items() if not result['ok']]
    return dict(file=Path(bpy.data.filepath).name,suite=suite,level=level,deep=deep,
                count=len(stats),ok=not failed,failures=failed,results=stats)


def _cli():
    p=argparse.ArgumentParser(description='Static portrait oral geometry checks in millimetres.')
    p.add_argument('--head',default='Ian   |   face')
    p.add_argument('--upper',default='Maxilla  |  rest')
    p.add_argument('--lower',default='Mandible  |  hinge')
    p.add_argument('--npz',type=Path,help='Override the embedded lip coordinates with a matching face.npz.')
    p.add_argument('--deep',action='store_true',help='Include self-intersections and tongue clearance.')
    p.add_argument('--strict',action='store_true',help='Raise after writing the report on failure.')
    p.add_argument('--suite',choices=('poses','round','portrait','mouth','all'),
                   help='portrait combines poses and round. all also includes individual controls.')
    p.add_argument('--only',nargs='+',help='Restrict a suite to named cases.')
    p.add_argument('--level',type=int,choices=(0,1,2),
                   help='Subdivision level during a suite. Omit to use the viewport settings.')
    p.add_argument('--output',type=Path,help='Optional JSON report path.')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    objs=bpy.data.objects
    feat=None
    if a.npz is not None:
        with np.load(a.npz) as data:
            feat=data['feat']
    args=(objs[a.head],objs[a.upper],objs[a.lower],feat)
    if a.suite:
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        try:
            result=inspect_studies(*args,suite=a.suite,deep=a.deep,level=a.level,only=a.only)
        finally:
            sys.path.pop(0)
        print('Checks',result['count'],'failed',result['failures'],flush=True)
    else:
        if a.level is not None or a.only:
            p.error('--level and --only require --suite')
        result=inspect(*args,deep=a.deep)
        print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    if a.strict and not result['ok']:
        raise RuntimeError('Check oral geometry and pose controls above.')


if __name__=='__main__':
    _cli()
