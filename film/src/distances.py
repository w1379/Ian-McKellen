"""Waverley Bridge public set dressing for the forward and reverse units.
The south-facing shot retains the original working city. The portrait unit sees the northern half
and the reflected facades. Small invisible objects and dense underground geometry stay off stage.
"""
from pathlib import Path
import bpy,sys,os,json,math
from collections import Counter
from mathutils import Vector
F=Path(__file__).resolve().parents[1]
OUT=F/'work'/'town'
d=bpy.data
s=bpy.context.scene
def material_sheet(objects,path):
    mats=Counter(mat for ob in objects if ob.type=='MESH' for mat in ob.data.materials if mat is not None)
    report=[]
    for m,num in mats.most_common():
        nodes=m.node_tree.nodes if m.node_tree else []
        def inp(a):
            if a.is_linked:return a.links[0].from_node.name
            try:return [round(v,3)for v in a.default_value]
            except TypeError:return round(a.default_value,3)
        pbr=next((n for n in nodes if n.type=='BSDF_PRINCIPLED'),None)
        report.append(dict(name=m.name,count=num,viewport=list(m.diffuse_color),nodes=len(nodes),
                      pbr={k:inp(pbr.inputs[k])for k in ['Base Color','Roughness','Emission Color','Emission Strength','Alpha','Metallic']}if pbr else {},
                      emit=[inp(n.inputs['Strength']) for n in nodes if n.type=='EMISSION']))
    path.write_text(json.dumps(report,ensure_ascii=False),'utf8')
def strip():
    print('Loaded',len(s.objects),len(d.images),flush=True)
    # One copy of each visible mesh. Parent object transforms are kept for the parked cars.
    dest=d.collections.new('Edinburgh   /   Reverse')
    parts={}
    keep=set()
    def add(col,o):
        if o in keep:return
        keep.add(o)
        if col not in parts:
            parts[col]=d.collections.new('Reverse   /   '+col)
            dest.children.link(parts[col])
        parts[col].objects.link(o)
    for c in list(s.collection.children):
        if c.name in ['14','00','05','06','07','08']:continue
        for o in c.all_objects:
            if o.hide_render or o.type not in {'MESH','LIGHT'}:continue
            if o.type=='LIGHT':continue
            name=o.users_collection[0].name
            if c.name=='01' and name not in ('Street levels','Rolled asphalt','Kerbs','Stone flags','Rainwater'):continue
            if c.name=='02' and name in ('Platform colonnade','7 steel spans','Cycles','Gutter drift'):continue
            if c.name=='12' and name not in ('North canopy','Turf and walks','Park furniture','Cousin terrace'):continue
            if c.name=='13' and name not in ('17 · The Booking Office','North · arrival','South · departure','Wet glazing',
                '17  ·  The Booking Office','31–33 · Waverley Bridge','Concourse beyond the ramp',
                'Market Street warehouses','Waverley Steps','Downhill · The Doric to Craig’s Close'):continue
            if c.name=='15' and name in ('Scott and Maida','Young trees','Ground cover'):continue
            if c.name=='10' and name.split(' ')[0] in ('06','07','09','10','11','12','13'):continue
            if c.name=='04' and name!='The junction' and 'Cockburn' not in name:continue
            bb=[o.matrix_world@Vector(b)for b in o.bound_box]
            x0,y0,z0=[min(b[k]for b in bb)for k in range(3)]
            x1,y1,z1=[max(b[k]for b in bb)for k in range(3)]
            if z1<59. or y0>222. or x0>163. or x1< -163.:continue
            if c.name=='12' and x0>99.:continue
            if c.name=='13' and y0>130.:continue
            if c.name=='04' and z1<68.:continue
            if c.name=='01' and y0>140.:continue
            if max(x1-x0,y1-y0,z1-z0)<.122 and not c.name=='10':continue
            for mod in list(o.modifiers):
                if mod.type=='BEVEL':o.modifiers.remove(mod)
            insert=o
            while insert is not None:
                add(c.name,insert)
                insert=insert.parent
    print('Parts',[(lab,len(group.objects),sum(len(o.data.polygons) for o in group.objects if o.type=='MESH'))for lab,group in parts.items()],flush=True)
    material_sheet(keep,OUT/'reverse_mats.json')
    material_sheet(list(s.objects),OUT/'all_mats.json')
    path=OUT/'Reverse.blend'
    bpy.data.libraries.write(str(path),{dest},path_remap='ABSOLUTE',fake_user=True,compress=True)
    print('Done',path.stat().st_size,flush=True)
if __name__=='__main__':strip()
