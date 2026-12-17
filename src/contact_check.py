"""Validate a loaded portrait without rendering, saving it or advancing the time."""
from pathlib import Path
import numpy as np
import os,sys,bpy,json,time
from mathutils.bvhtree import BVHTree
from mathutils import Vector
source=Path(__file__).resolve().parent
dest=source.parent / "work"
sys.path.insert(0,str(source))
import optics,controls,poses,optics_contact as oc,optics_tear as ot
npz=np.load(dest / os.getenv("SNAP","face.npz"))
V,F,Q=npz['verts'],npz['feat'],npz['quads']
head=next(o for o in bpy.data.objects if o.type=='MESH' and o.data.shape_keys and len(o.data.shape_keys.key_blocks)>44)
assert len(head.data.vertices)==len(V)
roots={int(np.sign(o.location.x)):o for o in bpy.data.objects if o.get("globe_radius_mm")}
assert sorted(roots)==[-1,1],roots
lac=next(o for o in bpy.data.objects if o.get("lacrimal_v1"))
print(head.name,len(head.data.vertices),len(head.data.shape_keys.key_blocks),[o.name for o in roots.values()],lac.name)
print("Modifiers",[(m.name,m.type,m.show_viewport) for m in head.modifiers],[(m.name,m.type,m.show_viewport) for m in lac.modifiers])
cmod=next(m for m in head.modifiers if m.type=='NODES' and m.node_group.get("eyelid_contact_v1"))
print("Contact",len(cmod.node_group.nodes))
post=os.getenv("SUB","1")!="0"
for ob in (head,lac):
 for m in ob.modifiers:
  if m.type=="SUBSURF":
   m.show_viewport=post
   m.levels=int(os.getenv("SUB","1"))
if post:
 qattr=head.data.attributes.new("QA source","FLOAT_VECTOR","POINT")
 qattr.data.foreach_set("vector",np.ascontiguousarray(F,dtype=np.float32).ravel())
 tt=lac.data.attributes.new("QA partition","INT","POINT")
 tt.data.foreach_set("value",np.array([v.groups[0].group for v in lac.data.vertices],dtype=np.int32))
for ob in bpy.data.objects:
 if ob.type in ('CURVE','CURVES','FONT'):ob.hide_viewport=True
def read(seq,name,width=1,dtype=np.float32):
 arr=np.empty(len(seq)*width,dtype)
 seq.foreach_get(name,arr)
 return arr.reshape(-1,width) if width>1 else arr
def positions(me):return read(me.vertices,"co",3).astype(float)*[1000.,-1000.,1000.]
def quads(me):return read(me.loops,"vertex_index",1,np.int32).reshape(-1,4)
bco=positions(head.data)
print("Base alignment",float(np.max(abs(V-bco))))
assert np.max(abs(V-bco))<.0001
zone=abs(F[:,0])==1.
sel=np.flatnonzero(zone)
def compact(q):
 idx,reindexed=np.unique(q,return_inverse=True)
 return idx,reindexed.reshape(-1,4)
idx,qq=compact(Q[np.all(zone[Q],axis=1)])
rr=[]
for side in (-1,1):
 r=np.flatnonzero(zone&(F[:,1]==0)&(V[:,0]*side>0));j=np.arange(1,len(r)//2)
 j=j[(F[r[j],2]>22.)&(F[r[j],2]<42.85)]
 rr.append((r[j],r[-j]))
def collision(p,q,feat=None):
 pp=p[q]
 a=np.cross(pp[:,1]-pp[:,0],pp[:,3]-pp[:,0])
 b=np.cross(pp[:,3]-pp[:,2],pp[:,1]-pp[:,2])
 folded=np.flatnonzero((a*b).sum(1)<=0)
 fs=q.tolist()
 bv=BVHTree.FromPolygons(p.tolist(),fs,all_triangles=False)
 pairs=[(i,j) for i,j in bv.overlap(bv) if i<j and not set(fs[i]).intersection(fs[j])]
 results=dict(folds=len(folded),self=len(pairs))
 if feat is not None:
  if len(pairs):
   a,b=np.array(pairs).T
   results['pairs']=np.c_[pp[a,0],feat[q[a,0]],feat[q[b,0]]].round(4).tolist()
  if len(folded):
   results['fold']=np.c_[pp[folded,0],feat[q[folded,0]]].round(4).tolist()
 return results
def transform(side):
 obj=roots[side]
 m=head.matrix_world.inverted_safe() @ obj.matrix_world
 origin=np.array(m.translation)*[1000.,-1000.,1000.]
 axis=np.array(m.to_3x3() @ Vector((0.,-1.,0.)))*[1.,-1.,1.]
 return origin,axis/np.linalg.norm(axis)
def gap(co,feature):
 ds=[]
 for sid in (-1,1):
  center,axis=transform(sid)
  valid=(abs(abs(feature[:,0])-1.)<.05)&(feature[:,1]>=-.01)&(feature[:,1]<14.)&(co[:,0]*sid>0)
  p=co[valid]-center
  h=p@axis;r=np.sqrt(np.maximum(0.,(p*p).sum(1)-h*h))
  d=h-optics.front_mm(r)
  mask=(h>2.)&(r<11.9)
  k=feature[valid,1]
  nearest=np.argmin(np.where(mask,d,999))
  ds.append(dict(side=sid,minimum=round(float(d[nearest]),5),penetrations=int((mask&(d<-.002)).sum()),
    location=np.r_[co[valid][nearest],feature[valid][nearest]].round(4).tolist(),
    axis=axis.round(5).tolist(),rim=round(float(d[mask&(abs(k)<.04)].min()),5)))
 return ds
section=np.array([v.groups[0].group for v in lac.data.vertices])
wetQ=quads(lac.data)
wetParts=[compact(wetQ[section[wetQ[:,0]]==k]) for k in range(len(lac.vertex_groups))]
def wetcheck(p,parts):
 return [collision(p[w],sq) for w,sq in parts]
def pairSummary(ls):
 return sum(x['folds'] for x in ls),sum(x['self'] for x in ls)
mods={
 "requested":{"LookX":24.,"LookZ":11.,"LidLift.R":.6,"Squint.L":.7},
 "mirrored":{"LookX":-24.,"LookZ":11.,"LidLift.L":.6,"Squint.R":.7},
 "aperture":poses.pose(LidLift=1.),
 "pinch":poses.pose(Squint=1.),
 "dilation":poses.pose(LookX=28.,LookZ=18.,Pupil=1.,LidLift=1.),
 "reverse":poses.pose(LookX=-28.,LookZ=18.,LidLift=1.,Pupil=-1.),
 "down_L":poses.pose(LookX=28.,LookZ=-19.,Squint=1.),
 "down_R":poses.pose(LookX=-28.,LookZ=-19.,Squint=1.),
 "wide_down":poses.pose(LookX=24.,LookZ=-19.,LidLift=.85),
 "grimace":poses.pose(Squint=1.,CheekLift=1.,NoseScrunch=.72,BrowKnit=.7),
 "oblique_wink":poses.pose(Blink=(1.,.2),LookX=28.,LookZ=17.,Squint=.6),
 "other_wink":poses.pose(Blink=(.2,1.),LookX=-28.,LookZ=-19.,Squint=.72),
 "inner":poses.pose(LookX=28.,LookZ=-10.,Converge=4.3,Blink=.48),
 "outer":poses.pose(LookX=-28.,LookZ=8.,Converge=4.3,Blink=.62),
 "shut_high":poses.pose(Blink=1.,LookZ=18.,LookX=-17.),
 "shut_low":poses.pose(Blink=1.,LookZ=-19.,LookX=28.),
}
if os.getenv("BLINKGRID"):
 for j,x in enumerate([.41,.58,.68,.73,.786,.818,.846,.872,.915,.942]):
  mods["edge_"+str(j)]=poses.pose(Blink=x,LookX=25.*(-1.)**j,LookZ=12. if j%3 else -13.,Squint=.20 if j%2 else .56)
if os.getenv("RAW"):cmod.show_viewport=False
controls.set_pose('rest',extra={})
deps=bpy.context.evaluated_depsgraph_get()
sights=list(poses.poses)+list(mods)
if os.getenv("ONLY"):sights=os.getenv("ONLY").split(',')
def exact_setup():
 if not os.getenv("EXACT"):return {}
 rings={}
 for side,eye in roots.items():
  glob=oc._surface(eye)
  gm=glob.data
  pt=read(gm.vertices,"co",3)*1000.
  gm.calc_loop_triangles()
  tris=read(gm.loop_triangles,"vertices",3,np.int32)
  shape=BVHTree.FromPolygons(pt.tolist(),tris.tolist(),all_triangles=True)
  rings[side]=(shape,glob)
 return rings
if post:
 me=head.evaluated_get(deps).data
 q=quads(me)
 ff=read(me.attributes["QA source"].data,"vector",3)
 zone=abs(abs(ff[:,0])-1.)<.095
 sel=np.flatnonzero(zone)
 idx,qq=compact(q[np.all(zone[q],axis=1)])
 F=ff
 ml=lac.evaluated_get(deps).data
 section=read(ml.attributes["QA partition"].data,"value",1,np.int32)
 wetQ=quads(ml)
 wetParts=[compact(wetQ[section[wetQ[:,0]]==k]) for k in range(len(lac.vertex_groups))]
 del q
 print("SUBDIVIDED",len(me.vertices),len(idx),len(ml.vertices),np.bincount(section),flush=True)
exact=exact_setup()
def local_point(co,m):
 mat=np.array(m,dtype=float)
 return (co*[1.,-1.,1.])@mat[:3,:3].T+1000.*mat[:3,3]
def bvh(p,q):return BVHTree.FromPolygons(p.tolist(),q.tolist(),all_triangles=False)
def seal_check(co,side,body,mat,wetb):
 top,bot=rr[int(side==1)]
 aperture=(co[top,2]-co[bot,2])
 if np.median(aperture)>.20:return {}
 t=np.linspace(0,len(top)-1,206)
 mid=(co[top]+co[bot])*.5
 anchors=np.stack([np.interp(t,np.arange(len(top)),a) for a in mid.T],axis=1)
 samples=anchors[:,None,:]+np.linspace(-.55,.55,65)[None,:,None]*np.array([0.,0.,1.])
 midpoints=local_point(samples.reshape(-1,3),mat)
 mask=co[idx,0]*side>0.
 pts,faces=compact(qq[np.all(mask[qq],axis=1)])
 full=bvh(local_point(co[idx[pts]],mat),faces)
 ret={}
 for yaw,pit in ((0,0),(-29,5),(36,2),(-57,-7),(53,-8),(0,-23),(5,16)):
  a,b=np.radians([yaw,pit])
  ray=np.array(mat)[:3,:3]@np.array([np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)])
  direction=Vector((-ray).tolist())
  count=0;open_=0;through=0;miss=[]
  for i,point in enumerate(midpoints+25.*ray):
   start=Vector(point.tolist())
   light=body.ray_cast(start,direction,40.)
   if light[0] is None:continue
   count+=1
   cap=light[3]
   if full.ray_cast(start,direction,cap)[0] is not None:continue
   open_+=1
   if wetb[4].ray_cast(start,direction,cap)[0] is not None:continue
   through+=1
   if len(miss)<4:miss.append(samples.reshape(-1,3)[i].round(4).tolist())
  ret[f'{yaw}_{pit}']=[count,open_,through,miss]
 return ret
def exact_check(co,lacco,lme):
 stats={}
 trim=read(lme.attributes['Canthal depth'].data,'value')
 for si,side in enumerate((-1,1)):
  body,ob=exact[side];mat=ob.matrix_world.inverted_safe() @ head.matrix_world
  flag=(co[idx,0]*side>0)&(F[idx,1]>=-.01)
  skin_pts,skin_faces=compact(qq[np.all(flag[qq],axis=1)])
  pos=local_point(co[idx[skin_pts]],mat)
  skin=bvh(pos,skin_faces)
  pairs=body.overlap(skin)
  wet=[]
  wetb=[]
  for part in range(5):
   wi,wf=wetParts[si*5+part]
   pts=local_point(lacco[wi],mat)
   if part==4:
    depth=-pts[:,1]
    radius=np.hypot(pts[:,0],pts[:,2])
    distance=depth-optics.front_mm(radius)
    mr=np.argmin(np.where((depth>1.)&(radius<12.),distance,999.))
    margin=[round(float(distance[mr]),6),*lacco[wi[mr]].round(4).tolist(),int(np.sum((distance<0.)&(depth>1.)&(radius<12.)))]
   wt=bvh(pts,wf)
   wetb.append(wt)
   wx=body.overlap(wt)
   qwet=0
   if part in (2,3) and len(wx)>0:qwet=int(np.sum(np.max(trim[wi][wf[np.array(wx)[:,1]]],axis=1)>.018))
   wet.append([len(wx),qwet])
  cross=len(wetb[0].overlap(wetb[1]))
  iris=next(o for o in roots[side].children if o.data.shape_keys)
  iob=iris.evaluated_get(deps).data
  ib=bvh(read(iob.vertices,'co',3)*1000.,quads(iob))
  seal=seal_check(co,side,body,mat,wetb) if os.getenv("SEAL") else {}
  stats[str(side)]=dict(seal=seal,skin=len(pairs),lining=margin,film=wet,filmcross=cross,iris=len(body.overlap(ib)),skin_iris=len(skin.overlap(ib)),pupil=round(iris.data.shape_keys.key_blocks["Pupil"].value,4))
 return stats
report={}
def runpose(name):
 if name in poses.poses:
  controls.set_pose(name,extra={})
  values=poses.poses[name]
 else:
  controls.set_pose('rest',extra=mods[name])
  values=mods[name]
 actual={k.name:k.value for k in head.data.shape_keys.key_blocks[1:]}
 pred=poses.resolve(values)
 wrong={k:[actual[k],v] for k,v in pred.items() if k in actual and abs(actual[k]-v)>.0001}
 co=positions(head.evaluated_get(deps).data)
 qok=collision(co[idx],qq,F[idx])
 g=gap(co[sel],F[sel])
 widths=[round(float((co[t,2]-co[b,2]).min()),4) for t,b in rr]
 lme=lac.evaluated_get(deps).data
 lco=positions(lme)
 wet=[] if os.getenv("DRY") else wetcheck(lco,wetParts)
 check=exact_check(co,lco,lme) if exact else {}
 print('Pose',name,'driver',len(wrong),'min',*[e['minimum'] for e in g],'x',qok['folds'],qok['self'],'dz',*widths,'wet',*pairSummary(wet),flush=True)
 return dict(driver=wrong,head=qok,gap=g,width=widths,wet=wet,exact=check)
for name in sights:report[name]=runpose(name)
outname=dest/('ocular_'+os.getenv("STAGE","a")+'.json')
outname.write_text(json.dumps(report,indent=1))
print('COMPLETED',len(report),flush=True)
