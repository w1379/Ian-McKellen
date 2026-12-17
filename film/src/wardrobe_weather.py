"""Optional static rain residue for the bridge costume. No particles or caches."""
import bpy
import numpy as np
from numpy import pi,sin,cos
from wardrobe_shape import smooth,unit,dot
from wardrobe_loom import RAIN
import wardrobe_uv as chart

def _water():
    m=bpy.data.materials.new('Dress  |  Rainwater')
    m.use_nodes=True
    p=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    p.inputs['Base Color'].default_value=(.959,.986,.996,1.)
    p.inputs['Roughness'].default_value=.078
    p.inputs['Transmission Weight'].default_value=1.
    p.inputs['IOR'].default_value=1.333
    m.diffuse_color=(.33,.362,.421,1.)
    m.roughness=.078
    return m

def read(items,key,n=3,dtype=np.float32):
    a=np.empty(n*len(items),dtype=dtype)
    items.foreach_get(key,a)
    return a.reshape((-1,n))

def _expose(obj,number,rng):
    mesh=obj.data
    v=read(mesh.vertices,'co')*1000.
    normal=read(mesh.vertices,'normal')
    x,y,z=v.T
    radial=np.hypot(x/104.,(y-94.)/118.)
    reach=smooth(z,-382.,-164.)*smooth(radial,.77,1.25)
    soak=smooth(normal[:,2],-.36,.94)*reach
    # The lower parts of the mantle and the suit are sheltered.
    if obj.name[:2] in ('01','02','03','11','12','13','14','18','19'):
        soak*=.181
    wet=mesh.attributes.new(RAIN,'FLOAT','POINT')
    wet.data.foreach_set('value',np.ascontiguousarray(soak,np.float32))
    if not number:return None
    f=read(mesh.loop_triangles,'vertices',3,np.int32)
    corners=v[f]
    orientation=np.cross(corners[:,1]-corners[:,0],corners[:,2]-corners[:,0])
    area=np.linalg.norm(orientation,axis=-1)
    up=unit(orientation)
    name=obj.name[:2]
    if name in ('04','05'):
        cloth=read(mesh.loop_triangles,'material_index',1,np.int32)[:,0]==0
        weight=soak[f].mean(1)**1.59*cloth
    else:
        weight=smooth(up[:,2],-.04,.97)**1.7
    prob=area*weight*smooth(up[:,2],-.29,.57)
    if prob.sum()<1.e-9:return None
    pick=rng.choice(len(prob),size=number,p=prob/prob.sum())
    a,b=rng.uniform(0.,1.,(2,number))
    t=np.sqrt(b)
    w=np.stack((1.-t,(1.-a)*t,a*t),axis=-1)
    centre=np.sum(corners[pick]*w[...,None],axis=1)
    r=np.clip(np.exp(rng.normal(-1.583,.458,number)),.107,.554)
    if name in ('20','22','23'):r*=.726
    return centre,up[pick],r

def _beads(shop,root,n,r,rng):
    # A spherical cap with a little lateral draw along the grain.
    k=len(root)
    axis=np.broadcast_to((0.,0.,-1.),n.shape)+rng.normal(0.,.224,n.shape)
    down=unit(axis-dot(n,axis)[:,None]*n)
    a=unit(np.cross(n,down))
    b=np.cross(down,a)
    turns=np.arange(10)*2.*pi/10.
    width=np.array([.683,.924,1.,.913,.688,.382,.103])
    rise=np.array([-.224,-.058,.164,.475,.78,.971,1.046])
    wick=rng.uniform(.83,1.41,(k,1,1))
    height=rng.uniform(.611,1.21,(k,1,1))
    tangent=down[:,None]*wick*cos(turns)[:,None]+a[:,None]*sin(turns)[:,None]
    # down cross a points out. The ring winds counterclockwise from above.
    P=root[:,None,None]+r[:,None,None,None]*(tangent[:,None]*width[None,:,None,None]+
                  b[:,None,None]*height[:,None]*rise[None,:,None,None])
    j=np.arange(np.prod(P.shape[:-1]),dtype=np.int32).reshape(P.shape[:-1])
    z=np.concatenate((j,j[:,:,:1]),axis=2)
    f=np.stack((z[:,:-1,:-1],z[:,:-1,1:],z[:,1:,1:],z[:,1:,:-1]),axis=-1).reshape(-1,4)
    ends=np.vstack((j[:,0,::-1],j[:,-1]))
    m=int(np.ceil(np.sqrt(k)))
    tile=np.stack(np.meshgrid(np.arange(m),np.arange(m)),axis=-1).reshape(-1,2)[:k]
    strand=chart._rectangle(np.linspace(.031,.969,11),np.linspace(.29,.954,7))
    strand=strand.reshape(-1,4,2)[:,[0,3,2,1]].reshape(-1,2)
    cap=np.c_[cos(turns),sin(turns)]*.113
    layout=np.vstack([(tile[:,None]+t).reshape(-1,2)
                      for t in (strand,cap+(.281,.146),cap+(.684,.146))])/m
    shop.mats['Water']=_water()
    shop.mesh('40  ·  Rain beads',P,f,['Water'],caps=ends,layout=layout)

def install(shop):
    rng=np.random.default_rng(6758036)
    # Retained droplets are far sparser than the darkened patches of cloth.
    counts={'04':471,'05':266,'15':19,'16':32,'20':4,'22':3}
    parts=[]
    for o in shop.root.children:
        if o.type!='MESH':continue
        piece=_expose(o,counts.get(o.name[:2],0),rng)
        if piece is not None:parts.append(piece)
    root,n,r=[np.concatenate(x) for x in zip(*parts)]
    d=np.linalg.norm(root[:,None]-root[None],axis=-1)
    near=np.tril(d<1.64*(r[:,None]+r[None]),-1)
    keep=~np.any(near,axis=1)
    _beads(shop,root[keep],n[keep],r[keep],rng)
