"""Conventional, editable UV islands independent of the woven millimetre field."""
import numpy as np
from numpy import pi,sin,cos

def _rectangle(u,v):
    p=np.stack(np.broadcast_arrays(u[None],v[:,None]),axis=-1)
    return np.stack((p[:-1,:-1],p[1:,:-1],p[1:,1:],p[:-1,1:]),axis=2).reshape(-1,2)

def grid(p,loop,around,caps):
    m,n=p.shape[:2]
    # Cut the rear seam. Leave the two ends of a closed sweep in separate
    # round islands even when the cap is a narrow, folded strip in 3-D.
    q=np.hstack((p,p[:,:1])) if loop else p
    u=np.r_[0.,np.mean(np.linalg.norm(np.diff(q,axis=1),axis=-1),axis=0).cumsum()]
    q=np.vstack((p,p[:1])) if around else p
    v=np.r_[0.,np.mean(np.linalg.norm(np.diff(q,axis=0),axis=-1),axis=1).cumsum()]
    if caps:
        radius=min(.118,max(.021,.146*u[-1]/v[-1]))
        low=.034+2.*radius
    else:
        low=.01
    a,b=u/u[-1],v/v[-1]
    # Keep very long, narrow welt patterns usable at moderate texture resolutions.
    w=np.clip(.97*u[-1]/v[-1],.136,.97)
    h=np.clip(.97*v[-1]/u[-1],.138,.988-low)
    tex=_rectangle(.5+w*(a-.5),.988-h*b)
    if not caps:
        return tex
    phase=np.arange(n)*2.*pi/n
    ring=radius*np.c_[cos(phase),sin(phase)]
    return np.vstack((tex,ring+(.33,radius+.012),ring+(.67,radius+.012)))

def facing(tex,faces,perimeter,rounds):
    # Two flat patterns, one for each side. A narrow strip runs around the turn.
    p=tex-tex.min(axis=0)
    w,h=p.max(axis=0)
    scale=min(.97/w,.453/h)
    outside=p[faces].reshape(-1,2)*(scale,-scale)+(.014,.494)
    inside=p[faces[:,::-1]].reshape(-1,2)*scale+(.014,.519)
    edge=np.vstack((perimeter,perimeter[:1]))
    width=np.r_[0.,np.linalg.norm(np.diff(edge,axis=0),axis=-1).cumsum()]
    roll=_rectangle(.01+.98*width/width[-1],np.linspace(.028,.009,rounds))
    return np.vstack((outside,inside,roll))

def yarn(count,steps):
    # Each lockstitch has its own small chart with two square end islands.
    m=int(np.ceil(np.sqrt(count)))
    origins=np.stack(np.meshgrid(np.arange(m),np.arange(m)),axis=-1).reshape(-1,2)[:count]
    strand=_rectangle(np.linspace(.024,.976,5),np.linspace(.976,.272,steps))
    face=.19*np.array([(0.,0.),(1.,0.),(1.,1.),(0.,1.)])
    return np.vstack([(origins[:,None]+piece).reshape(-1,2)
                      for piece in (strand,face+(.072,.037),face+(.69,.037))])/m

def place(mesh,uv):
    uv=np.ascontiguousarray(uv,dtype=np.float32)
    if len(uv)!=len(mesh.loops):
        raise ValueError('Unexpected corner count on '+mesh.name)
    layer=mesh.uv_layers.new(name='Dress pattern')
    layer.uv.foreach_set('vector',uv.ravel())
    # Mark the actual separation on the mesh, including the back seam of welts.
    ids=np.arange(len(mesh.loops),dtype=np.int32)
    v=np.empty_like(ids)
    e=np.empty_like(ids)
    start=np.empty(len(mesh.polygons),np.int32)
    mesh.loops.foreach_get('vertex_index',v)
    mesh.loops.foreach_get('edge_index',e)
    mesh.polygons.foreach_get('loop_start',start)
    end=ids+1
    end[np.r_[start[1:],len(ids)]-1]=start
    order=v<v[end]
    prev=np.empty(len(mesh.edges),np.int32)
    prev[e]=ids
    mate=prev[e]
    seam=np.zeros(len(mesh.edges),bool)
    for k in (np.where(order,ids,end),np.where(order,end,ids)):
        differs=(uv[k]!=uv[k[mate]]).any(axis=1)
        seam[e[differs]]=True
    mesh.edges.foreach_set('use_seam',seam)
    mesh.update()
