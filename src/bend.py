"""One-time guide comb for fine eyelashes. Blender only.
Lashes are editable curves. This projection is performed during construction,
never on opening the portrait. A single smooth fibre must clear every pose.
"""
from pathlib import Path
import sys, time, bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lashes_check import array, world, oculars, sample, Vector
import controls, poses

def rotation(p,q):
    # Rigid GN root transport measured directly in the evaluated data.
    X=p-p[:,:1]
    Y=q-q[:,:1]
    u,s,v=np.linalg.svd(X.transpose(0,2,1)@Y)
    fix=np.sign(np.linalg.det(u@v))
    u[:,:,2]*=fix[:,None]
    return u@v

def coordinates(o):
    co=world(o,array(o.data.attributes['position'].data,'vector'))
    return co.reshape(len(o.data.curves),-1,3)
def cache(studies,strands):
    shapes={}
    surfaces={}
    for preset in studies:
        override={}
        if isinstance(preset,tuple):
            key,override=preset
            val=str(len(surfaces))+'_' + key
        else:key=val=preset
        controls.set_pose(key,extra=override)
        graph=bpy.context.evaluated_depsgraph_get()
        for ob in strands:
            shapes[(ob.name,val)]=coordinates(ob.evaluated_get(graph))
        surfaces[val]=next(bvh for name,bvh in oculars(graph) if name.startswith('Ian'))
    return shapes,surfaces

def stiffness(k,samples):
    # The response to lifting one point minimises cost in displacement, shear,
    # and bending. Clamp the follicle. Interpolate tests on the actual spline.
    I=np.eye(k)
    D=np.diff(I,axis=0);F=np.diff(D,axis=0)
    energy=.023*I+.57*(D.T@D)+1.37*(F.T@F)
    energy[0,0]+=1.e7
    C=sample(I[None],samples)[0]
    influence=np.linalg.solve(energy,C.T)
    influence/=np.diag(C@influence)[None,:]
    return influence.T,C

def comb(studies=None,prune=False,verbose=False):
    start=time.time()
    strands=[ob for ob in bpy.data.objects if ob.type=='CURVES' and ob.name.startswith('Lash.')]
    if not strands:return
    if studies is None:
        studies=list(poses.poses)+[('rest',{'Blink.R':v,'Blink.L':v}) for v in (.28,.59,.84,.93)]
        studies+=[('rest',{'LidLift.R':1.,'LidLift.L':1.}),('rest',{'Squint.L':1.,'Squint.R':1.})]
        for a,b in [(24.,-16.),(-24.,-16.),(28.,15.),(-28.,15.)]:
            studies.append(('rest',{'LookX':a,'LookZ':b}))
    poses_co,faces=cache(studies,strands)
    print('Comb cache',len(faces),'surfaces;',round(time.time()-start,2),'s',flush=True)
    counts={}
    for ob in strands:
        p=coordinates(ob)
        count,k,_=p.shape
        lifts=np.zeros_like(p)
        sp=np.linspace(1.,k-1,2*(k-2)+1)
        response,coeff=stiffness(k,sp)
        restlength=np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)
        req=np.minimum(.114,.037+.14*np.clip(sp-1,0,1.))
        req*=np.clip(1.-.067*(sp-3),.63,1.)
        bundles=[]
        for label,tree in faces.items():
            evaluated=poses_co[ob.name,label]
            bundles.append((tree,coeff@evaluated,rotation(p,evaluated)))
        # Project the deepest sample per fibre, then re-evaluate all cached
        # configurations for the affected fibres. Normal correction is carried
        # back into the native groom before spreading it along the spline.
        active=np.arange(len(p))
        for step in range(40):
            if not len(active):break
            gap=np.zeros(len(p))
            grad=np.zeros((len(p),3))
            where=np.zeros(len(p),int)
            rad=3.9 if step<6 else 1.71
            fallback=.005
            for tree,posed,R in bundles:
                pts=posed[active]+coeff@(lifts[active]@R[active])
                query=tree.find_nearest
                for j,i in enumerate(active):
                    d0=gap[i]
                    index=-1
                    for a,pt in enumerate(pts[j]):
                        v=Vector(pt)
                        q,n,_,dist=query(v,rad)
                        if q is None:continue
                        delta=req[a]+(dist if (v-q).dot(n)<0. else -dist)
                        if delta>d0:
                            d0=delta
                            index=a
                            normal=n
                    if index>=0:
                        gap[i]=d0
                        grad[i]=R[i]@np.array(normal)
                        where[i]=index
            active=np.flatnonzero(gap>fallback)
            if not len(active):break
            d=np.minimum(.67,.007+gap[active]*1.06)
            lifts[active]+=d[:,None,None]*response[where[active],:,None]*grad[active,None,:]
            if verbose and step<5:print('  step',step,len(active),round(gap.max(),3))
        q=p+lifts
        arc=np.linalg.norm(np.diff(q,axis=1),axis=2).sum(1)
        # A rare inaccessible root is removed, not flattened, to avoid a
        # sharp fold at the tip. Keep the remaining attributes intact.
        bad=np.flatnonzero((gap>.028)|(arc>restlength*1.44)|(arc<restlength*.69))
        if len(bad):print('  rejected',len(bad),bad[:18],gap[bad][:6].round(2))
        M=np.asarray(ob.matrix_world.inverted())
        local=(q*.001@M[:3,:3].T+M[:3,3]).astype('float32')
        ob.data.attributes['position'].data.foreach_set('vector',local.ravel())
        if len(bad) and prune:ob.data.remove_curves(indices=bad.tolist())
        ob.data.update_tag()
        n=int((np.linalg.norm(lifts,axis=-1).max(axis=1)>.05).sum())
        counts[ob.name]=(n,len(bad),step)
    controls.set_pose('rest',extra={})
    print('Fitted lashes, adjusted / rejected / iterations',counts,round(time.time()-start,2),'s',flush=True)
    return counts
if __name__=='__main__':
    args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    sel=None if not args else args[1:] or None
    comb(sel,True,True)
    if args and args[0]!='-':
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(args[0]).resolve()),compress=True)
