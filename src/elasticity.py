"""Local strain reserve for a library of directly modelled muscle fields.

For each adverse load, transport the tangent frame to each risky triangle.
Its least supported in-plane direction supplies a linear half-space on the
underlying targets. A simultaneous projection in the dual fits the targets
with a positive, compact membrane kernel. No DCC plug-in or runtime solver.
"""
from anatomy import *
from stress import exercises,apply,score
from poses import poses,pose,resolve
from scipy.sparse import csr_matrix,diags,identity
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

def residuals(p,q,bound):
    # p and q: rest/loaded triangle (origin, first neighbour, second neighbour).
    u=p[:,1]-p[:,0]
    v=p[:,2]-p[:,0]
    ex=unit(u)
    ez=unit(np.cross(u,v))
    ey=np.cross(ez,ex)
    def dot(x,y):return np.einsum('ij,ij->i',x,y)
    # Rest tangent-space inverse, valid on nonorthogonal meshes.
    a=1./dot(u,ex)
    b=1./dot(v,ey)
    c=-dot(v,ex)*a*b
    du=q[:,1]-q[:,0];dv=q[:,2]-q[:,0]
    m=dot(du,ex)*a;n=dot(dv,ey)*b+dot(du,ey)*c
    off=.5*(dot(du,ey)*a+dot(dv,ex)*b+dot(du,ex)*c)
    angle=.5*np.arctan2(2.*off,n-m)
    i=cos(angle);j=-sin(angle)
    direction=ex*i[:,None]+ey*j[:,None]
    coeff=np.stack([-a*i-(b+c)*j,a*i+c*j,b*j],axis=1)
    L=m*i*i+n*j*j+2.*i*j*off
    R=bound-L
    return R,direction,coeff

from loads import hard_loads

def solve(m,A,bank,verbose=True):
    V=m['verts'].astype(float)
    f,k,t=m['feat'].T
    x,d,z=V.T
    # Lock the wet lip canal and tarsal edge. Preserve the independent jaw
    # and blink definitions as well as the identity of each side.
    orbit=(abs(f)==1)*ramp(k,2.9,5.7)
    lip=(abs(f)==2)*ramp(k,2.45,6.87)
    cheek=(f==0)*ramp(z,41.,25.)*ramp(z,-103.,-87.)*ramp(d,-37.,-17.)*ramp(abs(x),58.,46.)
    mask=orbit+lip+cheek
    subset=mask>.01
    q=m['quads']
    q=q[np.all(subset[q],axis=1)]
    loads=list(exercises().values())+hard_loads()+list(poses.values())
    spec={
        'CheekLift':1.,'Squint':.47,'Malar':1.3,'NoseScrunch':.33,
        'LidLift':.37,'BrowKnit':.75,'BrowLow':.87,'Knot':1.1,'Scowl':.84,
        'Zygoma':.92,'Smile':.86,'SmileArc':.84,'Stretch':.63,'Dimple':.69,
        'UpperLift':.81,'LowerDown':.62,'LipsPart':.44,'Frown':.71,'ChinRaise':.42,
        'Purse':.61,'Funnel':.51,'Round':.66,'Squeeze':.98,'Hollow':.52}
    labels=[k[:-2]for k in bank if k.endswith('/i') and k.split('.')[0].split('/')[0] in spec]
    weights=np.array([[resolve(c)[name]*spec[name.split('.')[0]] for name in labels] for c in loads])
    # Local covariance: two symmetric spreading passes and a smaller, firmer core.
    n=len(V)
    delta=np.zeros((n,len(labels),3),np.float32)
    idx=[]
    for j,name in enumerate(labels):
        ix=bank[name+'/i']
        sel=np.zeros(n)
        sel[ix]=np.linalg.norm(bank[name+'/v'],axis=1)
        sel=ramp(sel,.005,.15)*mask*spec[name.split('.')[0]]
        if name.endswith(('.L','.R')):
            sel*=ramp(x*(1 if name.endswith('.L') else -1),-6.,6.)
        idx.append(sel.astype('float32'))
    gain=np.stack(idx,axis=1)
    origin={key:val.copy() for key,val in bank.items()}
    fields=[resolve(p) for p in loads]
    for it in range(11):
        triangles=[];coeff=[];axes=[];rhs=[];pose_ids=[]
        worst=0
        for ii,config in enumerate(fields):
            P=apply(V,bank,config,True)
            s=score(P,q);worst=min(worst,float(s.min()))
            # Work only on high torsion or excessive area contraction.
            bad=s<(.49 if it==0 else .39)
            if not bad.any():continue
            q0=q[bad]
            tri=q0[:,[[0,1,3],[1,2,0],[2,3,1],[3,0,2]]].reshape(-1,3)
            R,ax,b=residuals(V[tri],P[tri],.345)
            keep=R>.009
            if not keep.any():continue
            triangles.append(tri[keep]);coeff.append(b[keep]);axes.append(ax[keep]);rhs.append(R[keep])
            pose_ids.extend([ii]*int(keep.sum()))
        if not triangles:
            if verbose:print('Tissue settled',it,round(worst,4))
            break
        tri=np.vstack(triangles);B=np.vstack(coeff);N=np.vstack(axes);target=np.concatenate(rhs)
        piv=np.unique(tri)
        local=np.searchsorted(piv,tri)
        w=weights[np.array(pose_ids)]
        # Dual matrix via a compact chart kernel and the shared key weights.
        # A short walk on the surrounding irregular grid is symmetric after
        # multiplication by its own transpose.
        start=identity(n,format='csr')[piv]
        H=.38*start+.62*start@A
        G=H
        for _ in range(4):
            G=.28*G+.72*G@A
        K=(G@G.T*.94+H@H.T*.06).tocsr()
        rad=np.sqrt(np.maximum(1.e-12,K.diagonal()))
        K=(diags(1/rad)@K@diags(1/rad)).tocsr()
        # Parallel columns only include weights capable of carrying the load.
        M=len(tri);C=len(labels)
        coeffs=B[:,:,None,None]*N[:,None,:,None]*w[:,None,None,:]
        coeffs*=gain[tri][:,:,None,:]/np.array([spec[name.split('.')[0]] for name in labels])[None,None,None,:]
        i,r,j,l=np.nonzero(np.abs(coeffs)>1.e-7)
        col=(local[i,r]*3+j)*C+l
        R=csr_matrix((coeffs[i,r,j,l],(i,col)),shape=(M,len(piv)*3*C))
        def dual_normals(y):
            f=(R.T@y).reshape(len(piv),-1)
            return K@f
        def dual(y):
            dy=R@dual_normals(y).ravel()+.081*y
            return .5*y.dot(dy)-target.dot(y),dy-target
        opt=minimize(dual,np.zeros(M),jac=True,method='L-BFGS-B',bounds=[(0.,None)]*M,
                     options=dict(maxiter=64,maxcor=9,ftol=2.e-8,gtol=1.e-5))
        # Scatter the solved corrections back past the active triangles.
        val=(R.T@opt.x).reshape(len(piv),-1)/rad[:,None]
        spread=(G.T@val)*.94
        fine=(H.T@val)*.06
        reach=np.flatnonzero(np.any(abs(spread)+abs(fine)>1.e-10,axis=1))
        relevant=np.zeros(n); relevant[reach]=1.
        for _ in range(5):relevant=np.maximum(relevant,(A@relevant>0).astype(float))
        active=np.flatnonzero((relevant>0)&subset)
        # Complete the diffusion with the adjoint at all affected points.
        T=identity(n,format='csr')[active]
        T=.38*T+.62*T@A
        W=T
        for _ in range(4):W=.28*W+.72*W@A
        normalizer=np.sqrt(.94*np.asarray(W.multiply(W).sum(1)).ravel()+.06*np.asarray(T.multiply(T).sum(1)).ravel())
        correction=(W@spread+T@fine)/normalizer[:,None]
        correction=correction.reshape(len(active),3,C).transpose(0,2,1)
        delta[active]+=correction*gain[active,:,None]*.94
        for j,name in enumerate(labels):
            ix=origin[name+'/i']
            bank[name+'/v']=origin[name+'/v']+delta[ix,j]
        if verbose:print('Load',it,M,'corners',len(piv),'sites',round(worst,3),'peak correction',round(float(abs(delta).max()),4),flush=True)
    return bank

if __name__=='__main__':
    from stress import atlas,report
    from sculpt import neighbours
    m,bank=atlas()
    with threadpool_limits(limits=1):
        solve(m,neighbours(m),bank)
        report(m,bank,{**{str(i):p for i,p in enumerate(hard_loads())},**exercises()},True)
        np.savez_compressed(WORK/'fit_forms.npz',**bank)
