"""Fast physical QA on a face and the deformed neighbourhoods of target poses."""
import sys,numpy as np
from pathlib import Path
from mathutils.bvhtree import BVHTree
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
def compare(V,Q,feat,delta,name,verbose=True,save=True):
    qlist=np.flatnonzero(np.any(np.any(abs(delta)>0,axis=1)[Q],axis=1))
    if not len(qlist):return 0,0
    F=Q[qlist]
    sel=np.zeros(len(V),bool)
    sel[F.ravel()]=True
    p=(V+delta)
    local=np.cumsum(sel)-1
    B=BVHTree.FromPolygons(p[sel].tolist(),local[F].tolist(),all_triangles=False)
    pairs=B.overlap(B)
    pairs=np.asarray(pairs,dtype=np.int32).reshape(-1,2)
    pairs=pairs[pairs[:,0]<pairs[:,1]]
    shared=(F[pairs[:,0]][:,:,None]==F[pairs[:,1]][:,None,:]).any(axis=(1,2))
    pairs=qlist[pairs[~shared]]
    q=p[F]
    n0=np.cross(q[:,3]-q[:,0],q[:,1]-q[:,0])
    n1=np.cross(q[:,1]-q[:,2],q[:,3]-q[:,2])
    n2=np.cross(q[:,0]-q[:,1],q[:,2]-q[:,1])
    n3=np.cross(q[:,2]-q[:,3],q[:,0]-q[:,3])
    fold=qlist[((n0*n1).sum(1)<0)|((n2*n3).sum(1)<0)]
    if len(pairs) or len(fold) or verbose:
        print('SURFACE',name,'fold',len(fold),'cross',len(pairs),flush=True)
        for label,k in [('cross',pairs.ravel()),('fold',fold)]:
            if not len(k):continue
            idx=Q[k,0]
            for f in np.unique(feat[idx,0]):
                j=idx[feat[idx,0]==f]
                print(label,f,len(j),'V0',V[j].min(0).round(2),V[j].max(0).round(2),
                        'K',feat[j,1].min().round(2),feat[j,1].max().round(2))
        if save and (len(pairs) or len(fold)):
            np.savez_compressed(root/'work'/('issues_'+name+'.npz'),pairs=pairs,fold=fold,delta=delta)
    return len(pairs),len(fold)
def load():
    m=dict(np.load(root/'work'/'face.npz'))
    bank=dict(np.load(root/'work'/'forms.npz'))
    return m,bank
def calculate(m,bank,pose):
    delta=np.zeros_like(m['verts'],dtype=float)
    for name,amount in pose.items():
        if abs(amount)>1.e-8 and name+'/i' in bank:
            delta[bank[name+'/i']]+=bank[name+'/v']*amount
    return delta
def main():
    m,bank=load()
    keys=[k.split('/')[0] for k in bank if k.endswith('/v')]
    V,Q,feat=m['verts'],m['quads'],m['feat']
    selection=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
    jobs={k:{k:1} for k in keys}
    for k in ('JawSlide','Nostril.R','Nostril.L'):
        jobs[k+'_minus']={k:-1}
    if (root/'src'/'poses.py').exists():
        from poses import poses,resolve
        for k,v in poses.items():
            jobs[k]=resolve(v)
    if '--all' in selection:
        from loads import exercises,hard_loads
        selection.remove('--all')
        for name,value in exercises().items():jobs['strain_'+name]=resolve(value)
        for i,p in enumerate(hard_loads()):jobs['strain_'+str(i)]=resolve(p)
    if '--pairs' in selection:
        from itertools import combinations
        from poses import channels
        selection.remove('--pairs')
        for a,b in combinations(poses,2):
            for f in (.25,.5,.75):
                mixed={n:(1.-f)*poses[a].get(n,0.)+f*poses[b].get(n,0.) for n in channels}
                jobs[f'mix_{a}_{b}_{int(f*100)}']=resolve(mixed)
    totals=np.zeros(2)
    tested=0
    for name,pose in jobs.items():
        if selection and not any(name.startswith(p) for p in selection):continue
        delta=calculate(m,bank,pose)
        totals+=compare(V,Q,feat,delta,name)
        if np.any(abs(delta)>0.):tested+=1
    print('TOTAL',totals,'active surfaces',tested)
    if np.any(totals):raise RuntimeError('Invalid surface')
if __name__=='__main__':
    main()
