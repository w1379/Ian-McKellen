"""The sky unit. Join two synchronous perspective cameras with a moving cloud bank."""
from air import *
LENSES=[
    dict(solar=1.66,wet=.61,airScale=.39,seed=12,shadow=.948,silver=1.,eclipse=.972),
    dict(solar=1.47,wet=.265,airScale=.29,seed=12,shadow=.973,silver=1.,eclipse=1.),
    dict(solar=1.48,wet=.84,airScale=.435,seed=56,shadow=.954,silver=1.,eclipse=.998),
    dict(solar=1.39,wet=.46,airScale=.46,seed=12,shadow=.92,silver=1.,eclipse=.943),
    dict(solar=1.41,wet=.453,airScale=.247,seed=56,shadow=.977,silver=.85,eclipse=.995),
    dict(solar=1.23,wet=.65,airScale=.218,seed=56,shadow=.997,silver=.66,eclipse=.993),
    dict(solar=1.47,wet=.51,airScale=.51,seed=56,shadow=.864,silver=.96,eclipse=.903),
    dict(solar=1.76,wet=.795,airScale=.493,seed=12,shadow=.853,silver=.96,eclipse=.899),
    dict(solar=1.36,wet=.93,airScale=.226,seed=56,shadow=.962,silver=.79,eclipse=.884),
    dict(solar=1.49,wet=.93,airScale=.433,seed=56,shadow=.892,silver=.91,eclipse=.907,rag=.88,cirrus=.14,push=.354,warm=1.1),
    dict(solar=1.64,wet=.96,airScale=.457,seed=12,shadow=.919,silver=.89,eclipse=.923,rag=.966,cirrus=.166,push=.613,warm=1.107),
    dict(solar=1.72,wet=1.26,airScale=.486,seed=6,shadow=.909,silver=1.,eclipse=.873,rag=.878,cirrus=.277,push=.565,warm=1.136),
    dict(solar=1.49,wet=1.36,airScale=.385,seed=118,shadow=.901,silver=1.038,eclipse=.948,rag=.984,cirrus=.235,push=.559,warm=1.17),
    dict(solar=1.615,wet=1.08,airScale=.448,seed=41,shadow=.948,silver=1.,eclipse=.91,rag=.946,cirrus=.276,push=.71,warm=1.34),
    dict(solar=1.543,wet=1.213,airScale=.409,seed=118,shadow=.917,silver=1.023,eclipse=.929,rag=.891,cirrus=.166,push=.571,warm=1.173),
]
def render(a):
    d=F/'work'/'screen'/a.name;d.mkdir(exist_ok=True,parents=True)
    src=F/'work'/'screen'/a.space
    w=Weather(dict(directPlate=1,cloudstep=1./a.steps),preview=not a.full)
    tra={t[0]:t for t in json.loads((O/('trajectory_'+(a.move or a.space)+'.json')).read_text('utf8'))}
    ext='.exr' if a.linear else '.jpg' if a.jpeg else '.png'
    for i in a.frames or range(a.span[0],a.span[1]+1,a.span[2]):
        if a.skip and all((d/((('b%02d_'%j) if len(a.lenses)>1 else '')+('f%04d'%i)+ext)).is_file() for j in a.lenses):continue
        w.town(a.city,i)
        w.guest(src/('f%04d.exr'%i))
        assert w.source[1].size==w.size,'Camera sensor mismatch'
        w.set(span=1.29,sight=axes(*tra[i][5:7]))
        for j in a.lenses:
            w.set(rag=0.,push=0.,cirrus=0.,warm=1.)
            w.set(**LENSES[j])
            start=time.monotonic()
            x=w.expose()
            assert np.isfinite(x).all()
            dest=d/((('b%02d_'%j) if len(a.lenses)>1 else '')+('f%04d'%i)+ext)
            if a.linear:writeexr(dest,x)
            else:cv.imwrite(str(dest),bytes_(transform(x))[...,::-1],[1,96] if a.jpeg else [16,2])
            log('INC',i,j,round(time.monotonic()-start,3),x.shape)
    w.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='Ash01')
    p.add_argument('--space',default='Sea01')
    p.add_argument('--city',default='Air01')
    p.add_argument('--move',default='')
    p.add_argument('--frames',type=int,nargs='*')
    p.add_argument('--span',type=int,nargs=3,default=[841,1089,1])
    p.add_argument('--lenses',type=int,nargs='+',default=[0])
    p.add_argument('--steps',type=int,default=92)
    for k in ['linear','skip','full','jpeg']:p.add_argument('--'+k,action='store_true')
    render(p.parse_args())
