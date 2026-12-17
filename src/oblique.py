"""Oblique relief corrections. All signals are scalar observations on vertices
of our own topology. No camera passes into the final evaluation graph.
"""
from anatomy import *
from sculpt import neighbours,relax
from scipy.sparse import coo_matrix,diags,identity
from scipy.sparse.linalg import cg
from threadpoolctl import threadpool_limits
from relight import derivative

def observations():
    with np.load(Path(__file__).with_name('oblique.npz')) as o:
        return o['i'],o['uv10']/10.,o['gate']/255.,o['signal']/18000.
def plane(m,A):
    ids,coords,conf,signals=observations()
    block=A[ids][:,ids].tocsr()
    block=block+diags(1-block.sum(axis=1).A1)
    P=m['verts'][ids].astype(float)
    N=unit(relax(normals(m)[ids],block,.48,2))
    R=relax(np.c_[P,N],block,.73,56)
    under=unit(R[:,3:])
    dh=((P-R[:,:3])*under).sum(1)
    fine=((P-relax(P,block,.72,6))*under).sum(1)
    basis=np.c_[N-under,dh,fine]
    return ids,coords,conf,signals,block,P,N,basis
def estimate(m):
    ids,coords,conf,signals,B,P,N,basis=plane(m,neighbours(m))
    x,d,z=P.T
    for label,sel in (('face',x<0),('temple',(z>-7)&(x<-33)),('lid',(z<-5)&(z>-22)&(x<-16)),
        ('nose',(z<0)&(z>-41)&(x>-18)),('jugal',(z<-23)&(z>-66)&(x<-22))):
        keep=sel&(conf>.66)
        F=basis[keep];y=signals[keep,0]
        w=np.ones(len(F))
        for it in range(7):
            coeff=np.linalg.lstsq(F*w[:,None],y*w,rcond=None)[0]
            error=y-F@coeff
            w=(.074**2+error**2)**(-.32)
        print(label,len(F),coeff.round(3),np.corrcoef(y,F@coeff)[0,1].round(4))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        estimate(np.load(WORK/'face.npz'))


def tracery(coords,confidence):
    # Oriented banks in measured local coordinates. Separate the sharp bed
    # from its rounded upper or lateral bank; leave glabellar skin mobile.
    from sculpt import Brush
    class Trace(Brush):
        def __init__(self):
            self.guard=confidence
            self.stream=np.zeros(len(coords))
            self.noise=np.random.default_rng(75248).uniform(0,2*pi,350)
            self.i=0
    T=Trace()
    X,Y=coords.T/6.10523
    def crease(path,w,h,direction=1,off=0.):
        p=np.array(path)/6.10523
        lip=w*direction*1.78
        T.bank(X,Y,1,p,[-.36*h,-.94*h,-h,-.71*h,-.27*h],w,off=off,irreg=.077,sharp=.21)
        T.bank(X,Y,1,p,[.06*h,.32*h,.55*h,.62*h,.28*h],w*1.47,off=lip+off,irreg=.059)
        T.bank(X,Y,1,p,[.07*h,.21*h,.14*h,.08*h],w*1.34,off=off-lip*.84,irreg=.083)
    # Short radii over the preseptal fat and corresponding tarsal crease.
    crease([(228,259),(249,229),(283,201),(315,186),(348,179),(364,181),(388,205)],.57,.66,-1)
    crease([(240,228),(241,195),(260,161),(271,157),(272,128),(263,101)],.69,.64,-1)
    crease([(222,212),(226,172),(250,130),(251,94)],.71,.86,1)
    crease([(281,202),(287,181),(281,155),(287,121),(295,104)],.46,.59,-1)
    crease([(327,196),(317,177),(309,167),(306,141),(311,117)],.68,.61,1)
    crease([(352,192),(335,161),(334,145),(323,130),(325,114)],.61,.62,-1)
    crease([(365,181),(351,152),(347,120),(330,96)],.51,.41,-1)
    crease([(386,180),(377,141),(388,119),(392,82)],.71,.69,1)
    crease([(421,176),(408,137),(412,102),(397,81)],.56,.78,-1)
    # Under-eye pleats connect across the bag. The lower lip of one valley
    # rises again to become the leading edge of the next.
    crease([(231,265),(274,277),(318,275),(350,264),(374,254),(390,242)],.62,.51,-1)
    crease([(219,273),(235,295),(260,309),(294,311),(336,294),(369,286),(391,268)],.56,.62,-1)
    crease([(262,280),(284,293),(307,297),(336,291),(365,276),(403,256)],.37,.49,1)
    crease([(389,242),(404,245),(405,258),(398,267),(373,291),(347,301)],.53,.59,-1)
    crease([(206,383),(232,357),(251,343),(276,333),(309,326),(344,313),(376,293),(402,274),(424,270)],.67,1.06,-1)
    crease([(192,370),(211,351),(245,335),(266,333),(287,330)],.43,.53,1)
    crease([(221,324),(235,309),(253,307),(274,317),(300,315)],.39,.42,1)
    crease([(237,351),(254,356),(286,360),(320,366),(351,365),(373,358),(403,339)],.56,.71,-1)
    crease([(307,375),(351,365),(373,351),(393,332),(411,307),(416,290)],.68,.76,-1)
    crease([(351,350),(379,329),(393,310),(426,292)],.48,.38,1)
    crease([(396,276),(405,293),(414,307),(418,327)],.47,.43,1)
    crease([(267,388),(306,370),(335,366),(365,374)],.58,.36,-1)
    # The oblique nasojugal line leads toward two vertical furrows. They
    # separate the soft malar pad from the much thinner temporal tissue.
    crease([(194,385),(209,368),(219,357),(230,374),(233,404),(228,430),(226,452),(217,476)],.87,.96,-1)
    crease([(218,371),(224,395),(218,423),(210,457),(217,498),(209,553)],.55,.72,1)
    crease([(256,374),(242,405),(240,437),(230,457),(238,511),(241,558)],.56,.77,1)
    crease([(271,392),(260,420),(263,460),(258,484),(274,513)],.41,.49,-1)
    crease([(273,408),(274,430),(282,452),(281,478)],.39,.38,1)
    crease([(344,349),(380,336),(400,310),(427,305),(444,311)],.53,.58,-1)
    # Alar arch and the upside-down hook across the top of the ala.
    crease([(426,480),(437,443),(448,396),(461,364),(476,350),(500,343),(516,355)],.84,.64,1)
    crease([(445,471),(439,452),(449,430),(455,392),(471,368)],.62,.67,1)
    crease([(474,379),(486,363),(496,356),(507,354),(523,367),(530,399)],.57,.54,1)
    crease([(449,473),(462,484),(477,489),(498,487),(518,473)],.61,.75,-1)
    crease([(488,393),(497,411),(494,430),(492,446)],.57,.39,-1)
    crease([(508,384),(518,409),(517,435)],.43,.36,1)
    # Flow of the cheek into the nasolabial fold, lateral to the commissure.
    crease([(455,391),(438,437),(421,493),(400,541),(382,584),(370,624),(375,662),(388,696)],.78,.64,-1)
    crease([(406,530),(392,565),(373,598),(346,623),(314,656),(295,685),(283,714)],.56,.77,-1)
    crease([(399,566),(385,594),(355,619),(338,657),(329,702),(313,751)],.67,.93,-1)
    crease([(382,612),(367,648),(368,678),(381,710),(392,759),(408,774)],.79,.78,-1)
    crease([(342,627),(312,644),(292,682),(282,722),(278,749)],.68,.71,-1)
    crease([(377,698),(389,738),(382,777),(371,805),(353,844)],.82,.96,1)
    crease([(382,711),(410,740),(422,770),(437,789),(449,811)],.72,.75,-1)
    crease([(467,786),(501,787),(528,779),(557,767),(583,748)],.79,.47,-1)
    crease([(492,742),(525,755),(569,744),(596,724)],.49,.48,1)
    return T.stream

def solve(B,P,N,basis,signals,conf):
    # Use only local bands, under a material-specific upper bound. The
    # low-correlation slopes are deliberately downweighted in the solve.
    x,d,z=P.T
    master=unit(relax(N,B,.71,21))
    light=np.array([.491,.148,.121])
    projected=(N*light).sum(1)
    high=np.tanh((.59*signals[:,0]+.41*signals[:,1])/.253)*.253
    J=derivative(P,N,B)
    I=identity(len(P),format='csr')
    Q=I-B
    D=-sum(a*g for a,g in zip(light,J))+.46*(I-(I-.74*Q)**3)
    W=diags(.284+.56*conf)
    lhs=.168**2*I+.62**2*(Q.T@Q)+D.T@W@D
    rhs=D.T@(W@high)
    for gj in J:lhs+=.214**2*(gj.T@gj)
    solution,info=cg(lhs.tocsr(),rhs,M=diags(1./lhs.diagonal()),rtol=.0018,maxiter=73)
    assert info==0
    h=.35*np.tanh(solution/.35)
    return (h-.71*relax(h,B,.77,30))*conf

def adjust(m,A,strength=1.):
    with threadpool_limits(limits=1):
        ids,co,confidence,signal,B,V,N,basis=plane(m,A)
        x,d,z=V.T
        f,k,t=m['feat'][ids].T
        hue=solve(B,V,N,basis,signal,confidence)
        h=tracery(co,confidence)*confidence
        # Avoid doubling a furrow where the front view already placed it.
        travel=unit(relax(N,B,.76,28))
        curve=(N*(N-B@N)).sum(axis=1)
        guard=1.-.8*ramp(relax(curve,B,.69,4),.016,.064)
        guard*=np.where(abs(f)==1,ramp(k,3.48,6.23),np.where(abs(f)==2,ramp(k,4.1,8.3),1.))
        guard*=.96-.51*bell(-x,z,14,-40,9.4,7.43)-.33*bell(-x,z,31,-15,9.8,7.2)
        projected=(.87*np.tanh(h/.99)+.73*hue)*guard*strength
        delta=np.zeros_like(m['verts'])
        delta[ids]=travel*projected[:,None]
        delta=relax(delta,A,.39,2)
        m['verts']+=delta
        m['blink']-=delta*(np.where(abs(m['feat'][:,0])==1,ramp(m['feat'][:,1],12,4),0)*.71)[:,None]
        print('Oblique',len(ids),'vertices, pressure range (mm)',np.percentile(projected,[0,2,98,100]).round(4))
