"""Fastenings and hand finishing. Even small stitches are three-dimensional."""
import numpy as np
from numpy import sin,cos,pi
import wardrobe_shape as cut
import wardrobe_uv as chart
from wardrobe_shape import vec, unit, ga, smooth, blend

class Finishing:
    def __init__(self,shop):
        self.s=shop
        self.rng=np.random.default_rng(4501496)
        self.stitches={}

    def sew(self,path,norm,tone='Saddle thread',pitch=3.55,reach=.66,gauge=.116):
        # A stitch ducks into the material at either end. Irregular needles,
        # lengths and draw tension keep the lockstitch short of a perfect dash.
        rng=self.rng
        length=cut.dist(path)
        count=int((length[-1]-.62)/pitch)
        if count<=0:return
        along=(np.arange(count)+.5)*pitch+.5*(length[-1]-count*pitch)
        along+=rng.uniform(-.081,.081,count)*pitch
        span=rng.uniform(.91,1.05,count)*reach*pitch
        steps=np.asarray([-.5,-.417,-.285,.01,.312,.427,.5])
        u=along[:,None]+steps*span[:,None]
        u=np.clip(u,0.,length[-1])
        i=np.clip(np.searchsorted(length,u)-1,0,len(path)-2)
        t=(u-length[i])/np.maximum(1.e-6,length[i+1]-length[i])
        q=blend(path[i],path[i+1],t[...,None])
        n=unit(blend(norm[i],norm[i+1],t[...,None]))
        m=unit(np.cross(n,np.gradient(q,axis=1)))
        lift=np.array([-1.79,-.19,.51,.722,.46,-.17,-1.78])
        h=gauge*rng.uniform(.81,1.14,(count,1))*lift
        d=.054*rng.normal(size=(count,1))+.076*sin(steps*4.+rng.normal(size=(count,1)))
        p=q+n*h[...,None]+m*d[...,None]
        r=gauge*rng.uniform(.89,1.06,(count,1))*np.array([.62,.92,1.,1.,.99,.9,.62])
        self.stitches.setdefault(tone,[]).append((p,n,r))

    def finish(self):
        # Compact quads, including the ends inside the seam allowance.
        for tone,lines in self.stitches.items():
            p,n,r=[np.concatenate(a) for a in zip(*lines)]
            t=unit(np.gradient(p,axis=1))
            a=unit(np.cross(n,t))
            b=np.cross(t,a)
            k=np.arange(4)*pi*.5+pi*.25
            P=p[:,:,None]+r[:,:,None,None]*(a[:,:,None]*sin(k)[:,None]+b[:,:,None]*cos(k)[:,None])
            j=np.arange(np.prod(P.shape[:-1])).reshape(P.shape[:-1])
            z=np.concatenate((j,j[:,:,:1]),axis=2)
            f=np.stack((z[:,:-1,:-1],z[:,1:,:-1],z[:,1:,1:],z[:,:-1,1:]),axis=-1).reshape(-1,4)
            f=np.vstack((f,j[:,0],j[:,-1,::-1]))
            self.s.mesh('26  ·  '+tone,P,f,[tone],layout=chart.yarn(len(p),p.shape[1]))

    def section(self,name,p,profile,mats,closed=False):
        ids=np.asarray(profile,dtype=float)[:,2].astype(int)
        self.s.grid(name,p,mats,True,closed,not closed,
                    index=np.tile(ids,len(p) if closed else len(p)-1))
        return p

    def sweep(self,name,path,norm,profile,mats,closed=False):
        tangents=unit(cut.diff(path,0,closed))
        a=unit(np.cross(norm,tangents))
        b=np.cross(tangents,a)
        d,h,k=np.asarray(profile).T
        P=path[:,None]+a[:,None]*d[None,:,None]+b[:,None]*h[None,:,None]
        return self.section(name,P,profile,mats,closed)

    def cord(self,name,path,norm,gauge,tone,closed=False):
        q=cut.clock(10)
        self.sweep(name,path,norm,np.c_[gauge*sin(q),gauge*cos(q),np.zeros(len(q))],[tone],closed)

    def tunic(self):
        P=self.s.jacket
        N=cut.normal(P,True)
        def line(x,v):
            a=cut.angle_x(x,v)
            y=v*(len(P)-1)/15.
            t=(a/(2.*pi)+.5)*P.shape[1]
            return cut.sample(P,y,t,True),unit(cut.sample(N,y,t,True))
        dV,dU=np.gradient(P,axis=(0,1))
        stages=np.linspace(1.205,15.,348)
        placket=cut.placket(stages)
        _,normal=line(placket,stages)
        # Lapped fastening, a hint of oxblood leather at the cut edge.
        profile=[
           (-10.7,-1.6,0),(-10.4,-.1,0),(-9.6,.411,0),(-8.37,.55,0),
           (-7.42,.38,0),(-6.8,.62,0),(-4.26,1.01,0),(-2.87,.94,0),
           (-2.18,.62,1),(-1.72,.28,2),(-1.48,.69,2),(-1.02,1.21,2),
           (.17,1.41,2),(.71,1.32,2),(1.24,1.04,2),(1.6,.62,1),
           (1.93,.21,1),(2.08,.88,0),(2.49,1.21,0),(3.62,1.21,0),
           (5.4,.91,0),(6.29,.41,0),(6.62,-.22,1),(6.77,-1.6,1),
           (4.1,-1.67,1),(-3.,-1.65,1)]
        dx,h,_=np.asarray(profile).T
        loc,nrm=line(placket[:,None]+dx,stages[:,None])
        q=self.section('11  ·  Lapped front',loc+nrm*h[None,:,None],profile,['Cavalry twill','Pitch','Cordovan'])
        self.sew(q[:,4],normal,'Purl thread',3.361,.721,.122)
        self.sew(q[:,19],normal,'Purl thread',3.365,.668,.116)
        # Two sets of curved side darts turn into the armhole. They are cut
        # diagonally on the breast and return to the grain at the waist.
        for side,key in ((1,'L'),(-1,'R')):
            for j in range(2):
                offset=31.5*j
                p=np.array([(163.,6.4),(145.,7.),(112.,7.7),(84.,8.19),(71.,8.44),
                            (68.13,8.67),(66.83,9.42),(64.33,10.66),
                            (61.24,12.),(59.36,13.5),(61.16,15.)])
                p[:,0]+=offset*np.array([0.,.26,.74,.98,1.,1.,1.,1.,1.,1.,1.])
                p[1:7,1]+=.468*j
                p[:,1]+=side*.084*ga(p[:,1],8.,1.3)
                x,stage=cut.end_interp(p,np.linspace(0.,len(p)-1,265)).T
                x=cut.gauze(x[:,None],0.,6.59)[:,0]
                stage=cut.gauze(stage[:,None],0.,6.59)[:,0]
                pos,n=line(side*x,stage)
                pos=cut.gauze(pos[:,None],0.,2.43)[:,0]
                profile=[(-3.65,-.64,0),(-3.25,.03,0),(-2.01,.27,0),(-1.52,.21,0),
                         (-1.2,.16,1),(-.94,.36,1),(-.67,.64,1),(-.22,.8,1),
                         (.43,.79,1),(.86,.54,1),(1.11,.16,0),(1.43,.07,0),
                         (1.71,.37,0),(2.16,.413,0),(2.73,.13,0),(2.86,-.67,0)]
                # Follow the actual darts even where the shirt puckers sharply.
                # Invert the local two-dimensional cloth metric along the welt.
                u=(cut.angle_x(side*x,stage)/(2.*pi)+.5)*P.shape[1]
                v=stage*(len(P)-1)/15.
                a=cut.sample(dU,v,u,True)
                b=cut.sample(dV,v,u,True)
                lateral=unit(np.cross(n,np.gradient(pos,axis=0)))
                aa,bb,ab=cut.dot(a,a),cut.dot(b,b),cut.dot(a,b)
                la,lb=cut.dot(a,lateral),cut.dot(b,lateral)
                det=np.maximum(aa*bb-ab*ab,1.e-8)
                d,h,_=np.asarray(profile).T
                U=u[:,None]+cut.gauze(((la*bb-lb*ab)/det)[:,None],0.,2.85)*d
                V=v[:,None]+cut.gauze(((lb*aa-la*ab)/det)[:,None],0.,2.85)*d
                V=np.minimum(V,len(P)-1.-.0001)
                points=cut.sample(P,V,U,True)+unit(cut.sample(N,V,U,True))*h[None,:,None]
                press=pos[:,None]+lateral[:,None]*d[None,:,None]+n[:,None]*h[None,:,None]
                points=blend(points,press,smooth(x,103.,128.)[:,None,None])
                q=self.section('12  ·  Breast welt '+str(j+1)+'.'+key,points,profile,
                               ['Cavalry twill','Cordovan'])
                self.sew(q[:,3],n,'Purl thread',3.32,.61,.106)
        T=self.s.stand
        N=cut.normal(T,True)
        self.cord('13  ·  Rolled neck seam',T[16],N[16],.423,'Cordovan',True)
        path=blend(T[17],T[18],.542)
        self.sew(path,N[18],'Purl thread',3.27,.59,.116)
        self.cord('14  ·  Stand and fall',T[23],N[23],.53,'Pitch',True)


    def binding(self,name,P,face=False):
        # Work along geodesic strips, so a given width remains the same round
        # the turn of the collar and over both of the forward draped edges.
        width=cut.dist(P,1)
        profile=[
            (-.38,-.53,0),(-.34,.1,0),(-.11,.42,0),(.52,.63,0),
            (1.17,.69,0),(1.58,.59,0),(1.79,.35,1),(1.98,.24,1),
            (2.47,.32,1),(3.8,.42,1),(4.2,.32,1),(4.62,.4,1),
            (5.86,.49,1),(6.47,.343,1),(6.92,.205,0),(7.32,.35,0),
            (7.57,.52,0),(7.94,.54,0),(8.27,.34,0),(8.62,-.17,0),
            (8.7,-.64,1),(5.6,-.63,1),(2.4,-.61,1)]
        if face:
            profile=[(d*.793,h,f) for d,h,f in profile]
        d,h,k=np.asarray(profile).T
        row=np.arange(len(P))[:,None]
        t=np.asarray([np.interp(d,w,np.arange(len(w))) for w in width])
        src=cut.sample(P,row,t)
        nrm=unit(cut.sample(cut.gauze(cut.normal(P),.89,.96),row,t))
        # Slight cant of the turned edge covers the selvedge itself.
        src+=(d.clip(max=0.))[None,:,None]*unit(P[:,1]-P[:,0])[:,None]
        q=src+nrm*h[None,:,None]
        self.section(name,q,profile,['Braiding','Selvedge'])
        self.sew(q[:,10],nrm[:,10],'Saddle thread',3.41 if face else 3.78,.655,.131)
        if not face:
            self.sew(q[:,13],nrm[:,13],'Saddle thread',3.77,.64,.107)

    def mantle(self):
        Q=self.s.cloak
        Y=self.s.yoke
        start=round(4.53*(len(Q)-1)/14.)
        self.binding('15  ·  Bound selvedge.L',Q[start:])
        self.binding('15  ·  Bound selvedge.R',Q[start:][::-1,::-1])
        # The turn of the outer collar runs uninterrupted over the nape.
        self.binding('16  ·  Piped shoulder seam',Y[::-1].swapaxes(0,1),True)
        norm=cut.normal(Y)
        for edge,q in ((0,1),(-1,-2)):
            self.cord('17  ·  Scarf end.'+('L' if edge==0 else 'R'),Y[:,edge],norm[:,edge],.447,'Braiding')
            self.sew(Y[1:-5,edge+4*(q-edge)],norm[1:-5,q],'Saddle thread',3.36,.67,.12)

    @staticmethod
    def bed(x,t,h):
        # Black melton bridge. Positive h is measured outward toward the viewer.
        a=abs(x)
        rise=3.68*(x/56.)**2+1.09*sin(x*.033)
        bot=-190.17+rise+1.74*smooth(a,33.,61.)
        high=-158.65+rise*.69-1.94*(x/56.)**2-8.13*smooth(a,28.,58.)
        z=blend(bot,high,t)
        y=5.64+4.14*(x/50.)**2+1.28*ga(t,.07,.19)+2.21*ga(t,.92,.23)
        y+=23.14*smooth(a,31.,63.)
        y+=.37*sin(x*.171+t*3.21)+.244*sin(x*.373+t*7.8)-h
        return vec(x,y,z)

    def bridge(self):
        # The high collar and the cape fasten independently.
        x=np.linspace(-61.34,61.2,167)[:,None]
        profile=[
            (.014,-6.4,0),(-.014,-3.61,0),(-.022,-2.12,0),(-.018,-.85,0),
            (.001,-.29,0),(.028,-.08,0),(.051,0.,0),(.074,.019,0),(.093,-.28,0),
            (.112,-.1,0),(.155,0.,0),(.201,0.,0),(.26,0.,0),(.342,0.,0),
            (.443,0.,0),(.535,0.,0),(.62,0.,0),(.73,0.,0),(.828,0.,0),
            (.891,-.18,0),(.915,-.06,1),(.932,.04,1),(.953,.12,1),(.975,-.09,1),
            (.998,-.62,1),(1.006,-1.89,1),(.992,-3.28,1),(.952,-5.32,0),
            (.921,-8.48,0),(.763,-10.21,0),(.48,-12.36,0),(.23,-11.55,0),(.076,-9.17,0)]
        t,h,_=np.asarray(profile).T
        P=self.bed(x,t,h)
        self.section('18  ·  Throat band',P,profile,['Stand','Pitch'])
        n=cut.normal(P,True)
        self.sew(P[:,8],n[:,8],'Purl thread',3.13,.666,.117)
        self.sew(P[:,19],n[:,19],'Purl thread',3.36,.64,.113)
        self.cord('19  ·  Lower binding',P[:,5],n[:,5],.349,'Braiding')
        # Two blind leather anchor tabs nest between the wool and the metal.
        for side in (-1,1):
            a=(1.-(1.-np.linspace(0.,1.,104)[:,None])**1.64)
            x=(-7.11+side*(.597+a*35.54))
            round_end=np.sqrt(1.-.982*(np.maximum(0.,a-.78)/.22)**2)
            width=(.288-.016*ga(a,.004,.194)+.007*sin(7.*a))*round_end
            profile=[(-.992,-.745,0),(-1.,.217,0),(-.953,.86,0),(-.882,1.12,0),
                (-.797,.886,0),(-.72,1.08,0),(-.61,1.21,0),(-.31,1.27,0),
                (.02,1.27,0),(.31,1.29,0),(.59,1.18,0),(.73,1.08,0),
                (.81,.896,0),(.908,1.06,0),(.971,.79,0),(1.,.336,0),
                (.98,-.63,0),(.53,-.72,0),(-.37,-.74,0)]
            u,h,k=np.asarray(profile).T
            t=.506+width*u+.01*a
            h=h-.36*smooth(a,.915,1.)-.38*smooth(a,.08,0.)
            q=self.bed(x,t,h)
            if side<0:q=q[::-1]
            self.section('20  ·  Reinforced tab.'+('L' if side>0 else 'R'),q,profile,['Cordovan'])
            up=cut.normal(q,True)
            self.sew(q[2:-2,4],up[2:-2,4],'Saddle thread',2.56,.612,.116)
            self.sew(q[2:-2,12],up[2:-2,12],'Saddle thread',2.56,.612,.116)
        self.metal()


    @staticmethod
    def alloy(x,rel,h):
        # A planar, hand-filed bridge. The back is bedded into the two leather tongues.
        z=-176.17+1.02*sin(x*.033)+3.5*(x/56.)**2+rel
        return vec(x,5.59+.00173*x*x+23.14*smooth(abs(x),31.,63.)-h,z)

    def metal(self):
        palette=['Blueing','Old silver','Bright cut','Patinated']
        t=np.linspace(0.,1.,116)[:,None]
        # A recessed keeper is visible through the split between the catches.
        q=np.linspace(-11.02,-3.21,15)[:,None]
        section=[(-4.,-.22,0),(-4.06,1.25,0),(-3.83,1.62,0),(-3.41,1.71,0),
                 (3.41,1.71,0),(3.83,1.62,0),(4.06,1.25,0),(4.,-.22,0)]
        z,h,k=np.asarray(section).T
        self.section('21  ·  Keeper',self.alloy(q,z+2.3,h),section,palette)
        for s,label in ((-1,'R'),(1,'L')):
            x=-7.11+s*(.418+t*23.17)
            radius=4.72-.34*t-1.52*t*t-2.39*t**6
            radius-=.28*smooth(t,.019,0.)+.53*ga(t,.724,.212)
            centre=3.17-8.02*t+2.16*t*t
            section=[
                (-.985,.239,0),(-1.,1.51,0),(-1.,1.91,0),(-.974,2.17,2),
                (-.941,2.34,2),(-.866,2.49,1),(-.826,2.61,1),
                (-.698,2.67,3),(-.613,2.31,3),(-.552,2.28,0),
                (-.499,2.43,0),(-.446,2.63,1),(-.414,2.79,1),
                (.17,3.979,2),(.203,4.04,2),(.244,4.034,2),(.28,3.966,0),
                (.726,3.224,0),(.758,3.112,3),(.812,2.773,3),(.857,2.777,2),
                (.916,2.86,2),(.962,2.67,1),(.997,2.278,0),(1.,2.05,0),
                (1.,1.17,0),(.971,.339,3),(.19,.206,3),(-.51,.193,3)]
            u,h,k=np.asarray(section).T
            delta=centre+radius*u
            H=.489+(h-.489)*(1.-.46*t**3-.14*smooth(t,.031,0.)-.11*smooth(t,.947,1.))
            P=self.alloy(x,delta,H)
            if s<0:P=P[::-1]
            self.section('22  ·  Chased catch.'+label,P,section,palette)
            # Small turned rivet on a recessed washer, each hand set.
            x0=-7.11+s*29.23
            l=np.arange(40)*2.*pi/40.
            profile=[(.24,.371,3),(1.48,.41,3),(1.62,1.43,3),(1.63,1.91,1),
                     (1.53,2.04,2),(1.35,2.16,2),(1.17,2.13,1),
                     (1.06,1.79,3),(.91,1.73,3),(.836,2.2,1),(.74,2.44,1),
                     (.41,2.64,1),(.146,2.699,1)]
            R,H,k=np.asarray(profile).T
            X=x0+R[:,None]*cos(l)
            Z=2.47+R[:,None]*sin(l)
            # Positive X and positive Z span a plane facing the portrait.
            pin=self.alloy(X,Z,H[:,None])
            self.s.grid('23  ·  Rivet.'+label,pin[::-1],palette,True,caps=True,
                        index=np.repeat(k[-2::-1],len(l)))

    def make(self):
        self.tunic()
        self.mantle()
        self.bridge()
        self.finish()
