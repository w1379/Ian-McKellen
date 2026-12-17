"""Sitter-specific orientation of the palpebral margins and overlying fold.
Offsets are local to the cartilage arc and are unloaded during closure.
"""
from anatomy import *
from sculpt import relax

def apply(m,A):
    P=m['verts']
    f,k,t=m['feat'].T
    x,d,z=P.T
    side=np.sign(x);left=x>0.
    top=f==1;low=f==-1
    eyelid=abs(f)==1
    mobile=ramp(k,-5.97,-1.96)*ramp(k,12.3,6.2)
    track=eyelid*ramp(t,18.71,21.73)*ramp(t,44.6,41.39)
    # The upper contour peaks medially and falls early at the temple.
    # In the three-quarter view the temporal portion is seen in profile.
    lip=ga(t,24.08,2.77)
    pupil=ga(t,31.38,4.83)
    turn=ga(t,39.41,4.14)
    shoulder=ga(t,35.14,3.7)
    root=ga(t,21.47,1.92)
    outside=ga(t,43.28,2.38)
    changeR=-.24*lip+.21*pupil-1.06*turn-.63*shoulder-.58*root+.21*ga(t,27.1,2.71)
    changeL=-.28*lip+.37*pupil-.52*turn-.045*shoulder-.19*root+.61*ga(t,27.,3.23)
    contour=np.where(left,changeL,changeR)
    dz=top*mobile*track*contour
    lid=ga(k,1.28,1.69)
    roof=ga(k,3.61,.88)
    puff=ga(k,4.91,1.29)
    band=ga(k,6.52,1.37)
    above=ga(k,8.29,1.22)
    # A single overhang runs from medial fat to its hidden temporal end.
    # The old leading edge at the canthus was disproportionately sharp.
    loose=ramp(k,1.96,3.55)*ramp(k,10.97,7.33)*top
    dz+=loose*track*(.52*root+.26*lip+.21*turn)
    dz+=loose*track*(.34*ga(t,25.8,2.41)-.29*ga(t,28.5,1.78)-.37*ga(t,32.,5.68))
    dz+=roof*top*track*(.26*root+.22*lip-.29*turn)
    dd=top*track*(-.19*lid+.37*puff-.17*band)
    dd+=loose*track*(-1.31*root-.78*lip+.56*turn+.49*shoulder)
    dd+=top*roof*track*(-.76*lip+.42*turn+.28*shoulder)
    dd+=top*track*(-.41*ga(k,2.36,.49)+.13*above)
    dd+=loose*(.21*sin(t*.89+side)+.16*sin(1.69*t-1.21)+.13*cos(t*2.22+k*.64))
    dx=side*(loose*track*(-.58*lip-.53*root+.47*turn)+.14*top*track*lid)
    # The apparent radius over the outside corner increases as it descends.
    corner=top*ramp(t,37.21,42.58)*ramp(t,44.98,43.18)
    dx+=side*corner*ga(k,4.39,1.86)*.51
    dd+=corner*(.68*puff+.76*band-.33*above)
    dz-=corner*(.53*band+.33*puff)
    # A shallow roll along the lower lid breaks at two places, tapering
    # before it reaches the lacrimal lake. Keep a continuous reflective edge.
    flat=low*track
    dd+=flat*(-.46*ga(k,1.24,.76)+.18*ga(k,2.31,.76)+.46*ga(k,3.31,1.12))
    dd+=flat*ga(k,2.34,1.17)*(.24*lip-.27*ga(t,30.23,2.41)+.39*ga(t,37.61,1.97))
    dd+=flat*(.33*ga(k,4.94,1.79)-.47*ga(k,5.87,.74))*ga(t,32.26,7.94)
    dz+=flat*mobile*(.24*pupil-.35*lip-.16*root-.17*turn+.26*shoulder)
    dz+=flat*(.15*ga(k,1.42,.69)-.29*ga(k,3.77,1.68)*ga(t,33.57,5.41))
    # Keep a continuous separation from the sphere as the lid rotates.
    sensor=eyelid*ramp(k,-5.4,-2.12)*ramp(k,4.28,1.84)*ramp(abs(t-32.),11.49,7.87)
    old=globe(np.hypot(abs(x)-32.,z+.28*side))
    new=globe(np.hypot(abs(x+dx)-32.,z+dz+.28*side))
    dd+=sensor*clip(new-old,-.44,.57)
    move=relax(v3(dx,dd,dz),A,.54,3)
    m['verts']=P+move
    m['blink']-=move


def drape(m,A):
    P=m['verts'].copy()
    f,k,t=m['feat'].T
    x,d,z=P.T
    side=np.sign(x);left=x>0.
    top=f==1;low=f==-1
    track=(abs(f)==1)
    # The epicanthal end rounds into the upper lid, the outer turn flows
    # into the first temporal crease. Smooth along the rim, not across it.
    delta=np.zeros_like(P)
    for s in (-1,1):
        ids=np.flatnonzero(track&(x*s>0))
        R=ids.reshape(len(np.unique(k[ids])),-1)
        assert np.max(abs(k[R]-k[R[:,0],None]))<.001
        medium=gaussian_filter1d(P[R],5.2,axis=1,mode='wrap')
        long=gaussian_filter1d(P[R],9.53,axis=1,mode='wrap')
        region=ramp(k,-4.43,-.18)*ramp(k,9.96,5.24)
        middle=ramp(t,19.,24.)*ramp(t,44.9,40.1)
        light=(.66+.16*low)*region
        band=ramp(k,.26,1.7)*ramp(k,10.13,5.66)
        heavy=band*clip(ga(t,22.66,4.38)+.41*ga(t,40.81,4.73)+.26*ga(t,26.7,8.81),0.,.94)
        offset=medium*light[R,None]+(1.-light[R,None])*P[R]
        retain=1.-ramp(k,1.41,4.41)*(.52+.18*ga(t,33.,7.22))*ramp(t,19.48,23.94)*ramp(t,44.41,42.1)
        delta[R]=(mix(offset,long,heavy[R,None])-P[R])*retain[R,None]
    inner=ga(t,20.,2.49)
    medial=ga(t,23.71,3.56)
    flank=ramp(t,18.32,21.6)*ramp(t,44.87,40.97)
    out=ga(t,43.94,2.77)
    rim=track*ramp(k,-4.76,-1.81)*ramp(k,9.67,4.48)
    shelf=ga(k,3.11,1.34)
    cover=ga(k,4.57,1.42)
    highlight=ga(k,5.9,1.61)
    mid=ga(t,31.24,5.74)
    band=ga(t,37.36,4.97)
    # Narrow the exposed triangular medial angle. Thicken the small lower
    # edge of the fat pad at the transition from tarsus to preseptal skin.
    dx=side*rim*(.46*inner+.21*medial-.43*out)
    dz=rim*(.34*out+.13*inner)+low*flank*(.29*ga(t,40.41,3.11)-.21*ga(t,36.01,3.21))*ramp(k,-2.74,-.34)*ramp(k,7.1,4.2)
    dz+=top*flank*shelf*(-.69*ga(t,25.43,2.85)-.22*ga(t,35.66,4.52))
    dz+=top*flank*ga(k,2.77,1.99)*(.39*ga(t,21.81,2.96)+.16*ga(t,32.1,5.47))
    dz+=top*rim*(.28*ga(t,21.28,2.43)-.32*ga(t,25.73,2.27))*(1.-ramp(k,.46,2.31))
    dd=-.48*track*ga(k,3.06,1.28)*inner
    dd+=.79*track*ga(k,5.78,1.54)*ga(t,18.94,2.36)
    dd+=top*flank*(cover*(.71*medial+.72*mid+.66*band)+.28*shelf*medial)
    dd+=.82*low*ga(t,42.26,1.98)*ga(k,2.34,1.66)
    # The skin at the ends does not project sharply into space.
    cheek=ga(t,44.28,2.06)
    dd+=track*ga(k,4.98,1.74)*cheek*.49
    dd-=top*ga(k,3.86,1.24)*ga(t,42.3,3.73)*.48
    pack=relax(v3(dx,dd,dz),A,.67,4)
    packet=pack+delta
    mask=track*ramp(k,.33,2.19)*ramp(k,10.39,6.91)*clip(ga(t,19.4,3.56)+.83*ga(t,43.4,3.74),0.,1.)
    Q=P+packet
    packet+=mask[:,None]*(relax(Q,A,.71,9)-Q)
    move=relax(packet,A,.46,2)
    m['verts']=P+move
    m['blink']-=move


def tissue(m,A):
    """Small directional pleats on the outer eyelid plate.
    Most are pinched at one end and release under the eyebrow.
    """
    P=m['verts']
    f,k,t=m['feat'].T
    x,d,z=P.T
    N=unit(relax(normals(m),A,.63,5))
    imprint=np.zeros(len(P))
    rng=np.random.default_rng(998471)
    for side in (-1,1):
        def etch(zone,pts,width,depth,bank=.88):
            ids=np.flatnonzero((x*side>0)&(f==zone)&(k>1.21)&(k<15.34))
            a,b=t[ids],k[ids]
            coords=np.array(pts)
            steps=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(coords,axis=0),axis=1))]
            rng_s=np.linspace(0,steps[-1],max(12,int(steps[-1]*10)))
            curve=CubicSpline(steps,coords,bc_type='natural')
            pos=curve(rng_s)
            ok=(a>pos[:,0].min()-width*5)&(a<pos[:,0].max()+width*5)&(b>pos[:,1].min()-width*5)&(b<pos[:,1].max()+width*5)
            ids=ids[ok]
            if not len(ids):return
            from scipy.spatial import cKDTree
            q=np.c_[t[ids],k[ids]]
            dist,j=cKDTree(pos).query(q)
            dx=unit(curve(rng_s[j],1))
            diff=q-pos[j]
            delta=(diff[:,0]*dx[:,1]-diff[:,1]*dx[:,0])
            u=rng_s[j]/steps[-1]
            phi=rng.uniform(.0,6.28)
            delta+=.066*sin(u*steps[-1]*2.31+phi)+.041*sin(1.62*u*steps[-1]+phi)
            strength=depth*ramp(u,0.,.21)*ramp(u,1.,.67)
            strength*=.86+.13*sin(1.47*rng_s[j]+phi)+.091*sin(3.1*rng_s[j])
            r=delta/width
            pressure=-ga(r,0.,1.)+.48*ga(r,1.75*bank,1.63)+.17*ga(r,-1.78*bank,1.46)
            imprint[ids]+=pressure*strength
        # Anterior hood is interrupted by the diagonal slips of the inner corner.
        traces=[
          ([(19.07,3.19),(19.9,4.67),(20.22,6.14),(19.29,8.68)],.38,.39,-1.),
          ([(20.3,3.4),(21.3,4.68),(21.1,5.81),(20.79,7.41),(21.27,8.92)],.45,.36,1.),
          ([(22.2,3.76),(22.,5.14),(22.2,6.26),(21.41,8.73)],.34,.43,-1.),
          ([(23.3,3.72),(22.93,4.46),(22.26,5.3),(22.58,6.61)],.35,.37,-1.),
          ([(25.37,3.28),(25.87,4.64),(25.39,5.89),(25.04,7.61)],.47,.43,1.),
          ([(27.19,3.7),(27.07,4.68),(27.29,5.49),(27.49,7.93)],.34,.24,-1.),
          ([(28.72,3.37),(28.14,4.89),(28.59,5.68),(29.24,7.23)],.48,.28,-1.),
          ([(30.41,3.18),(30.37,4.2),(30.14,5.3),(30.56,7.2)],.34,.25,1.),
          ([(33.11,3.57),(32.82,4.69),(33.31,5.71),(33.22,7.38)],.46,.36,-1.),
          ([(35.83,3.27),(35.41,4.37),(35.46,5.34),(36.2,6.71)],.35,.29,1.),
          ([(37.71,3.39),(38.23,4.64),(39.81,6.04),(39.74,7.56)],.45,.41,1.),
          ([(40.12,3.22),(40.43,4.64),(40.38,6.27),(41.11,8.41)],.49,.48,-1.),
          ([(42.06,3.61),(41.97,5.07),(42.47,5.89),(42.91,7.16)],.36,.39,-1.)]
        if side>0:
            traces[4]=([(24.12,3.42),(23.36,4.76),(23.31,5.98),(23.61,7.71)],.45,.41,-1.)
            traces[6]=([(29.1,3.11),(29.11,4.52),(29.67,6.28),(28.66,7.78)],.46,.39,-1.)
            traces[10]=([(38.72,3.38),(38.26,4.73),(38.27,5.23),(38.63,6.64),(39.37,7.29)],.53,.42,1.)
        for points,w,h,bank in traces:
            points=np.array(points)+rng.normal(size=(len(points),2))*[.18,.13]
            etch(1,points,w,h,bank)
        # Banks above and below the leading edge of the main fold.
        etch(1,[(21.23,4.1),(23.69,3.63),(26.41,3.95),(28.3,3.72),(30.4,3.54)],.29,.18)
        etch(1,[(29.18,4.1),(32.19,3.66),(34.9,3.28),(37.18,3.68),(39.78,3.92)],.32,.23,-1.)
        etch(1,[(20.3,8.14),(24.36,7.57),(26.,7.72),(29.31,7.06),(34.13,6.7)],.48,.47,1.)
        etch(1,[(31.74,7.09),(35.8,6.32),(37.03,6.11),(40.31,5.62),(42.31,4.81)],.43,.52,1.)
        etch(1,[(37.49,8.48),(40.2,7.61),(41.8,7.95),(43.61,7.62)],.48,.54,-1.)
        # Small lower lid undulations with slips around the temporal corner.
        for i,(a,b,c,d0,e) in enumerate([(21.14,3.81,30.,4.11,.38),(24.03,4.86,38.43,3.41,.49),
                       (30.73,3.,41.5,4.71,.32),(34.74,5.67,43.89,4.11,.49),
                       (21.,6.13,34.,6.61,.56),(26.42,7.,41.8,6.57,.48),
                       (21.44,8.96,31.62,9.89,.61),(33.81,9.46,41.86,7.16,.43)]):
            q=np.linspace(0.,1.,7)
            p=np.c_[a+q*(c-a),b+q*(d0-b)+.37*sin(q*6.8+side*.69+i)+rng.normal(.0,.136,7)]
            etch(-1,p,.39+e*.11,e,(-1.)**i)
    imprint*=ramp(k,2.26,3.67)*ramp(k,15.47,12.74)
    pressure=.58*np.tanh(imprint/.58)
    move=relax(N*pressure[:,None],A,.39,1)
    m['verts']=P+move
    m['blink']-=move*ramp(k,11.46,4.31)[:,None]
