"""Marked lacquer. Generate a polar atlas in the millimetre frame of the carapace.
R lifts the lacquer, G controls polish on the varnish, B is the tide left by
evaporating droplets. There is no image input. One common chart crosses the
cheek, inlay and edge strips and survives changes of camera and pose.
"""
import numpy as np
from math import sin,cos,radians
RANGE=272.
ORIGIN=np.array([0.,84.,-3.])
def ll(x):
    a=x-ORIGIN
    r=np.linalg.norm(a[...,:2],axis=-1)
    angle=np.arctan2(r,a[...,2])
    return .5+a[...,:2]*(100./(2.*RANGE)*angle/np.maximum(r,.00001))[...,None]
def unit(x):
    return x/np.linalg.norm(x)
def make(size=4096,offset=0):
    plate=np.zeros((size,size,4),np.uint8)
    plate[:,:,1]=128;plate[:,:,3]=255
    S=size/(2.*RANGE)
    def field(pos,breadth,height,angle,strength,family,id):
        rng=np.random.default_rng(118351*id+4511+offset)
        U=rng.uniform
        origin=np.array(pos)
        n=unit((origin-ORIGIN)*np.array([1.,.771,.75]))
        u=unit(np.cross([0.,0.,1.],n));v=unit(np.cross(n,u))
        a=radians(angle)
        base=np.stack((cos(a)*u+sin(a)*v,-sin(a)*u+cos(a)*v))
        o=ll(origin)*size
        j=(ll(origin[None]+.25*base)-ll(origin[None]-.25*base))*size*2.
        corners=(np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])*[breadth,height])@j
        col,row=np.floor(np.maximum(0,o+corners.min(0))).astype(int)
        end,high=np.ceil(np.minimum(size,o+corners.max(0))).astype(int)
        if end<=col or high<=row:return
        i,jj=np.meshgrid(np.arange(col,end),np.arange(row,high))
        x,y=np.moveaxis(((np.stack([i,jj],-1)+.5-o)@np.linalg.inv(j)).astype('f'),-1,0)
        tile=plate[row:high,col:end,:3]
        def cloud(scale):
            a=(x+breadth)/scale+5.;b=(y+height)/scale+5.
            a-=np.min(a);b-=np.min(b)
            i=a.astype('i');j=b.astype('i')
            f=a-i;f=f*f*(3.-2.*f)
            g=b-j;g=g*g*(3.-2.*g)
            p=rng.standard_normal((int(b.max())+3,int(a.max())+3),dtype='f')
            return ((1.-f)*(p[j,i]*(1.-g)+p[j+1,i]*g)+f*(p[j,i+1]*(1.-g)+p[j+1,i+1]*g)).astype('f')
        coarse=cloud(2.57)
        pores=cloud(.273)
        dust=rng.standard_normal(x.shape,dtype='f')
        scratch=np.zeros_like(x);matt=np.zeros_like(x);deposit=np.zeros_like(x)
        clip=lambda q:np.clip(q,0.,1.)
        box=clip(4.-4.*((x/breadth)**2+(y/height)**2))
        finger=np.exp(-1.63*((x/breadth)**2+(y/height)**2))
        # Burnish and the outside of the grip are visible at grazing incidence.
        if family in ['thumb','smear','chafe']:
            bend=y+.34*height*(x/breadth)**2+.163*coarse+.039*pores
            pattern=np.sin(2.*np.pi*(bend/.475+.133*np.sin(.59*x)))
            mottle=.62+.16*coarse+.14*pores+.071*dust
            flatten=clip(mottle+.128*pattern)
            halo=clip(mottle-.11*pattern)*np.exp(-.50*((abs(bend)-.673*height)/(.147*height))**2)
            matt+=(-.844*flatten+.265*halo)*finger
        # Coarse and fine strokes overlap; the pale edge ends before the cut.
        if family in ['chafe','skate','chip','drag','smear']:
            cnt={'chafe':8,'skate':3,'drag':5,'chip':2,'smear':2}[family]
            for k in range(cnt):
                d=U(-.086,.09)
                centre=U(-.36,.29)*breadth
                line=U(-.57,.47)*height
                fuel=U(.38,1.)*(1. if k==0 else .6)
                start=(x-centre)/(U(.18,.79)*breadth)
                flatten=clip(1.-start*start)
                distance=y-line-x*d+.051*pores+.14*coarse+x*x*U(-.012,.012)
                width=U(.038,.195) if family!='smear' else U(.036,.084)
                skip=clip(.77+.37*pores+.42*coarse+.21*dust)
                tip=clip((width*(.67+.45*flatten)-np.abs(distance))*S+.578)
                scrape=tip*flatten*skip*fuel
                scratch=np.maximum(scratch,scrape*(.18 if family=='smear'else 1.))
                matt+=scrape+.175*fuel*flatten*np.exp(-(distance/.586)**2)*skip
                deposit+=.31*fuel*flatten*clip(1.-np.abs(distance+width*1.2)/.161)*skip
                if k<2 and family in ['skate','chafe','drag']:
                    for _ in range(3):
                        z=distance+U(-1.,1.)+.051*pores+x*U(-.054,.054)
                        matt+=.285*fuel*flatten*clip(1.-abs(z)/.153)*skip
        # Starved paint and the dark underlip of an older wound.
        if family in ['chip','chafe','skate','drag']:
            for k in range({'chip':14,'chafe':13,'skate':4,'drag':3}[family]):
                x0=U(-.68,.73)*breadth
                y0=U(-.43,.43)*height+U(-.04,.04)*x0
                r=U(.09,.484)*(.89 if k else 1.82)
                dx=(x-x0)/(r*U(.45,1.39));dy=(y-y0)/(r*U(.33,.864))
                radius=abs(dx)**1.56+abs(dy)**1.68+.565*pores+.292*dust
                broken=clip(1.-radius)
                scratch=np.maximum(scratch,broken*U(.41,.94))
                deposit+=clip(1.-abs(radius-1.092)*1.91)*.514
        if family in ['drop','chafe']:
            for _ in range(11):
                radius=U(.33,1.81)
                d=np.hypot((x-U(-.68,.68)*breadth)*U(.8,1.36),y-U(-.66,.66)*height)
                r=d+.032*pores+.082*coarse+.016*dust
                tide=clip(1.-abs(r-radius)/U(.105,.32))*clip(.71+.28*coarse+.34*pores)
                deposit+=U(.29,.66)*tide
                matt+=.36*tide-.18*clip((radius-r)/.317)
        mul=box*strength
        tile[:,:,0]=np.maximum(tile[:,:,0],np.rint(255.*clip(scratch*mul)))
        tile[:,:,1]=np.clip(tile[:,:,1].astype(float)+np.rint(matt*mul*117.),0,255)
        tile[:,:,2]=np.maximum(tile[:,:,2],np.rint(255.*clip(deposit*mul)))
    # Wear was designed along the temple sweep, where a hand would lever the
    # helmet forward, and where a wool collar brushes the back rim.
    groups=[
        ((71.,19.,-39.),17.,9.,-38.,.95,'thumb'),
        ((79.,40.,-32.),24.,10.,-52.,.93,'smear'),
        ((82.,56.,-25.),26.,8.,-57.,.905,'thumb'),
        ((85.,77.,-7.),24.,9.,-65.,.72,'smear'),
        ((85.,87.,32.),15.,7.6,21.,.804,'skate'),
        ((75.,33.,22.),16.,7.7,-48.,.74,'drag'),
        ((80.,48.,14.),17.,11.,-45.,.68,'drop'),
        ((79.,43.,-54.),14.,5.6,38.,.693,'chafe'),
        ((69.,16.,-83.),17.,3.4,16.,1.07,'chafe'),
        ((55.,2.,-96.),8.,2.6,51.,.826,'chip'),
        ((82.,94.,-74.),18.,4.8,8.,.84,'drag'),
        ((58.,2.,-32.),12.,4.1,75.,.93,'chafe'),
        ((-74.,27.,-41.),21.,9.,37.,.968,'smear'),
        ((-80.,50.,-30.),19.,10.,51.,.93,'thumb'),
        ((-83.,72.,-19.),21.,9.,75.,.74,'smear'),
        ((-67.,13.,-74.),16.,5.,-17.,1.03,'chafe'),
        ((-57.,0.,-27.),8.,3.7,-74.,.956,'chip'),
        ((-81.,51.,4.),19.,5.,44.,.815,'skate'),
        ((-84.,84.,12.),14.,8.,35.,.628,'drop'),
        ((-86.,92.,-70.),17.,4.,-12.,.798,'chafe'),
        ((-79.,54.,49.),24.,7.,12.,.61,'drag'),
        ((-41.,-11.,49.),13.,4.,-19.,.74,'chip'),
        ((63.,8.,43.),15.,4.,5.,.96,'skate'),
        ((-8.,-23.,22.),19.,4.,-10.,.837,'drag'),
        ((21.,-21.,33.),15.,4.,12.,.588,'drop'),
        ((-27.,-2.,72.),14.,6.,-11.,.826,'drag'),
        ((33.,9.,78.),17.,9.,-17.,.768,'drop'),
        ((78.,54.,64.),16.,4.,-15.,.831,'drag'),
        ((-63.,154.,-49.),18.,8.,22.,.94,'chafe'),
        ((39.,182.,-58.),23.,8.,24.,.803,'skate')]
    for j,item in enumerate(groups):field(*item,j)
    return plate
