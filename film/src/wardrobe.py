"""Bespoke static costume. Use the head's rest frame as the working origin.
install() builds one independent hierarchy and returns its root object.
"""
import bpy
import numpy as np
from numpy import cos,sin,pi
import wardrobe_shape as cut
import wardrobe_loom as loom
import wardrobe_uv as chart

# Set False before construction to obtain the clean, pressed version.
WORN=True

def _index(P,loop,around):
    j=np.arange(P.shape[0]*P.shape[1],dtype=int).reshape(P.shape[:2])
    i=j if not around else np.vstack((j,j[:1]))
    if loop:
        i=np.hstack((i,i[:,:1]))
    return np.stack((i[:-1,:-1],i[1:,:-1],i[1:,1:],i[:-1,1:]),axis=-1).reshape(-1,4)

def _flat(a,w=3):
    return np.asarray(a).reshape(-1,w)

def _branch(parent,name):
    c=bpy.data.collections.new(name)
    parent.children.link(c)
    return c

def _boundary(P):
    j=np.arange(P.shape[0]*P.shape[1],dtype=int).reshape(P.shape[:2])
    return np.r_[j[:,0],j[-1,1:],j[-2::-1,-1],j[0,-2:0:-1]]

class _Shop:
    def __init__(self,parent,fuzz,damp=False):
        self.c=_branch(parent,'06  |  Wardrobe')
        self.root=bpy.data.objects.new('Dress   /   Move',None)
        self.root.empty_display_type='PLAIN_AXES'
        self.root.empty_display_size=.025
        self.c.objects.link(self.root)
        self.root['Note']='The complete costume in the local, unposed portrait frame. Static geometry.'
        self.worn=WORN
        self.mats=loom.swatches(damp,self.worn)
        self.damp=damp
        self.pile=fuzz

    def mount(self,name,data):
        o=bpy.data.objects.new(name,data)
        self.dst.objects.link(o)
        o.parent=self.root
        return o

    def mesh(self,name,p,f,materials,index=None,uv=None,caps=(),layout=None):
        points=_flat(p)
        faces=_flat(f,4).astype(np.int32)
        mesh=bpy.data.meshes.new(name)
        obj=self.mount(name,mesh)
        for mat in materials:
            mesh.materials.append(self.mats[mat])
        flat=faces.ravel()
        starts=np.arange(0,len(flat),4,dtype=np.int32)
        if len(caps):
            cap_loops=np.asarray(caps,dtype=np.int32)
            step=cap_loops.shape[1]
            offsets=len(flat)+np.arange(len(caps),dtype=np.int32)*step
            starts=np.concatenate((starts,offsets))
            flat=np.concatenate((flat,cap_loops.ravel()))
        mesh.vertices.add(len(points))
        mesh.vertices.foreach_set('co',np.ascontiguousarray(points*.001,dtype=np.float32).ravel())
        mesh.loops.add(len(flat))
        mesh.loops.foreach_set('vertex_index',flat)
        mesh.polygons.add(len(starts))
        mesh.polygons.foreach_set('loop_start',starts)
        mesh.polygons.foreach_set('use_smooth',np.arange(len(starts))<len(faces))
        if index is not None:
            m=np.zeros(len(starts),dtype=np.int32)
            m[:len(faces)]=np.asarray(index).ravel()
            if len(caps)==2:
                m[-2],m[-1]=m[0],m[len(faces)-1]
            mesh.polygons.foreach_set('material_index',m)
        mesh.update()
        if uv is not None:
            panel=np.asarray(uv,dtype=np.float32).reshape((-1,2))
            rest=mesh.attributes.new(loom.REST,'FLOAT_VECTOR','POINT')
            rest.data.foreach_set('vector',np.ascontiguousarray(points*.001,dtype=np.float32).ravel())
            attr=mesh.attributes.new(loom.FIELD,'FLOAT_VECTOR','POINT')
            attr.data.foreach_set('vector',np.c_[panel,np.zeros(len(panel),np.float32)].ravel())
        if layout is not None:
            chart.place(mesh,layout)
        return obj

    def grid(self,name,p,mats,loop=False,around=False,caps=False,index=None,uv=None):
        f=_index(p,loop,around)
        lids=()
        if caps:
            ids=np.arange(p.shape[1],dtype=int)
            lids=(ids,ids[::-1]+(len(p)-1)*len(ids))
        if uv is None:
            uv=cut.pattern(p)
        return self.mesh(name,p,f,mats,index=index,uv=uv,caps=lids,layout=chart.grid(p,loop,around,caps))

    def double(self,name,p,mats,depth,arc):
        # Sandwich a satin lining behind the face fabric. Five curved turns
        # along the border follow the original perimeter, including corners.
        norm=cut.unit(cut.gauze(cut.normal(p),3.16,4.60 if name.startswith('04') else 2.34))
        uv=cut.lay_flat(p,arc)
        edge=_boundary(p)
        path=_flat(p)[edge]
        up=_flat(norm)[edge]
        out=cut.unit(np.cross(cut.diff(path,0,True),up))
        inside=p-depth*norm
        mid=path-.5*depth*up
        theta=np.linspace(0.,pi,7)[1:-1,None,None]
        roll=mid[None]+.5*depth*(cos(theta)*up+sin(theta)*out)
        panel=_flat(p)
        count=len(panel)
        idx0=_index(p,False,False)
        idx1=idx0[:,::-1]+count
        edge_ids=np.arange(roll.shape[0]*len(edge)).reshape(-1,len(edge))+2*count
        rows=np.vstack((edge,edge_ids,edge+count))
        band=_index(rows[:,:,None],True,False)
        pieces=[panel,_flat(inside),_flat(roll)]
        f=np.vstack((idx0,idx1,rows.ravel()[band]))
        tex=_flat(uv,2)
        line=tex[edge]
        tan=cut.unit(cut.diff(line,0,True))
        cross=np.c_[-tan[:,1],tan[:,0]]
        edge_tex=line[None]+theta*depth*.5*cross[None]
        index=np.repeat([0,1,2],[len(idx0),len(idx1),len(band)])
        layout=chart.facing(tex,idx0,path,len(rows))
        return self.mesh(name,np.vstack(pieces),f,mats,index,np.vstack((tex,tex,_flat(edge_tex,2))),layout=layout)

    def foundation(self):
        self.dst=_branch(self.c,'A  |  Cut and fit')
        self.jacket=cut.jacket()
        self.stand=cut.collar()
        metric=cut.pattern(self.jacket)
        cloth_uv=.442*metric+.558*cut.lay_flat(self.jacket,.36,5)
        self.grid('01  ·  Double dart tunic',self.jacket,['Gabardine'],True,caps=True,uv=cloth_uv)
        for side,key in ((-1,'R'),(1,'L')):
            p=cut.sleeve(side)
            self.grid('02  ·  Bias sleeve.'+key,p,['Cavalry twill'],True,caps=True)
        k=np.zeros((len(self.stand)-1,self.stand.shape[1]),dtype=int)
        k[:6]=1;k[-4:]=1;k[8:13]=2
        self.grid('03  ·  Melton stand',self.stand,['Stand','Pocket','Braiding'],True,caps=True,index=k)

    def mantle(self):
        self.dst=_branch(self.c,'B  |  Mantle and facing')
        self.cloak=cut.mantle()
        self.yoke=cut.yoke(self.cloak)
        if self.worn:
            import wardrobe_age
            self.yoke=wardrobe_age.finish_roll(self.yoke)
        self.double('04  ·  Mantle',self.cloak,['Mulberry','Damson lining','Selvedge'],3.29,1.28)
        self.double('05  ·  Raised facing',self.yoke,['Yoke','Mulberry','Selvedge'],3.02,1.89)

    def make(self):
        self.foundation()
        self.mantle()
        self.dst=_branch(self.c,'C  |  Welt, clasp and stitch')
        import wardrobe_trim
        wardrobe_trim.Finishing(self).make()
        if self.worn:
            import wardrobe_age
            wardrobe_age.handling(self)
        if self.damp:
            import wardrobe_weather
            self.dst=_branch(self.c,'E  |  After rain')
            wardrobe_weather.install(self)
        if self.pile:
            import wardrobe_pile
            self.dst=_branch(self.c,'D  |  Raised nap')
            wardrobe_pile.install(self)
        return self.root

def install(parent=None, *, fuzz=True, damp=False):
    """Return the root of a new costume; leave lights, cameras and the head alone."""
    return _Shop(parent or bpy.context.scene.collection,fuzz,damp).make()
