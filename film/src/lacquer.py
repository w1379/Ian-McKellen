"""Weather on the user's q03 helmet. A second removable finish over the
existing workshop layers. Operates in object space, before any actor motion."""
import bpy
import numpy as np
import patina,varnish
from mathutils.bvhtree import BVHTree
from mathutils import Vector
LABEL='Street   |   Rain, hand polish and nicks'
ANGLE='Carapace   |   equidistant'
class Tools:
    def __init__(self,name,ports,parameters):
        self.nt=t=bpy.data.node_groups.new(name,'ShaderNodeTree')
        self.ports=ports
        for k,typ in ports.items():
            for way in ['INPUT','OUTPUT']:
                t.interface.new_socket(name=k,in_out=way,socket_type='NodeSocket'+typ)
        for k,v in parameters.items():
            s=t.interface.new_socket(name=k,in_out='INPUT',socket_type='NodeSocketFloat')
            s.default_value=v;s.min_value=0.;s.max_value=2.
        self.orig=self.node('NodeGroupInput','At the workbench',2100).outputs
        self.out=self.node('NodeGroupOutput','To stock',136).inputs
    def node(self,name,title,y):
        n=self.nt.nodes.new(name)
        n.label=n.name=title
        n.location.y=y
        return n
    def assign(self,s,q):
        if isinstance(q,bpy.types.NodeSocket):self.nt.links.new(q,s)
        else:s.default_value=q
    def calc(self,mode,label,y,x,z,w=None,clip=False):
        n=self.node('ShaderNodeMath',label,y)
        n.operation=mode;n.use_clamp=clip
        for j,v in enumerate((x,z,w)):
            if v is not None:self.assign(n.inputs[j],v)
        return n.outputs[0]
    def mul(self,title,y,x,b):return self.calc('MULTIPLY',title,y,x,b)
    def linear(self,title,y,x,b,c,clip=False):return self.calc('MULTIPLY_ADD',title,y,x,b,c,clip)
    def mix(self,title,y,f,a,b,mode='MIX'):
        n=self.node('ShaderNodeMixRGB',title,y);n.blend_type=mode
        for j,v in enumerate((f,a,b)):self.assign(n.inputs[j],v)
        return n.outputs[0]
    def bump(self,title,y,h,normal,microns,gain):
        n=self.node('ShaderNodeBump',title,y)
        for k,v in [('Distance',microns*1.e-6),('Strength',gain),('Normal',normal),('Height',h)]:
            self.assign(n.inputs[k],v)
        return n.outputs[0]
    def separate(self,title,y,v):
        n=self.node('ShaderNodeSeparateXYZ',title,y)
        self.assign(n.inputs[0],v)
        return n.outputs
    def end(self,results):
        for k in self.ports:self.assign(self.out[k],results.get(k,self.orig[k]))
        patina._arrange(self.nt,self.out[0].node)
        return self.nt
    @staticmethod
    def install(m,group,ports,params):
        t=m.node_tree
        surface=next(n for n in t.nodes if n.type=='BSDF_PRINCIPLED')
        n=t.nodes.new('ShaderNodeGroup')
        n.name=n.label=group.name
        n.node_tree=group
        n.use_custom_color=True;n.color=(.149,.26,.32);n.width=257.
        n.location=(surface.location.x-54.,surface.location.y)
        for a in t.nodes:
            if a.type in ('BSDF_PRINCIPLED','OUTPUT_MATERIAL'):a.location.x+=307.
        for port in ports:
            dst=surface.inputs[port]
            if dst.is_linked:t.links.new(dst.links[0].from_socket,n.inputs[port])
            else:n.inputs[port].default_value=dst.default_value
            t.links.new(n.outputs[port],dst)
        for k,v in params.items():n.inputs[k].default_value=v
        return n
def make_image():
    u=varnish.make()
    I=bpy.data.images.new('Waverley   /   Weather history',width=u.shape[1],height=u.shape[0],alpha=False,is_data=True)
    I.colorspace_settings.name='Non-Color'
    I.pixels.foreach_set((u.ravel().astype('f')/255.))
    I.use_fake_user=True;I.update();I.pack()
    return I
def wet_finish():
    g=Tools(LABEL,patina._PORTS,{'Nicks':.83,'Polish':.76,'Weather':.716})
    o=g.orig
    polar=g.node('ShaderNodeAttribute','All plates share one chart',1721);polar.attribute_name=ANGLE
    tx=g.node('ShaderNodeTexImage','The original lacquer',1740)
    tx.image=make_image();tx.extension='CLIP';tx.interpolation='Linear'
    g.assign(tx.inputs[0],polar.outputs['Vector'])
    cut,burn,water=g.separate('Raw cut   /   polished   /   deposits',1640,tx.outputs[0])
    nicks=g.mul('Thin spots',1800,cut,o['Nicks'])
    residue=g.mul('Dried water',1460,water,o['Weather'])
    smear=g.linear('Oil beside handling',1360,burn,2.,-1.0039215686)
    polish=g.mul('Restored clear coat',1180,smear,o['Polish'])
    damp=g.linear('Water and oil',975,residue,.61,polish)
    abraded=g.linear('Interrupted ground',2247,nicks,.876,0.,True)
    base=g.mix('Revealed primer',2189,abraded,o['Base Color'],(.262,.223,.177,1.))
    oxide=g.linear('Old rim',1652,residue,.251,0.,True)
    base=g.mix('Settled dust',1938,oxide,base,(.12,.083,.064,1.))
    light=g.linear('Dried binder',1440,damp,.17,1.)
    base=g.mix('Grip',1554,1.,base,light,'MULTIPLY')
    matte=g.linear('Oxidized nick',1005,nicks,-.087,o['Roughness'])
    scatter=g.linear('Patchy scatter',855,damp,.235,matte,True)
    clear=g.linear('Glaze variations',432,damp,.271,o['Coat Roughness'],True)
    substrate=g.linear('Remnant oxide',703,residue,-.161,o['Metallic'],True)
    narrow=g.linear('At the edges',491,polish,-.129,o['Coat Weight'],True)
    flake=g.linear('Polish',432,nicks,-.271,narrow,True)
    h=g.linear('Pressure planes',43,nicks,-.811,.792)
    h=g.linear('Grub lines',-23,residue,.243,h)
    h=g.linear('Clear coat damage',-195,polish,-.222,h)
    normal=g.bump('Hairlines',-288,h,o['Normal'],62.,.6)
    top=g.bump('Polish and etch',-624,h,o['Coat Normal'],36.,.48)
    return g.end({'Base Color':base,'Metallic':substrate,'Roughness':scatter,'Coat Roughness':clear,
                'Coat Weight':flake,'Normal':normal,'Coat Normal':top})
def install():
    d=bpy.data
    objects=[o for o in d.objects if o.name[:2].isdigit() and 1<=int(o.name[:2])<=15 and o.type=='MESH' and o.parent and o.parent.name=='Head   /   Move']
    if len(objects)!=15:raise ValueError('Incomplete carapace')
    layer=wet_finish()
    metals=set()
    for obj in objects:
        mesh=obj.data
        pos=patina._read(mesh.vertices,'co',3,np.float32)*1.e3
        xy=varnish.ll(pos)
        attr=mesh.attributes.get(ANGLE) or mesh.attributes.new(ANGLE,'FLOAT_VECTOR','POINT')
        attr.data.foreach_set('vector',np.c_[xy,np.zeros(len(xy))].astype('f').ravel())
        for m in mesh.materials:
            if m is not None:metals.add(m)
    for m in sorted(metals,key=lambda m:m.name):
        n=m.node_tree.nodes.get(patina._LAYER)
        if not n:continue
        paint='enamel' in m.name or 'Claret' in m.name
        n.inputs['Scuff strength'].default_value=.526 if paint else .949
        n.inputs['Roughness lift'].default_value=.054 if paint else .075
        Tools.install(m,layer,patina._PORTS,{
            'Nicks':.882 if paint else .657,'Polish':.89 if paint else .62,'Weather':.75 if paint else .646})
    print('WEATHER',len(objects),len(metals),flush=True)
    return objects


def drizzle(objects,seed=68325):
    """Stationary beads left at the junction of the veneer and its inlay.
    Their caps wind upward from a slightly submerged, flat wetted base.
    """
    import wardrobe_weather, wardrobe_uv, wardrobe
    from wardrobe_shape import unit,dot
    rng=np.random.default_rng(seed)
    groups=[];vertices=[];polygons=[];count=0
    for obj in sorted(objects,key=lambda o:o.name):
        mesh=obj.data
        v=patina._read(mesh.vertices,'co',3,np.float32)*1000.
        f=patina._read(mesh.loop_triangles,'vertices',3)
        vertices.append(v);polygons.append(f+count);count+=len(v)
        groups.append(np.full(len(f),int(obj.name[:2])))
    verts=np.vstack(vertices);faces=np.vstack(polygons);group=np.concatenate(groups)
    tree=BVHTree.FromPolygons(verts.tolist(),faces.tolist(),all_triangles=True)
    tri=verts[faces]
    w=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(w,axis=1);N=unit(w)
    middle=tri.mean(1)
    outward=unit((middle-varnish.ORIGIN)*[1.,.7,.7])
    incidence=np.clip(.19+.81*dot(N,outward),0.,1.)
    ledge=np.where(group==1,.51,np.where(np.isin(group,[2,4,7,9,10]),1.89,1.08))
    # A west wind blew the last of the mist over the brow.
    light=unit(np.array([.242,-.56,1.]))
    exposure=np.clip(dot(N,light),0.,1.)**1.54
    weight=area*incidence*ledge*(.194+.866*exposure)*np.clip((N[:,2]+.56)*2.27,0.,1.)
    ids=rng.choice(len(weight),size=684,p=weight/weight.sum())
    bary=rng.dirichlet([1.,1.,1.],len(ids))
    P=np.einsum('ij,ijk->ik',bary,tri[ids])
    p=[];n=[];rad=[]
    for i,x in zip(ids,P):
        up=N[i]
        axis=light if np.dot(light,up)>.24 else unit(.57*light+up)
        if tree.ray_cast(x+.009*up,axis,422.)[0] is not None:continue
        depth=rng.lognormal(-1.63,.544)*(.81 if up[2]<.18 else 1.)
        r=np.clip(depth,.083,.527)
        if p and np.min(np.linalg.norm(p-x,axis=1)-rad)<r*1.65:continue
        p.append(x);n.append(up);rad.append(r)
    p=np.stack(p);n=np.stack(n);r=np.array(rad)
    k=len(p)
    axis=np.broadcast_to((0.,0.,-1.),n.shape)+rng.normal(0.,.166,n.shape)
    down=unit(axis-dot(n,axis)[:,None]*n)
    across=unit(np.cross(n,down))
    ring=np.arange(12)*np.pi/6.
    radius=np.array([.653,.853,1.,.932,.787,.548,.276,.083])
    lift=np.array([-.269,-.082,.081,.267,.462,.613,.694,.727])
    wick=(rng.uniform(.889,1.43,k)+.145*(1.-n[:,2]))[:,None,None]
    height=rng.uniform(.592,1.218,(k,1,1))
    tangent=down[:,None]*wick*np.cos(ring)[:,None]+across[:,None]*np.sin(ring)[:,None]
    Q=p[:,None,None]+r[:,None,None,None]*(tangent[:,None]*radius[None,:,None,None]+
                  n[:,None,None]*height[:,None]*lift[None,:,None,None])
    j=np.arange(np.prod(Q.shape[:-1]),dtype=np.int32).reshape(Q.shape[:-1])
    z=np.concatenate((j,j[:,:,:1]),axis=2)
    f=np.stack((z[:,:-1,:-1],z[:,:-1,1:],z[:,1:,1:],z[:,1:,:-1]),axis=-1).reshape(-1,4)
    ends=np.vstack((j[:,0,::-1],j[:,-1]))
    m=int(np.ceil(np.sqrt(k)))
    tile=np.stack(np.meshgrid(np.arange(m),np.arange(m)),axis=-1).reshape(-1,2)[:k]
    strip=wardrobe_uv._rectangle(np.linspace(.031,.969,13),np.linspace(.29,.954,8))
    strip=strip.reshape(-1,4,2)[:,[0,3,2,1]].reshape(-1,2)
    end=np.c_[np.cos(ring),np.sin(ring)]*.113
    layout=np.vstack([(tile[:,None]+t).reshape(-1,2)
                      for t in (strip,end+(.281,.146),end+(.684,.146))])/m
    shop=wardrobe._Shop.__new__(wardrobe._Shop)
    shop.root=objects[0].parent
    shop.mats={'Water':wardrobe_weather._water()}
    shop.mats['Water'].name='Carapace   |   Clear droplets'
    shop.dst=objects[0].users_collection[0]
    ob=shop.mesh('Mist   |   Last drops',Q,f,['Water'],caps=ends,layout=layout)
    ob.visible_shadow=False
    ob['Count']=k
    print('DROPS',k,flush=True)
    return ob
