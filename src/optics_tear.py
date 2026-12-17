"""Wet canthi and tear menisci, attached to the evaluated lid margins.

Blender 5.2. Call install(collection, head, face_npz, {-1: eye_R, 1: eye_L}).
The rest mesh is editable. A geometry-node offset follows the face's current
aperture, retaining local edits. No frame, scripted drivers or handlers.
"""
import bpy
import numpy as np

from optics import front_mm, _node, _mat, _mix, _output
from optics_contact import _surface, _ease

_SCALE = np.array([.001,-.001,.001])


def _bell(x,c,w):
    return np.exp(-((x-c)/w)**2)


def _margin(face, side):
    feature = face['feat']
    verts = face['verts']
    i = np.flatnonzero((np.abs(feature[:,0])==1) & (feature[:,1]==0)
                       & (verts[:,0]*side>0))
    j = np.arange(1,len(i)//2)
    if not len(j) or np.max(np.abs(feature[i[j],2]-feature[i[-j],2]))>.02:
        raise ValueError("The tear profile requires paired upper and lower rims")
    return i[j],i[-j],feature[i[j],2]


def _volume(vertices,faces):
    q = vertices[faces]
    return np.sum((q[:,0]*np.cross(q[:,1],q[:,2])).sum(1)
                 +(q[:,0]*np.cross(q[:,2],q[:,3])).sum(1))/6.


def _sleeve(n,k):
    """Closed strip from n sections, each with a front and a return of k rows."""
    q = np.arange(n*k*2).reshape(n,k*2)
    a,b = q[:-1],q[1:]
    wall = np.stack((a,b,np.roll(b,-1,axis=1),np.roll(a,-1,axis=1)),axis=2)
    def end(row):
        u,v = row[:k],row[k:][::-1]
        return np.stack((u[:-1],u[1:],v[1:],v[:-1]),axis=1)
    return np.concatenate((wall.reshape(-1,4),end(q[0]),end(q[-1])[:,::-1]))


class _Assembly:
    def __init__(self, verts):
        self.verts = verts*_SCALE
        self.parts = []
        self.offset = 0

    def section(self, upper, lower, t, behind, span, retreat, base,
                lift, height, colour, centre, material, label):
        t,behind,span,retreat,base,lift,height = np.broadcast_arrays(
            t,behind,span,retreat,base,lift,height)
        n,rows=t.shape
        ui = np.broadcast_to(upper[:,None],t.shape)
        li = np.broadcast_to(lower[:,None],t.shape)
        u,l = self.verts[ui],self.verts[li]
        aperture = _ease(u[:,:,2]-l[:,:,2],.000122,.00081)
        p = l+(u-l)*t[:,:,None]
        y = np.stack((behind*.001,span,retreat*.001),axis=2)
        z = np.stack((base,lift,height),axis=2)*.001
        a = p-np.asarray(centre,dtype=float)[None,None,:]
        rise=z[:,:,0]+z[:,:,1]*aperture
        probe=rise if material else z[:,:,2]*aperture
        r=np.hypot(a[:,:,0],a[:,:,2]+probe)*1000.
        dist=-a[:,:,1]-.001*front_mm(r)
        dist=np.where((r<12.1)&(dist>-.0014)&(dist<.0054),dist,.0068)
        clearance=np.clip(dist,.00004,.00063)
        relief=y[:,:,0]+y[:,:,1]*clearance+y[:,:,2]*(1.-aperture)
        backing=np.zeros_like(relief)
        if material:
            if material==1:
                backing[:,:rows//2]=.000137
                backing[:,rows//2:]=.000025
            else:
                # At full closure the vascular free edge tucks behind the
                # wet margin. Keep its buried return outside the cornea
                # with a slight thickness gradient across the section.
                backing[:]=.000024 + .12*(.000156-y[:,:,0])
            need=backing+relief-dist
            smoothing=np.maximum(0.,.00022-np.abs(need))**3/(6.*.00022**2)
            relief-=np.maximum(0.,need)+smoothing
        p[:,:,1]+=relief
        p[:,:,2]+=rise
        vertices=p.reshape(-1,3)
        faces=_sleeve(n,rows//2)
        if _volume(vertices-vertices.mean(0),faces)<0.:
            faces=faces[:,::-1]
        tone=np.broadcast_to(np.asarray(colour),(*t.shape,4)).reshape(-1,4)
        self.parts.append((label,vertices,faces+self.offset,material,ui.ravel(),
                           li.ravel(),t.ravel(),y.reshape(-1,3),z.reshape(-1,3),tone,
                           backing.ravel()))
        self.offset += len(vertices)


def _pair(front,back):
    f,b=np.broadcast_arrays(front,back)
    return np.concatenate((f,b[:,::-1]),axis=1)


def _film(assembly,rim,side,centre,lower_lid):
    up,lo,xx=rim
    selected=(xx>18.98)&(xx<44.13)
    x=xx[selected,None]
    sign=1 if lower_lid else -1
    t=np.linspace(0.,np.pi*.5,14)[None,:]
    s=np.sin(t)+x*0.
    c=1.-np.cos(t)
    narrow=.31+.69*_ease(x,18.98,22.65)*_ease(x,44.13,41.70)
    wrinkle=(1.+.045*np.sin(2.1*x-side)+.023*np.cos(5.28*x+.67*side)
               +.013*np.sin(8.51*x+side))
    # A narrow lower meniscus swells toward the lacrimal lake. The upper
    # edge stays tucked in the lash shadow and has a smaller cross-section.
    amp=(.283 if lower_lid else .137)
    height=amp*narrow*wrinkle*(1.+.47*_bell(x,23.9,2.92)+.19*_bell(x,40.8,2.02))
    width=(.214 if lower_lid else .129)*narrow
    setback=(.078 if lower_lid else .057)*narrow
    behind=-width*(1.-s)-setback*s
    back=behind+(.096+setback)*(.46+.54*s)
    profile=_pair(behind,back)
    span=_pair(s,s)
    fixed=_pair(.003+s*0.,-.127+s*.038)
    lift=_pair(height*(c+.031),height*(c*.72))
    assembly.section(up[selected],lo[selected],float(not lower_lid),
                     profile,span,.198,sign*fixed,sign*lift,sign*height,
                     (.375,.362,.341,1.),centre,0,"Lower film" if lower_lid else "Upper film")


def _fold(assembly,rim,side,centre,inner):
    up,lo,xx=rim
    selector=((xx>18.26)&(xx<26.21)) if inner else ((xx>38.90)&(xx<44.69))
    x=xx[selector,None]
    t=np.linspace(-.19,1.19,24)[None,:]
    bell=_bell
    u=t-.5
    wave=np.sin(4.03*x+side+3.4*t)*np.cos(4.26*t+2.75*x)
    # Variable lobes and shallow channels are modelled in section. The
    # semi-lunar fold curls toward the ocular surface at either end.
    if inner:
        plica=x-22.10-.16*side+2.11*u*u-.17*u+.043*wave
        core=bell(x,20.60+.21*t,1.06)*bell(t,.37,.35)
        lobe=bell(x,21.26-.43*u,.81)*bell(t,.51,.32)
        curl=bell(plica,.03,.297)*bell(t,.48,.67)
        trough=bell(plica,-.32,.17)*bell(t,.51,.44)
        roll=bell(plica,.68,.36)*bell(t,.46,.48)
        d=.790-.411*core-.162*lobe-.228*curl+.122*trough-.084*roll
        d+=.67*_ease(x,21.57,24.65)+.038*wave+.21*u*u
        d+=1.04*_ease(x,19.99,18.26)
        d-=(.34*bell(t,.68,.25)-.08*bell(t,.31,.19))*_ease(x,21.9,22.9)
        d+=.064*_ease(np.abs(u),.43,.68)
        warmth=.32+.35*core+.27*lobe+.22*curl-.22*trough+.12*wave
        vein=bell(plica-.115*np.sin(9.*u),.42,.061)*bell(t,.47,.27)
        vein+=.69*bell(x-1.06*u-.11*np.sin(7.1*u),20.41,.097)*bell(t,.5,.37)
        tone=np.stack([.259+.096*warmth+.026*vein,
                       .099+.029*warmth-.036*vein,
                       .083+.021*warmth-.019*vein,
                       np.ones_like(d)],axis=2)
    else:
        core=bell(x,42.8+.68*u,1.11)*bell(t,.39,.33)
        d=1.236-.24*core+.38*_ease(x,42.58,40.36)+.036*wave+.73*u*u
        tone=np.stack([.194+.049*core+.015*wave,
                       .078+.021*core+.009*wave,
                       .068+.012*core+.009*wave,
                       np.ones_like(d)],axis=2)
    d=np.maximum(.116,d)
    profile=_pair(d,d+.94)
    frac=_pair(t,t)
    colour=np.concatenate((tone,tone[:,::-1]),axis=1)
    # The folds withdraw under closing lids. Retain a small, soft volume
    # instead of crushing their surface relief to a zero-width sheet.
    body=(frac-.5)*(.731 if inner else .408)
    assembly.section(up[selector],lo[selector],frac,profile,0.,.788,
                     body,-body,0.,colour,centre,1,"Caruncle and plica" if inner else "Temporal fornix")



def _lining(assembly,rim,side,centre):
    """A tiny vascular free edge, behind the tear bead and clear of lashes."""
    up,lo,xx=rim
    keep=(xx>18.41)&(xx<44.55)
    x=xx[keep,None]
    u=np.linspace(0.,1.,12)[None,:]
    narrow=.12+.88*_ease(x,18.41,21.83)*_ease(x,44.55,42.16)
    y=(-.282+.438*u)*narrow
    ripple=(.009*np.sin(2.27*x+.65*side)+.005*np.sin(4.33*x+side)
            +.008*np.cos(.91*x-.36*side))
    ridge=_bell(u,.633+.019*np.sin(x*1.29+side),.366)
    # Staggered tiny orifices over the gently rolled posterior edge.
    rng=np.random.default_rng(2234+side*104)
    spots=0.
    for a in np.cumsum(rng.uniform(.65,1.28,31))+19.12:
        spots=spots+_bell(x,a,rng.uniform(.060,.139))*_bell(u,rng.uniform(.37,.63),.12)
    z=narrow*(-.125+(.199+ripple)*ridge-.021*spots)-.061*(1.-narrow)
    inner=narrow*(-.195-.046*ridge)-.061*(1.-narrow)
    seal=.108*ridge*narrow
    tone=np.stack([.253+.025*ridge-.032*spots+.79*ripple,
                   .111+.023*ridge-.024*spots+.52*ripple,
                   .089+.018*ridge-.013*spots+.38*ripple,
                   np.ones_like(z)],axis=2)
    assembly.section(up[keep],lo[keep],0.,_pair(y,y),0.,.127,
                     _pair(z+seal,inner),_pair(-seal,0.*z),0.,
                     np.concatenate([tone,tone[:,::-1]],axis=1),centre,2,"Lid lining")


def _lining_material():
    m,g=_mat("Optics · Marginal conjunctiva",(.278,.116,.087))
    col=_node(g,"Attribute","Delicate vascular edge",-487,260)
    col.attribute_name="Lacrimal tone"
    skin=_node(g,"BsdfPrincipled","Wet free margin",-143,303,
               Base_Color=col.outputs["Color"],Roughness=.262,IOR=1.392,
               Specular_IOR_Level=.298,Subsurface_Weight=.37,
               Subsurface_Scale=.00024,Subsurface_Radius=(1.,.53,.48),
               Coat_Weight=.76,Coat_IOR=1.337,Coat_Roughness=.064)
    skin.subsurface_method='BURLEY'
    _output(g,skin,224,314)
    return m


def _water():
    # The eye already supplies the refracting volume behind this transparent
    # boundary. A single wet interface keeps the micrometre film stable.
    m,g=_mat("Optics · Tear meniscus",(.343,.311,.301))
    glass=_node(g,"BsdfAnisotropic","Air / tear reflection",-47,405,
                Color=(.997,.999,1.,1.),Roughness=.036)
    clear=_node(g,"BsdfTransparent","Clear liquid",-27,69,
                Color=(.999,.998,.997,1.))
    fresnel=_node(g,"Fresnel","Aqueous film",-606,423,IOR=1.337)
    geo=_node(g,"NewGeometry","Front interface",-609,152)
    selector=_node(g,"Math","Outer surface",-313,329)
    selector.operation='SUBTRACT'
    selector.use_clamp=True
    g.links.new(fresnel.outputs[0],selector.inputs[0])
    g.links.new(geo.outputs["Backfacing"],selector.inputs[1])
    finish=_mix(g,"Single boundary",clear,glass,selector.outputs[0],258,336)
    _output(g,finish,514,336)
    return m


def _tissue():
    m,g=_mat("Optics · Canthal mucosa",(.272,.095,.079))
    col=_node(g,"Attribute","Mucosa tint",-479,344)
    col.attribute_name="Lacrimal tone"
    tc=_node(g,"TexCoord","Tissue space",-963,-165)
    relief=_node(g,"TexNoise","Papillae",-700,-159,Vector=tc.outputs["Object"],
                 Scale=2340.,Detail=2.4,Roughness=.48,Distortion=.29)
    normal=_node(g,"Bump","Fine tissue",-393,-31,
                 Height=relief.outputs["Fac"],Strength=.63,Distance=.000012)
    fade=_node(g,"Attribute","Feather toward sclera",-749,705)
    fade.attribute_name="Canthal depth"
    edge=_node(g,"MixRGB","Limbal diffusion",-454,719,
               Fac=fade.outputs["Fac"],Color1=(.318,.219,.174,1.),
               Color2=col.outputs["Color"])
    skin=_node(g,"BsdfPrincipled","Moist conjunctiva",-100,400,
               Base_Color=edge.outputs[0],Roughness=.294,IOR=1.383,
               Specular_IOR_Level=.395,Subsurface_Weight=.46,
               Subsurface_Scale=.000446,Subsurface_Radius=(1.,.45,.36),
               Coat_Weight=.52,Coat_IOR=1.337,Coat_Roughness=.106,
               Normal=normal.outputs[0])
    skin.subsurface_method='BURLEY'
    # A very thin, translucent attachment at the scleral end. The
    # dome contact solver leaves a film in front of the optical surface.
    opacity=_node(g,"MapRange","Pigment coverage",128,721,Value=fade.outputs["Fac"])
    opacity.interpolation_type='SMOOTHSTEP'
    opacity.inputs["From Min"].default_value=.012
    opacity.inputs["From Max"].default_value=.189
    clear=_node(g,"BsdfTransparent","Peripheral transition",140,-104)
    surface=_mix(g,"Mucosal veil",clear,skin,opacity.outputs[0],434,402)
    _output(g,surface,704,400)
    return m


def _nodes(head, globes):
    """Bind to the deformed rim, then terminate both menisci on the eye shell."""
    g=bpy.data.node_groups.new("Optics · Lacrimal support",'GeometryNodeTree')
    for direction in ('INPUT','OUTPUT'):
        g.interface.new_socket(name="Geometry",in_out=direction,socket_type='NodeSocketGeometry')
    def node(kind,label,x,y,w=167):
        n=g.nodes.new(kind)
        n.label,n.location,n.width=label,(x,y),w
        return n
    def attach(n,s,v):
        if isinstance(v,bpy.types.NodeSocket):g.links.new(v,n.inputs[s])
        else:n.inputs[s].default_value=v
    def attribute(name,kind,x,y):
        n=node("GeometryNodeInputNamedAttribute",name,x,y,188)
        n.data_type=kind
        attach(n,"Name",name)
        return n.outputs['Attribute']
    def obj(o,x,y):
        n=node('GeometryNodeObjectInfo',o.name,x,y,192)
        n.transform_space='RELATIVE'
        attach(n,"Object",o)
        attach(n,"As Instance",False)
        return n.outputs['Geometry']
    def scalar(op,a,b,label,x,y,extra=None):
        n=node('ShaderNodeMath',label,x,y)
        n.operation=op
        attach(n,0,a);attach(n,1,b)
        if extra is not None:attach(n,2,extra)
        return n.outputs[0]
    def vector(op,a,b,label,x,y):
        n=node('ShaderNodeVectorMath',label,x,y)
        n.operation=op
        attach(n,0,a);attach(n,"Scale" if op=='SCALE' else 1,b)
        return n.outputs[0]
    def compose(y,z,label,xp,yp):
        n=node("ShaderNodeCombineXYZ",label,xp,yp)
        attach(n,1,y);attach(n,2,z)
        return n.outputs[0]
    def split(s,label,x,y):
        n=node("ShaderNodeSeparateXYZ",label,x,y)
        attach(n,0,s)
        return n.outputs[:3]
    source=node('NodeGroupInput',"Rest mesh",-1950,977)
    output=node('NodeGroupOutput',"Wet tissue",3407,977)
    head_geo=obj(head,-1937,745)
    position=node("GeometryNodeInputPosition","Face vertex",-1946,361).outputs[0]
    def sample(name,y):
        index=attribute(name,'INT',-1946,y)
        n=node("GeometryNodeSampleIndex",name,-1655,y+212)
        n.data_type='FLOAT_VECTOR'
        n.domain='POINT'
        attach(n,'Geometry',head_geo)
        attach(n,'Value',position)
        attach(n,'Index',index)
        return n.outputs[0]
    upper=sample('Upper rim',292)
    lower=sample('Lower rim',-91)
    chord=vector('SUBTRACT',upper,lower,"Opening",-1411,483)
    factor=attribute("Aperture fraction",'FLOAT',-1420,156)
    v=vector('SCALE',chord,factor,"Across lid gap",-1144,478)
    origin=vector('ADD',lower,v,"Posed origin",-914,520)
    gap=split(chord,"Aperture",-1183,-38)[2]
    ramps=node("ShaderNodeMapRange","Fullness",-917,8)
    ramps.interpolation_type='SMOOTHSTEP'
    attach(ramps,'Value',gap)
    attach(ramps,'From Min',.000122)
    attach(ramps,'From Max',.00081)
    amount=ramps.outputs[0]
    retreat=scalar('SUBTRACT',1.,amount,"Closed",-656,-49)
    stretch=attribute("Depth profile",'FLOAT_VECTOR',-665,-262)
    y0,slope,slide=split(stretch,"Profile",-437,-262)
    elevate=attribute("Section height",'FLOAT_VECTOR',-1413,-492)
    z0,lift,top=split(elevate,"Height",-1188,-482)
    h=scalar('MULTIPLY',amount,top,"Contact height",-903,-479)
    z=scalar("MULTIPLY_ADD",lift,amount,"Meniscus rise",-875,-817,z0)
    fold=attribute("Supported tissue",'FLOAT',-900,-1124)
    probe=scalar('MULTIPLY_ADD',fold,z,"Tissue height",-603,-564,h)
    inset=scalar("MULTIPLY_ADD",slide,retreat,"Tucked at closure",-166,-146,y0)
    direction=compose(-.0014,probe,"Probe offset",-650,274)
    start=vector('ADD',origin,direction,"Probe start",-420,379)
    shells=node('GeometryNodeJoinGeometry',"Globe pair",-399,756)
    for i,o in enumerate(globes):
        attach(shells,'Geometry',obj(o,-901+241*i,870))
    ray=node('GeometryNodeRaycast',"Globe at free edge",-137,686,211)
    ray.data_type='FLOAT'
    attach(ray,'Target Geometry',shells.outputs[0])
    attach(ray,'Ray Direction',(0.,1.,0.))
    attach(ray,'Ray Length',.0068)
    attach(ray,'Source Position',start)
    depth=scalar('SUBTRACT',ray.outputs['Hit Distance'],.0014,"Wetting span",155,459)
    valid=node('GeometryNodeSwitch',"Canthal fallback",399,501)
    valid.input_type='FLOAT'
    attach(valid,"Switch",ray.outputs["Is Hit"])
    attach(valid,"False",.0068)
    attach(valid,"True",depth)
    clamp=node('ShaderNodeClamp',"Limit at corners",621,483)
    attach(clamp,'Min',.00004)
    attach(clamp,'Max',.00063)
    attach(clamp,'Value',valid.outputs[0])
    y=scalar('MULTIPLY_ADD',slope,clamp.outputs[0],"Fluid depth",912,475,inset)
    proximity=scalar('SUBTRACT',valid.outputs[0],y,"Tissue above sclera",1142,46)
    # Conform the finite membrane thickness to the *rotating* optical
    # boundary. A protruding cornea can otherwise reveal the buried return.
    thickness=attribute("Attachment depth",'FLOAT',878,-291)
    target=scalar('SUBTRACT',thickness,proximity,"Surface offset",1154,-307)
    pressure=scalar('SMOOTH_MAX',target,0.,"Soft attachment",1381,-344,.00022)
    deflect=scalar('MULTIPLY',fold,pressure,"Conjunctival contact",1631,-131)
    supported=scalar('SUBTRACT',y,deflect,"Fine membrane",1886,271)
    shift=compose(supported,z,"Section",2114,398)
    point=vector('ADD',origin,shift,"Posed point",2370,708)
    bind=attribute('Lacrimal rest','FLOAT_VECTOR',2371,402)
    motion=vector('SUBTRACT',point,bind,"Preserve sculpt edits",2633,684)
    taper=node('ShaderNodeMapRange',"Soften attachment",1384,28)
    taper.interpolation_type='SMOOTHSTEP'
    attach(taper,'Value',proximity)
    attach(taper,'From Min',-.00012)
    attach(taper,'From Max',.001032)
    tint=node("GeometryNodeStoreNamedAttribute","Canthal contact",2606,344,204)
    tint.data_type='FLOAT'
    tint.domain='POINT'
    attach(tint,"Name","Canthal depth")
    attach(tint,"Value",taper.outputs[0])
    attach(tint,"Geometry",source.outputs['Geometry'])
    move=node('GeometryNodeSetPosition',"Relative motion",3087,955)
    attach(move,'Geometry',tint.outputs['Geometry'])
    attach(move,'Offset',motion)
    attach(output,'Geometry',move.outputs[0])
    return g


def install(parent,head,face,eyes):
    """Return a single object with the wet films, folds and lining of both eyes."""
    for child in head.children:
        if child.get("lacrimal_v1"):return child
    bpy.context.view_layer.update()
    inv=head.matrix_world.inverted_safe()
    assembly=_Assembly(face['verts'])
    shells=[]
    for side in (-1,1):
        rim=_margin(face,side)
        shell=_surface(eyes[side])
        shells.append(shell)
        centre=inv @ eyes[side].matrix_world.translation
        for lower_lid in (True,False):
            _film(assembly,rim,side,centre,lower_lid)
        for medial in (True,False):
            _fold(assembly,rim,side,centre,medial)
        _lining(assembly,rim,side,centre)
    parts=assembly.parts
    def pool(index):return np.concatenate([p[index] for p in parts],axis=0)
    v=pool(1)
    q=pool(2)
    name="Optics · Lacrimal tissue"
    me=bpy.data.meshes.new(name)
    ob=bpy.data.objects.new(name,me)
    parent.objects.link(ob)
    ob.parent=head
    ob["lacrimal_v1"]=True
    # Transparent support areas do not cast an opaque rectangle into
    # the near-field occlusion trace. The actual eyelids remain visible.
    ob.visible_shadow=False
    me.from_pydata(v.tolist(),[],q.tolist())
    me.update()
    for mat in (_water(),_tissue(),_lining_material()):me.materials.append(mat)
    mi=np.concatenate([np.full(len(p[2]),p[3],np.int32) for p in parts])
    me.polygons.foreach_set('material_index',mi)
    me.polygons.foreach_set('use_smooth',np.ones(len(q),bool))
    for title,kind,data in (("Upper rim",'INT',pool(4)),
                            ("Lower rim",'INT',pool(5)),
                            ("Aperture fraction",'FLOAT',pool(6)),
                            ("Depth profile",'FLOAT_VECTOR',pool(7)),
                            ("Section height",'FLOAT_VECTOR',pool(8)),
                            ("Lacrimal rest",'FLOAT_VECTOR',v),
                            ("Lacrimal tone",'FLOAT_COLOR',pool(9)),
                            ("Attachment depth",'FLOAT',pool(10)),
                            ("Supported tissue",'FLOAT',np.concatenate(
                                [np.full(len(p[1]),p[3]!=0) for p in parts]))):
        attr=me.attributes.new(title,kind,'POINT')
        key={'FLOAT_COLOR':'color','FLOAT_VECTOR':'vector'}.get(kind,'value')
        dtype=np.int32 if kind=='INT' else np.float32
        attr.data.foreach_set(key,np.ascontiguousarray(data,dtype=dtype).ravel())
    for ix,p in enumerate(parts):
        group=ob.vertex_groups.new(name=("R · " if ix<len(parts)//2 else "L · ")+p[0])
        i0=int(np.min(p[2]))
        group.add(list(range(i0,i0+len(p[1]))),1.,'REPLACE')
    m=ob.modifiers.new("Optics · Follow lid margins",'NODES')
    m.node_group=_nodes(head,shells)
    s=ob.modifiers.new("Optics · Fluid surface",'SUBSURF')
    s.levels=1
    s.render_levels=1
    s.show_only_control_edges=True
    return ob
