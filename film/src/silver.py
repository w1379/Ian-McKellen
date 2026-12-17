"""Cervical curls. Material-space flex and local pressure against the collar.
Apply after the q03 barycentric groom modifier, with the native curves left editable.
"""
from pathlib import Path
import bpy
import numpy as np

def ease(x,a,b):
    u=np.clip((x-a)/(b-a),0.,1.)
    return u*u*(3.-2.*u)

def fields(data,side):
    atr=data.attributes
    pts=np.empty(3*len(data.points),np.float32)
    atr['position'].data.foreach_get('vector',pts)
    n=len(data.curves)
    p=pts.reshape(n,-1,3)
    from dress_hair import comb
    p[:]=comb(p,side)
    # The roots retain their complete local attachment and original shading.
    # Split a few small families away from the denser ridges of the curls.
    f=np.linspace(0.,1.,p.shape[1])[None,:]
    rng=np.random.default_rng(43921+side)
    fly=rng.uniform(size=(n,1))<.061
    v=rng.normal(0.,1.,(n,1))
    plane=rng.uniform(-np.pi,np.pi,(n,1))
    x,y,z=p.transpose(2,0,1)
    tip=ease(f,.37,1.)*ease(z,-.072,-.125)
    s=tip*(.00046+fly*.00296)*np.clip(v,-1.95,1.95)
    angle=plane+2.98*f
    p+=np.stack((s*np.sin(angle),s*np.cos(angle),s*.47*np.sin(plane+.535)),axis=-1)
    atr['position'].data.foreach_set('vector',p.ravel())
    # Taper the last turn. Curls remain thick at the helmet.
    rad=np.empty((n,p.shape[1]),np.float32)
    atr['radius'].data.foreach_get('value',rad.ravel())
    rad*=.886-.081*tip-.063*fly
    # Alternate rather opaque ribbons with fine separated tips. A few
    # bleached hairs break the edge of the denser locks.
    bundle=rng.uniform(.787,1.105,(n//171,1)).repeat(171,axis=0)
    rad*=bundle*(1.+.047*np.cos(f*4.62+plane))
    atr['radius'].data.foreach_set('value',rad.ravel())
    # Darker, damp underlayers. Keep silver streaks across the greying
    # occiput rather than giving every curl the same response to the sky.
    tone=atr['silver'].data
    v0=np.empty(len(tone),np.float32)
    tone.foreach_get('value',v0)
    assert len(v0)==n
    tint=np.random.default_rng(46033+side)
    sub=tint.normal(-.041,.071,(n+18)//19).repeat(19)[:n]
    bands=tint.normal(-.079,.084,(n+170)//171).repeat(171)[:n]
    v0=np.clip(v0*.963+bands+sub+tint.normal(0.,.031,n),.039,.96).astype('f')
    tone.foreach_set('value',v0)
    behind=ease(y,.106,.175)
    glancing=ease(abs(x),.036,.079)
    room=ease(f,.16,.83)*ease(z,-.066,-.124)
    stiffness=np.clip(1.+.059*v+.21*fly,.80,1.34)
    factor=room*stiffness*(.72+.28*glancing)
    tail=tip*stiffness*(.51+.78*fly+.33*np.sin(y*147.+x*85.+3.1*f))
    loft=ease(z,-.103,-.149)*(.00191+.00733*behind+.00285*glancing)
    def field(name,a,b,c):
        value=np.stack((a,b,c),axis=-1)
        attr=atr.get(name) or atr.new(name,'FLOAT_VECTOR','POINT')
        attr.data.foreach_set('vector',np.ascontiguousarray(value.reshape(-1),np.float32))
    field('Torsion',factor,factor*(1.-.36*behind),factor)
    field('Wisps',tail*np.cos(plane),tail*np.sin(plane),tail*np.cos(plane+1.46))
    field('Collar',.126*loft*glancing*side,.129*loft,.41*loft)

def wind(ob,tag,score):
    from staging import action
    tree=bpy.data.node_groups.new('Hair   /   Wind '+tag,'GeometryNodeTree')
    tree.interface.new_socket(name='Curves',in_out='INPUT',socket_type='NodeSocketGeometry')
    tree.interface.new_socket(name='Curves',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    link=tree.links.new
    def node(kind,name,x,y):
        n=tree.nodes.new(kind)
        n.label=n.name=name;n.location=x,y;n.width=186.
        n.select=False
        return n
    source=node('NodeGroupInput','Follicles',-235,450)
    out=node('NodeGroupOutput','Finish',280,450)
    move=node('GeometryNodeSetPosition','Bend over the stand',27,450)
    link(source.outputs[0],move.inputs[0])
    # A second set-position beneath the wind lives in the sternum frame.
    # This is a broad, soft contact envelope fit to W03, W04 and W05. It acts
    # only on strands inside the standing collar, from any camera angle.
    out.location=(2686,450)
    contact=node('GeometryNodeSetPosition','Wool pressure',2412,450)
    link(move.outputs[0],contact.inputs[0])
    link(contact.outputs[0],out.inputs[0])
    cloth=node('GeometryNodeObjectInfo','C7     /     torso frame',12,-718)
    cloth.inputs['Object'].default_value=bpy.data.objects['Dress   /   Move']
    cloth.transform_space='RELATIVE'
    pose=cloth.outputs['Transform']
    inv=node('FunctionNodeInvertMatrix','Scalp to torso',37,-1050)
    link(pose,inv.inputs[0])
    point=node('FunctionNodeTransformPoint','In the coat frame',246,-844)
    link(node('GeometryNodeInputPosition','After wind',32,-1209).outputs[0],point.inputs[0])
    link(inv.outputs[0],point.inputs[1])
    sep=node('ShaderNodeSeparateXYZ','Millimetre fit',227,114)
    link(point.outputs[0],sep.inputs[0])
    x,y,z=sep.outputs
    def calc(label,op,a,b,col,row,c=None):
        n=node('ShaderNodeMath',label,456+207*col,206+208*row)
        n.operation=op
        for j,w in enumerate((a,b,c)):
            if w is None:continue
            if isinstance(w,bpy.types.NodeSocket):link(w,n.inputs[j])
            else:n.inputs[j].default_value=w
        return n.outputs[0]
    yp=calc('Base of the neck','SUBTRACT',y,.096,0,-1)
    yp=calc('Oval section','MULTIPLY_ADD',yp,.854,1,-1,0.)
    sq=calc('Breadth','MULTIPLY',x,x,1,0)
    rho=calc('Neck radius squared','MULTIPLY_ADD',yp,yp,2,-1,sq)
    radius=calc('Neck radius','SQRT',rho,0.,3,-1)
    rise=calc('Where the facing rises','SUBTRACT',radius,.0742,4,-1)
    rim=calc('Melton stand','MAXIMUM',rise,0.,5,-1)
    rim=calc('Only below the rim','MINIMUM',.031,rim,5,-2)
    h=calc('Bent wool','MULTIPLY',rim,rim,4,-3)
    h=calc('Rest height','MULTIPLY_ADD',h,38.,5,-3,-.16445)
    depth=calc('Penetration','SUBTRACT',h,z,5,0)
    spring=calc('Soft approach','SMOOTH_MAX',depth,.00001,6,0,.0052)
    side=calc('Slip at the facing','MULTIPLY',x,-3.49,4,-4)
    lateral=calc('Gather inwards','MULTIPLY',side,spring,6,-2)
    falling=calc('Flow back','MULTIPLY',yp,-3.67,4,-5)
    retreat=calc('Bunch at the back','MULTIPLY',falling,spring,6,-4)
    entry=node('ShaderNodeCombineXYZ','Deflection',1924,148)
    for i,e in enumerate([lateral,retreat,spring]):link(e,entry.inputs[i])
    offset=node('FunctionNodeTransformDirection','In the comb frame',2161,145)
    link(entry.outputs[0],offset.inputs[0]);link(pose,offset.inputs[1])
    link(offset.outputs[0],contact.inputs['Offset'])
    history=None
    for j,(label,field) in enumerate(zip(['Torsion','Wisps','Collar'],['fall','flutter','lift'])):
        y=317-256*j
        n=node('GeometryNodeInputNamedAttribute',label,-1114,y)
        n.data_type='FLOAT_VECTOR'
        n.inputs['Name'].default_value=label
        k=node('ShaderNodeVectorMath',field,-859,y)
        k.operation='SCALE' if field=='lift' else 'MULTIPLY'
        link(n.outputs['Attribute'],k.inputs[0])
        data=score['nape/'+tag+'/'+field]
        socket=k.inputs['Scale'] if field=='lift' else k.inputs[1]
        path=socket.path_from_id('default_value')
        title='Curls    /    '+tag
        if field=='lift':
            action(tree,path,None,score['frames'],data,title,.001)
        else:
            for i in range(3):
                action(tree,path,i,score['frames'],data[:,i],title,.000009)
        result=k.outputs[0]
        if history:
            add=node('ShaderNodeVectorMath','Mix '+str(j),-800+j*258,127-(j-1)*197)
            add.operation='ADD'
            link(history,add.inputs[0])
            link(result,add.inputs[1])
            result=add.outputs[0]
        history=result
    link(history,move.inputs['Offset'])
    m=ob.modifiers.new('Air and contact','NODES')
    m.node_group=tree

def install(score):
    for sign,tag in [(1,'L'),(-1,'R')]:
        ob=bpy.data.objects.get('Nape.'+tag)
        if ob is None:raise ValueError('No nape '+tag)
        if 'Air and contact' in ob.modifiers:continue
        fields(ob.data,sign)
        wind(ob,tag,score)
    strand=ob.data.materials[0].node_tree.nodes['Keratin']
    strand.inputs['Roughness'].default_value=.313
    strand.inputs['Radial Roughness'].default_value=.223
    strand.inputs['Random Roughness'].default_value=.264
    print('Silver',len(ob.data.curves)*2,flush=True)
