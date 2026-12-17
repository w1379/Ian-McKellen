#version 430
// Film linear radiance. +Y along the bridge, +Z local zenith. x/y/z in km.
// The real cinema gate is common to the star field and the street.
layout(local_size_x=8, local_size_y=8) in;
layout(rgba32f, binding=0) writeonly uniform image2D Exposed;
layout(binding=0) uniform sampler2D city;
layout(binding=1) uniform sampler2D orbit;
layout(binding=2) uniform sampler2D highIce;
layout(binding=3) uniform sampler2D westFront;
layout(binding=4) uniform sampler3D field;
uniform mat3 camera;
uniform mat3 sight;
uniform vec3 eye;
uniform float gate, span, gateRatio, time, solar, airScale, wet, eclipse, cloudstep, shadow, silver;
uniform int directPlate;
uniform int seed;
uniform int offsetY;
uniform float rag, cirrus, push, warm;
float satu(float a){return clamp(a,0.,1.);}
float lum(vec3 p){return dot(p,vec3(.238,.678,.084));}
vec3 dome(sampler2D tex,vec3 d,float yaw,float speed,float height) {
    float u=yaw-atan(-d.x,d.y)*.1591549430918953 - time*speed/360.;
    float v=.5-atan(d.z*height,length(d.xy))*.318309886184;
    return textureLod(tex,vec2(u,v),0.).rgb;
}
vec4 planet(vec3 d,vec2 p){
    if(directPlate==1)return textureLod(orbit,p,0.);
    vec3 q=sight*d;
    vec2 t=vec2(q.x,-q.y*gateRatio)/max(.001,q.z)/span+.5;
    if(max(abs(t.x-.5),abs(t.y-.5))>.5) return vec4(0.);
    return textureLod(orbit,t,0.);
}
vec4 rand4(vec3 p){return textureLod(field,p/128.,0.);}
mat3 H=mat3(.80,.00,-.60,-.36,.8,-.48,.48,.60,.64);
float field3(vec3 p, bool fine){
    float n=.489*rand4(p).r;
    p=H*p*2.07+vec3(3.1,16.04,0.);
    n+=.246*rand4(p).g;
    p=H*p*2.04;n+=.136*rand4(p).b;
    p=H*p*2.01;n+=.072*rand4(p).a;
    if(fine){
        p=H*p*2.09;n+=.042*rand4(p).r;
        p=H*p*2.13;n+=.024*rand4(p).g;
    }else n+=.033;
    return n;
}
float density(vec3 p,bool fine){
    float h=(p.z-.81)/.58;
    if(h<=0.||h>=1.)return 0.;
    vec3 q=p-vec3(.0185,.0039,.00016)*time;
    vec3 r=q*vec3(1.47,2.68,4.71)+vec3(8.11+.17*float(seed),2.36,-.471);
    vec3 warp=rand4(r*1.41).rgb-.5;
    float a=field3(r*1.95+.78*warp,fine);
    float edge=abs(h-.46);
    // A broken strip of scud between us and the southern battlements.
    float front=smoothstep(2.361,3.65,q.y+.117*q.x+.35*sin(q.x*2.23+.54));
    float distant=smoothstep(.96,2.45,abs(q.x+.24*q.y-.67));
    float hollow=exp(-((q.y-1.88)*(q.y-1.88)*3.6864)-((q.x-.035)*(q.x-.035)*1.3456));
    float w=.159*front+.109*distant-.046*hollow;
    float z=a+w-.607-.765*edge*edge;
    if(rag>0.){
        // Broken sea edge. A wedge grows thicker towards the western gables.
        vec3 loc=r+vec3(time*.0027,0.,0.);
        vec3 ragged=rand4(loc*7.8-2.*warp).bgr-.5;
        vec3 erode=rand4(13.7*loc+1.86*ragged).rgb-.5;
        float rolls=field3(loc*vec3(2.91,3.15,2.16)-.52*warp+.251*ragged+.105*erode,fine);
        float shear=sin(11.*loc.x+3.52*loc.y+5.08*warp.y);
        float dd=abs(q.x+.274*q.y-1.03);
        float band=smoothstep(2.063,2.75,q.y+.21*q.x+.102*sin(q.x*4.+.1));
        float billows=.61*(rolls-a)+.031*shear+.08*erode.b-.025;
        float shadowing=smoothstep(.054,.57,dd);
        z+=rag*billows+push*(.12*band+.038*shadowing-.018);
    }
    return smoothstep(.0,.22,z)*smoothstep(.08,.23,h)*(1.-smoothstep(.78,1.,h));
}
vec4 mist(vec3 d,vec3 key,float daylight){
    if(wet<.001||d.z<.028)return vec4(0.,0.,0.,1.);
    float z=max(.063,d.z);
    float dt=.58*cloudstep/z;
    float nearZ=(.81-eye.z)/z;
    float T=1.;
    vec3 scatter=vec3(0.);
    float forward=pow(max(.0,dot(key,d)),4.);
    for(float h=.5*cloudstep;h<1.;h+=cloudstep){
        vec3 p=eye+d*(nearZ+h*.58/z);
        float den=density(p,true);
        if(den<.001)continue;
        float shadow=den*.012;
        float offset=.033;
        for(int j=0;j<5;++j){
            float r=density(p+key*offset,false);
            shadow+=r*offset*.71;
            offset*=1.9;
        }
        float f=exp(-shadow*11.);
        float shadowline=smoothstep(-.66,1.821,p.x+.621*(p.y-3.)+.4);
        vec3 back=vec3(.031,.049,.068)+vec3(.045,.058,.071)*h;
        vec3 tint=vec3(.577,.485,.376)*f*(.23+.59*forward)*daylight*mix(1.,.331,shadowline);
        vec3 plume=back+tint+vec3(.035,.045,.066)*min(1.,nearZ*.26);
        if(rag>0.){
            // Narrow lit swells, dark bases, blue light from above and
            // slightly warm light scattered in the wake of the sun.
            float over=exp(-den*1.85);
            float cores=.88+.21*over;
            vec3 night=vec3(.021,.033,.057)+vec3(.045,.057,.062)*h;
            vec3 cream=vec3(.785,.63,.49)*daylight*(.326+.747*forward)*f;
            cream*=mix(.84,.135,shadowline)*(.735+.575*over);
            vec3 radiance=night*cores+cream*warm;
            vec3 deep=vec3(.072,.105,.159)+vec3(.15,.115,.091)*forward;
            radiance=mix(deep,radiance,exp(-.092*nearZ));
            plume=mix(plume,radiance,min(1.,rag));
        }
        float opacity=1.-exp(-wet*den*dt*8.7);
        scatter+=T*plume*opacity;
        T*=1.-opacity;
        if(T<.005)break;
    }
    return vec4(scatter,T);
}
vec3 through(vec3 d,vec2 st){
    vec3 key=normalize(vec3(-.709,.654,.257));
    vec3 base=dome(highIce,d,.704,.086,1.);
    float l=max(.0001,lum(base));
    vec3 hi=mix(vec3(l),base,.754)*pow(l,.689)*.151*vec3(.978,.977,1.053);
    hi=min(hi,vec3(15.));
    float altitude=max(0.,d.z);
    float mass=inversesqrt(.024+altitude*altitude);
    float n=satu((.76-altitude)*1.37);
    float sun=pow(max(.0,dot(key,d)),3.);
    float west=.16+.9*sun;
    vec3 trans=exp(-vec3(.064,.096,.153)*mass*airScale);
    // Apparent opening in the high cloud. In the umbra only the higher,
    // oblique blue return reaches the incoming beam.
    vec3 ahead=sight*d;
    vec2 centre=ahead.xy/max(ahead.z,.03);
    float radius=dot(centre,centre*vec2(2.31,6.74));
    float cavity=1.-smoothstep(.063,1.27,radius);
    float veil=1.-cavity*shadow;
    vec3 horizon=vec3(.071,.117,.222)*(.64+.27*sun+.41*n);
    vec3 air=(1.-trans)*horizon;
    air+=vec3(.079,.084,.098)*pow(n,4.)*sqrt(veil);
    air+=vec3(.156,.128,.096)*pow(sun,2.)*.24*sqrt(veil);
    vec3 low=dome(westFront,d,.799,.398,1.123);
    float densityB=satu(1.-smoothstep(.342,.792,lum(low)));
    vec3 scud=mix(vec3(lum(low)),low,.706)*vec3(.173,.196,.246);
    vec4 ship=planet(d,st);
    vec3 clearSky=mix(hi*.97,horizon*.42,smoothstep(.0,.56,altitude)*eclipse);
    clearSky=mix(clearSky,air+vec3(.008,.014,.026),.094);
    clearSky=mix(air+vec3(.003,.006,.013),clearSky,veil);
    float daylight=.635+.68*sun;
    // Backlit ice and high water cloud stay in front of every light source.
    float edge=mix(.011,.04,n)*(.42+.54*sun)*silver;
    float front=satu(densityB)*mix(.082,.957,(1.-smoothstep(.045,.266,altitude)))*mix(veil,1.,.21);
    vec3 glare=hi*edge*veil;
    vec3 space=(ship.rgb*trans*solar)+(air+glare)*ship.a;
    vec3 env=clearSky*(1.-ship.a)+space;
    env=mix(env,scud,front);
    if(cirrus>0.){
        // A second, windswept shelf at 4.9 km. It has its own parallax,
        // wind and scattering albedo. This is above the banks in mist().
        float t=(4.9-eye.z)/max(.02,d.z);
        vec3 v=eye+d*t-vec3(.0408,.009,0.)*time;
        vec3 b=v*vec3(.574,2.71,1.14)+vec3(.036*float(seed),5.341,.186);
        vec3 warp=rand4(b*vec3(.822,.232,1.162)).rgb-.5;
        vec3 w1=b+vec3(0.,1.64*warp.x+.3*sin(.63*v.x),.7*warp.z);
        float mass1=field3(w1,true);
        float mass2=field3(w1*2.114+.76*warp,true);
        float band=.084*sin(.912*v.y-.24*v.x)+.156*sun-.052*(1.-veil);
        float grey=smoothstep(.513,.879,mix(mass1,mass2,.324)+band);
        float fraction=min(.55,cirrus*(grey+.016)*(1.-smoothstep(.61,.92,d.z)));
        vec3 gauze=vec3(.135,.164,.194)+vec3(.342,.247,.174)*sun*warm;
        env=mix(env,gauze,fraction);
    }
    vec4 layer=mist(d,key,daylight);
    return env*layer.a+layer.rgb;
}
void main(){
    ivec2 i=ivec2(gl_GlobalInvocationID.xy)+ivec2(0,offsetY);
    ivec2 res=imageSize(Exposed); if(any(greaterThanEqual(i,res)))return;
    vec2 uv=(vec2(i)+.5)/vec2(res);
    vec3 ray=normalize(camera*vec3((uv.x-.5)*gate,(.5-uv.y)*gate*float(res.y)/float(res.x),-1.));
    vec4 ground=textureLod(city,uv,0.);
    vec3 result=ground.rgb;
    if(ground.a<.99999){
        vec3 sky=through(ray,uv);
        result+=sky*(1.-ground.a);
    }
    imageStore(Exposed,i,vec4(result,1.));
}
