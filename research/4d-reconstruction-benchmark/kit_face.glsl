// Distances below are millimetres in the same rest frame as kit_face_mesh.
// All pigmentation follows the skin, including the tear line and lip seam.
float gauss(float d,float width){
    float t=d/width;
    return exp(-t*t);
}
float ellipse(vec2 p,vec2 size){
    vec2 t=p/size;
    return exp(-dot(t,t));
}
vec3 portrait(vec3 base,vec3 p,vec3 hair,float pixel){
    float x=abs(p.x), y=p.y;
    float aa=clamp(pixel*.56,.28,4.);
    float detail=1.-smoothstep(1.35,5.,pixel);
    vec3 surface=base;
    float flush=ellipse(vec2(x-39.,y-1651.),vec2(16.,13.))+.72*ellipse(vec2(x,y-1639.),vec2(16.,10.));
    surface+=vec3(.033,-.027,-.016)*flush;
    float asymmetric=sign(p.x);
    float u=(x-31.5)/14.8;
    float v=y-1668.7-1.25*u-.26*asymmetric;
    float arc=clamp(1.-u*u,0.,1.);
    float top=4.92*arc*(1.-.12*u);
    float bottom=-3.68*arc*(1.+.18*u);
    float outside=1.-smoothstep(.88,1.12,abs(u));
    float orbit=gauss(u,1.25)*gauss(v-4.,11.3);
    float crease=gauss(v-top-3.9,1.32+aa*.35)*outside;
    surface*=1.-.248*orbit-.17*crease;
    surface-=vec3(.046,.052,.041)*gauss(v-bottom+3.,4.7)*gauss(u-.15,.86);
    // Brows have a fuller inner end and taper past the outer corner.
    float b=(x-32.)/22.;
    float browY=1684.7+2.6*b-3.3*b*b-5.3*max(0.,b-.25)+.78*asymmetric+.55*sin(.4*x);
    float grain=sin(3.2*x-1.65*y+2.3*sin(x*.8+.36*y)+sin(y*1.1)+asymmetric)*.5+.5;
    float width=2.62-1.02*b-.54*b*b+.62*detail*grain;
    float brow=(1.-smoothstep(width*.28,width+aa+1.45,abs(y-browY)))
                *smoothstep(-1.02,-.64,b)*(1.-smoothstep(.73,1.04,b));
    vec3 shade=mix(vec3(.128,.087,.07),hair,.49);
    surface=mix(surface,shade,clamp(brow*(.78+.34*detail*(grain-.5)),0.,1.));
    float inside=min(min(top-v,v-bottom),14.7-abs(x-31.5));
    float aperture=smoothstep(-aa,aa,inside);
    vec2 eye=vec2(x-31.25,y-1669.6-.26*asymmetric);
    float radius=length(eye);
    float iris=1.-smoothstep(6.11-aa,6.11+aa,radius);
    float pupil=1.-smoothstep(2.25-aa,2.25+aa,radius);
    vec3 sclera=vec3(.792,.745,.692)*(.59+.41*gauss(u,.85));
    sclera=mix(sclera,vec3(.71,.406,.32),smoothstep(.69,.98,abs(u)));
    float fibre=sin(21.*atan(eye.y,eye.x+.0001)+.33*radius)*detail;
    vec3 colour=mix(vec3(.091,.061,.054),vec3(.326,.226,.139),gauss(radius-3.35,1.52)*(.89-.21*v/5.+.14*fibre));
    colour=mix(colour,vec3(.048,.034,.033),pupil);
    vec3 globe=mix(sclera,colour,iris);
    globe*=.55+.45*smoothstep(0.,4.7,top-v);
    globe+=vec3(.065,.08,.102)*gauss(radius,4.);
    globe+=vec3(.89,.88,.84)*ellipse(vec2(p.x-sign(p.x)*31.3+1.54,eye.y-1.51),vec2(.82,.67)+aa*.31)*detail;
    surface=mix(surface,globe,aperture);
    float lid=gauss(v-top-.25,.76+aa*.54)*outside;
    surface=mix(surface,vec3(.145,.071,.058),.64*lid);
    surface*=1.-.22*gauss(v-bottom+.65,.7+aa*.48)*outside;
    surface+=vec3(.047,.031,.023)*gauss(v-bottom+1.8,.72+aa)*outside;
    surface*=1.-.067*gauss(v-bottom+6.6,1.8)*gauss(u+.17,.78);
    surface-=vec3(.054,.038,.03)*gauss(x-10.9,4.)*gauss(y-1654.,12.);
    surface+=vec3(.032,.025,.018)*gauss(x,4.2)*gauss(y-1650.,14.);

    float nasal=x-8.8;
    float nares=ellipse(vec2(nasal,y-1633.4-.18*nasal),vec2(3.84+aa*.25,1.65+aa*.34));
    float wing=gauss(x-17.35+.062*pow(min(9.,abs(y-1637.)),2.),1.6+aa)*gauss(y-1635.,5.);
    surface*=1.-.18*wing-.148*gauss(y-1631.4,3.7)*gauss(x,14.);
    surface=mix(surface,vec3(.18,.065,.044),.93*nares);
    float philtrum=gauss(x,3.6)*gauss(y-1624.,5.6);
    surface*=1.-.10*philtrum;
    float mouth=1609.8-.9*gauss(x,4.2)+.55*gauss(x-8.,5.)-1.45*(x/24.)*(x/24.);
    float lipWidth=1.-smoothstep(2.,24.6,x);
    float height=y-mouth+.46*asymmetric*smoothstep(0.,22.,x);
    float upper=lipWidth*(4.48+.85*gauss(x-5.,3.7));
    float lower=lipWidth*5.91;
    float lips=smoothstep(-lower-aa,-lower+aa,height)*(1.-smoothstep(upper-aa,upper+aa,height));
    surface=mix(surface,vec3(.759,.427,.357)*(.98-.11*smoothstep(-1.,1.,height)),lips*.65*(1.-smoothstep(20.,25.,x)));
    float seam=gauss(height,.73+aa*.67)*(1.-smoothstep(18.,24.8,x));
    surface=mix(surface,vec3(.302,.112,.083),.7*seam);
    surface*=1.-.21*ellipse(vec2(x-23.,height),vec2(2.2,2.));
    surface*=1.-.093*ellipse(vec2(x,y-1599.),vec2(12.,2.8));
    float cheekLine=x-17.+.55*(y-1632.);
    surface*=1.-.046*gauss(cheekLine,2.7)*gauss(y-1622.,11.);
    surface*=1.-.08*gauss(x-52.,11.)*gauss(y-1623.,22.);
    float edge=smoothstep(33.,53.,p.z)*(1.-smoothstep(51.,61.,x));
    // Suppress the sub-pixel iris, lid and brow detail on wide shots.
    vec3 wide=base*(1.-.33*gauss(u,1.22)*gauss(v-4.,10.)-.14*gauss(x,22.)*gauss(y-1609.,6.));
    return mix(base,mix(surface,wide,smoothstep(5.,17.,pixel)),edge);
}
