// Rest coordinates in metres. Clothing and lettering deform with the fitted skin.
varying vec3 rest, vN, albedo;
uniform vec3 jerseyColor, sleeveColor, shortsColor, sockColor, hairColor, tights;
uniform bool highSock, ownView, cap, shoulderPanel;
uniform float style, beard, moustache;

// Masks stay attached to the rest mesh even when the head turns.
// All dimensions are metres in Man Base rest space.
vec3 facialHair(vec3 source, float x, float y, float z) {
    float w=clamp(.65*fwidth(y),.001,.008);
    float side=smoothstep(.020,.062,x);
    float temples=smoothstep(.046,.070,x)*(1.-smoothstep(.007,.036,z));
    float height=1.597+.026*side+.030*temples+.009*step(2.5,beard);
    height+=.0025*sin(420.*x+92.*z)+.0016*cos(1290.*z);
    float cheek=1.-smoothstep(height-.007-w,height+.006+w,y);
    float under=smoothstep(.012-.016*side+.20*(1.60-y),.037-.019*side+.20*(1.60-y),z);
    float jaw=cheek*under*smoothstep(1.546,1.564,y);
    float lips=length(vec2(x/.027,(y-1.610+.10*x)/.010));
    jaw*=smoothstep(.88,1.18,lips);
    float amount=beard<.5?0.:(beard<1.5?.34:(beard<2.5?.71:.91));
    float line=1.620-.014*pow(min(1.,x/.031),2.1)+.0008*sin(530.*x);
    float radius=(moustache>1.5?.0057:.0042)*(.54+.46*smoothstep(.000,.009,x));
    float bar=(1.-smoothstep(radius-w-.001,radius+w+.002,abs(y-line)))
        *(1.-smoothstep(.016-w,.034+w,x))*smoothstep(.067,.080,z)
        *(.46+.54*smoothstep(.0005,.005,x));
    float whisker=moustache<.5?0.:(moustache>1.5?.87:.7);
    float bridge=1.-smoothstep(.002,.011,length(vec2(x-.024,(y-1.602)*.54)));
    float a=max(jaw*amount,bar*whisker);
    a=max(a,bridge*min(whisker,amount)*.65*smoothstep(.058,.075,z));
    float grain=sin(1750.*x+158.*y+2.*sin(530.*y)+3.*cos(178.*z))*sin(935.*z+760.*x);
    float clump=sin(525.*x-64.*y)*cos(655.*z-170.*y)*sin(760.*x+224.*z);
    float detail=1.-smoothstep(.001,.004,fwidth(x)+fwidth(y));
    vec3 tint=hairColor*vec3(.87,.86,.84)*(1.+.23*grain*detail+.22*clump*detail);
    return mix(source,tint,clamp(a*(1.+.16*grain*detail+.08*clump*detail),0.,1.));
}
float seam(float x, float r) {
    float w=max(.0004,.6*fwidth(x));
    return 1.-smoothstep(r-w,r+w,abs(x));
}
void main() {
    float y=rest.y, x=abs(rest.x), z=rest.z;
    if(ownView && y>1.45) discard;
    vec3 n=normalize(vN);
    vec3 skin=vec3(.864,.625,.467);
    vec3 color=albedo;
    color=mix(color,skin,smoothstep(1.48,1.512,y)*(1.-smoothstep(1.529,1.581,y)));
    float contrast=albedo.r-albedo.b;
    vec3 white=vec3(.947,.946,.918);
    float luma=dot(albedo,vec3(.3,.6,.1));

    if(y>1.54) {
        // Keep eyes, eyebrows and facial detail separate from the scalp.
        float hairline=1.625+.112*smoothstep(-.049,.082,z);
        float w=max(fwidth(y),.00046);
        float pixel=1000.*max(w,fwidth(rest.x));
        float base=1.-smoothstep(.30,.48,luma);
        float eligible=smoothstep(hairline-.024,hairline-.011,y);
        float scalp=eligible*max(base,smoothstep(hairline+.008,hairline+.025,y));
        if(z>.073&&y<1.712)scalp=0.;
        vec3 roundN=normalize((rest-vec3(0.,1.692,-.009))*vec3(1.33,.97,.89));
        if(style<1.5) {
            float forehead=smoothstep(.037,.067,z)*smoothstep(1.696,1.738,y);
            scalp=max(scalp,forehead);
            n=normalize(mix(n,roundN,.93*scalp));
        }
        float strands=.94+.055*cos(172.*rest.x+38.*y+21.*z);
        vec3 hair=hairColor*(strands+clamp(luma-.16,-.1,.15));
        float keep=1.;
        if(style<.5) {
            // A bare crown with very short stubble at the back and temples.
            float line=1.712-.134*z;
            keep=.58*(1.-smoothstep(line-.012,line+.009,y))*(1.-smoothstep(.023,.055,z));
        }
        else if(style<1.5) {
            float rim=length(vec2(x/.072,(z+.004)/.090));
            keep=smoothstep(.86,1.02,rim)*(1.-smoothstep(1.752,1.777,y))*(1.-smoothstep(.02,.07,z));
        }
        color=mix(color,mix(skin*(.982-.10*(1.-smoothstep(1.60,1.75,y))),hair,keep),scalp);
        if(style>2.5)color=mix(color,hair,smoothstep(1.565,1.626,y)*(1.-smoothstep(-.043,-.004,z)));
        if(y>1.585&&y<1.712&&z>.032)color=portrait(color,rest*1000.,hairColor,pixel);
        if(beard>0. || moustache>0.)color=facialHair(color,x,y,z);
        if(cap && y>1.709+.44*z)color=vec3(.75,.075,.09)*(1.+.055*cos(rest.x*315.));
    } else if(y<.104+.019*smoothstep(.01,.08,z)) {
        float sole=1.-smoothstep(.014,.022,y);
        color=vec3(.096,.109,.13);
        float tongue=seam(z-.035,.039)*smoothstep(.048,.075,y);
        color=mix(color,white,.84*tongue*seam(sin(z*321.),.28));
        color=mix(color,white,.8*seam(z+1.6*y-.074,.010)*step(.027,y));
        color=mix(color,mix(white,sleeveColor,.28),sole);
    } else if(y<.559) {
        float hem=highSock?.459:.222;
        float knit=1.-smoothstep(hem-.002,hem+.002,y);
        vec3 calf=length(tights)>.001?tights:skin;
        color=mix(calf,sockColor*(.992+.008*sin(430.*y)),knit);
        color=mix(color,mix(sockColor,white,.38),seam(y-hem+.023,.003));
        color*=1.-.075*seam(y-hem+.009,.008);
    } else if(y<.94&&x<.277) {
        float hem=.584+.006*cos(20.*x);
        color=length(tights)>.001?tights:skin;
        if(y>hem){
            color=shortsColor*(.88+.67*luma);
            color=mix(color,mix(white,shortsColor,.50),.45*seam(y-hem-.018,.004));
            color*=1.-.065*seam(y-.927,.006);
        }
    } else if (y>.928 && (x<.22 || y>1.094)) {
        float shoulder=x-.108-(1.446-y)*.565;
        bool sleeve=shoulder>0. || x>.226;
        float neck=y-1.462-.345*x+.021*smoothstep(.005,.072,z);
        float cloth=1.-smoothstep(-.003,.002,neck);
        float cuff=y-1.257-.50*(x-.258);
        if(x>.210)cloth*=smoothstep(-.003,.003,cuff);
        if(y<1.18&&x>.207)cloth=0.;
        vec3 stripe=mix(jerseyColor,sleeveColor,smoothstep(-.005,.005,shoulder));
        if(sleeve)stripe=sleeveColor;
        if(shoulderPanel&&x>.185&&y>1.376)stripe=mix(stripe,white,.86*smoothstep(1.376,1.394,y));
        float weave=.012*sin(187.*rest.x+.3*sin(47.*y));
        stripe*=clamp(.64+.55*luma,.7,1.08)+weave;
        stripe=mix(stripe,mix(white,sleeveColor,.37),.68*seam(shoulder,.0035)*step(1.29,y));
        if(x<.118) stripe=mix(stripe,sleeveColor,seam(neck+.006,.009));
        if(x>.215)stripe=mix(stripe,mix(white,sleeveColor,.5),.67*seam(cuff-.015,.004));
        stripe*=1.-.083*seam(y-.952,.005);
        vec3 bare=mix(skin,albedo,smoothstep(.2,.32,contrast)*(1.-smoothstep(1.48,1.53,y)));
        color=mix(bare,stripe,cloth);
        if(cloth>.52 && x<.171) {
            color=printShirt(vec4(rest.x,1.273+(y-1.248)*1.12,z,1.),color);
        }
    }
    float light=.76+.12*n.y+.255*max(dot(n,normalize(vec3(-.5,.9,.57))),0.)+.135*max(dot(n,normalize(vec3(.6,.4,-.78))),0.);
    gl_FragColor=vec4(clamp(color*light,0.,1.),1.);
}
