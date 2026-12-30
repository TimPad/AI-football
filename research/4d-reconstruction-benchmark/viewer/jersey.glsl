// Vars in mesh bind space: the print deforms with the jersey and goes
// through the same depth and visibility tests as its fabric.
uniform float shirt;
uniform sampler2D shirtName;
uniform bool hasName;
float stripeDistance(vec2 p,vec2 a,vec2 b){
 vec2 v=b-a;
 vec2 d=p-a-v*clamp(dot(p-a,v)/dot(v,v),0.,1.);
 return max(max(abs(d.x),abs(d.y)),.75*(abs(d.x)+abs(d.y)));
}
float glyph(vec2 p, float n){
 vec2 a=vec2(-.221,.425), b=vec2(.221,.425), c=vec2(-.221,0.),d=vec2(.221,0.);
 vec2 e=vec2(-.221,-.425), f=vec2(.221,-.425);
 if(n==1.)return min(stripeDistance(p,vec2(.035,.425),vec2(.035,-.425)),
                     stripeDistance(p,vec2(-.125,.31),vec2(.035,.425)));
 float dist=1.;
 if(n!=4.)dist=min(dist,stripeDistance(p,a,b));
 if(n!=0. && n!=7.)dist=min(dist,stripeDistance(p,c,d));
 if(n!=4. && n!=7.)dist=min(dist,stripeDistance(p,e,f));
 if(n!=2. && n!=3. && n!=7.)dist=min(dist,stripeDistance(p,a,c));
 if(n!=5. && n!=6.)dist=min(dist,stripeDistance(p,b,d));
 if(n==0. || n==2. || n==6. || n==8.)dist=min(dist,stripeDistance(p,c,e));
 if(n!=2.)dist=min(dist,stripeDistance(p,d,f));
 return dist;
}
vec3 printShirt(vec4 bind, vec3 tint){
 // Decimal prefix 1 preserves leading zeros. Unassigned shirts use 0.
 if(shirt<10. || abs(bind.w-1.)>.3 || bind.z>-.044 || abs(bind.x)>.167) return tint;
 if(hasName && bind.y>1.38 && bind.y<1.453){
  vec2 uv=vec2(.5-bind.x/.334,(bind.y-1.38)/.073);
  vec4 ink=texture2D(shirtName,uv);
  return ink.rgb+tint*(1.-ink.a);
 }
 float count=shirt<100.?1.:shirt<1000.?2.:3.;
 vec2 p=vec2(-bind.x,bind.y-1.273)/(count>2.?.144:.205);
 float dist=1.;
 for(int i=0;i<3;i++){
  if(float(i)>=count)break;
  float x=.69*(.5*(count-1.)-float(i));
  float digit=mod(floor(shirt/(i==0?1.:i==1?10.:100.)),10.);
  dist=min(dist,glyph(p-vec2(x,0.),digit));
 }
 float ink=1.-smoothstep(.068,.087,dist);
 float border=1.-smoothstep(.099,.121,dist);
 return mix(tint,mix(vec3(.028,.057,.105),vec3(.97,.975,.98),ink),border);
}
