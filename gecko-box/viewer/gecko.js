/* The gecko's life in the box: it plans a way round the things in there, walks it with its feet planted on the paper, stops,
   looks about, noses at the dish, rests, sleeps in the coconut.  Lengths are centimetres; the model faces +x with y up.
   Gait: a planted foot 0.64 of the stride (Russell & Higham 2009), speed gained by longer strides (Zaaf et al. 2001), the tail
   swinging with the hips (Jagnandan & Higham 2017).  Time asleep in the hide against time out: Animals/PLoS terrarium budget, sped up. */
window.Gecko=(T,model,{towel,solids,peat,hide,dish,tub,start})=>{
const V=(x=0,y=0,z=0)=>new T.Vector3(x,y,z),Q=()=>new T.Quaternion(),UP=V(0,1,0),TAU=Math.PI*2,rad=Math.PI/180;
const clamp=(x,a,b)=>x<a?a:x>b?b:x,ss=(a,b,x)=>{x=clamp((x-a)/(b-a),0,1);return x*x*(3-2*x)},wrap=a=>((a+Math.PI)%TAU+TAU)%TAU-Math.PI,rnd=(a,b)=>a+Math.random()*(b-a);
// headings are turns about y: 0 looks along +x, positive to the left (-z)
const yawOf=(x,z)=>Math.atan2(-z,x),ry=a=>Q().setFromAxisAngle(UP,a),turn=(ax,a)=>Q().setFromAxisAngle(ax,a);

// ---- the ground and what stands on it
const GX=160,GZ=120,C=.25,X0=-20,Z0=-15;
const field=(meshes,none)=>{const n=80,m=60,h=new Float32Array(n*m).fill(-1),p=V();
  for(const o of meshes){const a=o.geometry.attributes.position;for(let i=0;i<a.count;i++){p.fromBufferAttribute(a,i).applyMatrix4(o.matrixWorld).multiplyScalar(100);const x=Math.floor((p.x+20)*2),z=Math.floor((p.z+15)*2);if(x>=0&&z>=0&&x<n&&z<m){const k=z*n+x;h[k]=Math.max(h[k],p.y)}}}
  for(let k=0;k<h.length;k++)if(h[k]<0)h[k]=none;
  const blur=(s,r)=>{const o=new Float32Array(s.length);for(let z=0;z<m;z++)for(let x=0;x<n;x++){let t=0,c=0;for(let j=-r;j<=r;j++)for(let i=-r;i<=r;i++){const a=x+i,b=z+j;if(a>=0&&b>=0&&a<n&&b<m){t+=s[b*n+a];c++}}o[z*n+x]=t/c}return o};
  const at=s=>(x,z)=>{x=clamp((x+20)*2-.5,0,n-1.001);z=clamp((z+15)*2-.5,0,m-1.001);const i=x|0,j=z|0,u=x-i,v=z-j,k=j*n+i;return(s[k]*(1-u)+s[k+1]*u)*(1-v)+(s[k+n]*(1-u)+s[k+n+1]*u)*v};
  return{foot:at(h),body:at(blur(blur(h,2),2))}},ground=field(towel,.56),bed=field(peat,3.05);
const far=(()=>{const hit=new Uint8Array(GX*GZ),a=V(),b=V(),c=V(),put=(x,z)=>{x=Math.floor((x-X0)/C);z=Math.floor((z-Z0)/C);if(x>=0&&z>=0&&x<GX&&z<GZ)hit[z*GX+x]=1};
  for(const o of solids){const g=o.geometry,p=g.attributes.position,ix=g.index,n=ix?ix.count:p.count,at=(v,i)=>v.fromBufferAttribute(p,ix?ix.getX(i):i).applyMatrix4(o.matrixWorld).multiplyScalar(100);
    for(let i=0;i<n;i+=3){at(a,i);at(b,i+1);at(c,i+2);if(Math.min(a.y,b.y,c.y)>4.2)continue;const k=Math.min(80,Math.ceil(Math.max(Math.hypot(a.x-b.x,a.z-b.z),Math.hypot(a.x-c.x,a.z-c.z),Math.hypot(c.x-b.x,c.z-b.z))/.2)||1);
      for(let u=0;u<=k;u++)for(let v=0;v<=k-u;v++){const w=k-u-v;if((a.y*u+b.y*v+c.y*w)/k<4.2)put((a.x*u+b.x*v+c.x*w)/k,(a.z*u+b.z*v+c.z*w)/k)}}}
  const pts=[];for(let z=0;z<GZ;z++)for(let x=0;x<GX;x++)if(hit[z*GX+x])pts.push(x,z);
  const d=new Float32Array(GX*GZ);for(let z=0;z<GZ;z++)for(let x=0;x<GX;x++){let m=1e9;for(let i=0;i<pts.length;i+=2){const u=pts[i]-x,v=pts[i+1]-z,q=u*u+v*v;if(q<m)m=q}d[z*GX+x]=Math.sqrt(m)*C}
  return(x,z)=>{const w=Math.min(19-Math.abs(x),14-Math.abs(z)),i=clamp(Math.floor((x-X0)/C),0,GX-1),j=clamp(Math.floor((z-Z0)/C),0,GZ-1);return Math.min(w,d[j*GX+i])}})();

// ---- the damp box can be climbed: its lid from outside, the opening in the lid, the bed inside
const TOP=6.58,lx=tub.x-.1,lz=tub.z+.1,LW=8.9,LD=6.7,LR=1.35,hole=tub.hole;
const rim=(x,z,o)=>{const u=Math.abs(x-lx)-LW+LR,w=Math.abs(z-lz)-LD+LR,a=Math.max(u,0),b=Math.max(w,0),l=Math.hypot(a,b);if(o){if(l)o.set(a/l*Math.sign(x-lx),0,b/l*Math.sign(z-lz));else if(u>w)o.set(Math.sign(x-lx),0,0);else o.set(0,0,Math.sign(z-lz))}return l+Math.min(Math.max(u,w),0)-LR};
const table=(T_,x)=>{let i=0;while(i<T_.length-2&&x>T_[i+1][0])i++;const [a,b]=T_[i],[c,d]=T_[i+1];return b+(d-b)*clamp((x-a)/(c-a),0,1)};
const rise=(x,z)=>Math.max(ground.body(x,z),table([[-1.2,TOP],[0,6.4],[.9,5],[1.8,3.1],[2.9,1.3],[4,.6]],rim(x,z)));
// where a foot that wants to be at I finds its hold; m: 0 floor, 1 on or against the box, 2 inside it, 3 against the front pane
const nA=new T.Vector3(),hold=(I,m,n)=>{n.set(0,1,0);let {x,y,z}=I;
  if(m===2){x=clamp(x,3.4,17);z=clamp(z,-12,-2.9);return I.set(x,bed.foot(x,z),z)}
  if(m===3){const f=ground.foot(x,z);if(14.4-z<3.2&&y>f+1.1){n.set(0,0,-1);return I.set(x,clamp(y,f+1.6,10),14.42)}return I.set(x,f,Math.min(z,13.6))}
  if(m===1){const s=rim(x,z,nA);if(s>.05){const f=ground.foot(x,z);if(y-f<1.25||s>3.2){const p=Math.max(0,1-s);x+=nA.x*p;z+=nA.z*p;return I.set(x,ground.foot(x,z),z)}
      if(y<5.1){n.copy(nA);return I.set(x-nA.x*(s+.62),y,z-nA.z*(s+.62))}}
    const p=Math.max(0,s+.45);x-=nA.x*p;z-=nA.z*p;const u=x-hole.x,w=z-hole.z,d=Math.hypot(u,w)||1;if(d<hole.r+.4){x=hole.x+u/d*(hole.r+.4);z=hole.z+w/d*(hole.r+.4)}return I.set(x,TOP,z)}
  return I.set(x,ground.foot(x,z),z)};

// ---- the skeleton at rest
model.updateMatrixWorld(true);const B={},order=[];let lids=[],folds=null;const fold={value:0};
model.traverse(o=>{if(o.isBone){const p=V().setFromMatrixPosition(o.matrixWorld).multiplyScalar(100);B[o.name]={o,J:p,W:o.getWorldQuaternion(Q()),q:Q(),p:V(),up:o.parent.isBone?B[o.parent.name]:null,at:o.position.clone()};order.push(B[o.name])}
  if(o.morphTargetDictionary){if('closed'in o.morphTargetDictionary)lids.push(o);else if('folds'in o.morphTargetDictionary)folds=o}
  if(o.isMesh&&o.material.name==='skin'){o.material.customProgramCacheKey=()=>'skin';o.material.onBeforeCompile=s=>{s.uniforms.fold=fold;s.vertexShader='attribute vec2 uv2;varying float vCrease;\n'+s.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nvCrease=uv2.x;');s.fragmentShader='uniform float fold;varying float vCrease;\n'+s.fragmentShader.replace('#include <color_fragment>','#include <color_fragment>\ndiffuseColor.rgb*=1.-fold*vCrease*vec3(.42,.52,.56);')}}});
const root=B.hips.o.parent,rootInv=root.matrixWorld.clone().invert();
const limb=(n,J,fan,side,fore,ph)=>{J=J.map(a=>V(...a));const f=V(Math.cos(fan*rad),0,-side*Math.sin(fan*rad)),a=V().subVectors(J[1],J[0]),b=V().subVectors(J[2],J[1]);
  return{n,side,fore,ph,fan:fan*rad*side,J,ax:V().crossVectors(UP,f).normalize(),la:a.length(),lb:b.length(),F0:frame(a,V().crossVectors(a,b)).invert(),heel:V().subVectors(J[2],J[3]),up:B[n+'_upper'],lo:B[n+'_lower'],ft:B[n+'_foot'],toes:[1,2,3,4,5].map(k=>B[n+'_toe'+k]),pos:V(),yaw:0,from:V(),yaw0:0,to:V(),q:1,p:0,lift:0,curl:0}};
function frame(u,n){u=u.clone().normalize();n=n.clone().normalize();return Q().setFromRotationMatrix(new T.Matrix4().makeBasis(u,n,V().crossVectors(u,n)))}
const legs=[limb('arm_L',[[4.95,1.8,-.62],[4.35,1.62,-1.85],[5.15,.42,-2.4],[5.42,.17,-2.52]],35,1,true,.42),limb('arm_R',[[5.05,1.8,.62],[5.25,1.6,2.04],[6.15,.42,2.42],[6.4,.17,2.54]],30,-1,true,.92),
  limb('leg_L',[[-.85,1.58,-.5],[.25,1.62,-1.9],[-.55,.46,-2.6],[-.2,.17,-2.8]],40,1,false,0),limb('leg_R',[[-.95,1.58,.5],[-.55,1.58,2.05],[-1.75,.46,2.5],[-1.48,.17,2.74]],48,-1,false,.5)];

// ---- the way it goes: a line with its past and its future; the base of the neck runs along it and the body follows
let way=[],base=0;const DS=.25;// each point: x, z, height of what is underfoot, and where it is (see hold)
const pt=(s,o=V())=>{const f=(s-base)/DS,n=way.length-1,i=clamp(Math.floor(f),0,n-1),t=f-i,a=way[i],b=way[i+1];return o.set(a[0]+(b[0]-a[0])*t,a[2]+(b[2]-a[2])*t,a[1]+(b[1]-a[1])*t)};
const mode=s=>way[clamp(Math.round((s-base)/DS),0,way.length-1)][3];
const pA=V(),pB=V(),dirAt=s=>{pt(s-.5,pA);pt(s+.5,pB);return yawOf(pB.x-pA.x,pB.z-pA.z)},end=()=>base+(way.length-1)*DS;
const slope=s=>{pt(s-.6,pA);pt(s+.6,pB);return Math.atan2(pB.y-pA.y,Math.hypot(pB.x-pA.x,pB.z-pA.z)||1e-6)};
{const [x,z,a]=start,c=Math.cos(a),s=-Math.sin(a);for(let i=-120;i<=2;i++){const X=x+c*i*DS,Z=z+s*i*DS;way.push([X,Z,ground.body(X,Z),0])}base=-120*DS}
const even=(raw,D)=>{const out=[];let acc=0;for(let i=1;i<raw.length;i++){const a=raw[i-1],b=raw[i],l=Math.hypot(...[0,1,2].map(k=>(b[k]||0)-(a[k]||0)));if(!l)continue;let t=D-acc;while(t<=l){out.push(a.map((q,k)=>k===3?b[3]:q+(b[k]-q)*t/l));t+=D}acc=l-(t-D)}return out};
const add=(pts,under)=>{// corners eased, then laid on what is there
  const all=[...way.slice(-6).map(p=>[p[0],p[1]])];all.push(...even([all[all.length-1],...pts],DS));for(let k=0;k<14;k++){const c=all.map(p=>p.slice());for(let i=6;i<all.length-1;i++)for(const j of[0,1])all[i][j]=.5*c[i][j]+.25*(c[i-1][j]+c[i+1][j])}
  const last=way[way.length-1],line=under?under(all):all.map(([x,z])=>[x,z,ground.body(x,z),0]);
  if(under)for(let k=0;k<6;k++){const c=line.map(p=>p[2]);for(let i=1;i<line.length-1;i++)line[i][2]=.5*c[i]+.25*(c[i-1]+c[i+1])}
  way.push(...even([last,...line.slice(6)],DS))};
let S=0,v=0,goal=0,cruise=5;const cut=()=>{way.length=Math.min(way.length,Math.max(2,Math.floor((S-base)/DS)+2))};

// the search: short arcs, forwards, kept clear of things
const room=(x,z,m)=>m===2?Math.min(17.7-x,x-2.7,z+12.7,-2.2-z):m?9:far(x,z);
const inHide=(x,z)=>Math.hypot(x-hide.x,z-hide.z);
const plan=(x,z,a,goalFn,h,{head=1.4,wide=2.7}={})=>{const L=.9,K=[0,-.13,.13,-.27,.27],heap=[],best=new Map(),key=(x,z,a)=>(Math.floor((x+20)/.6)*64+Math.floor((z+15)/.6))*24+Math.floor((wrap(a)+Math.PI)/TAU*23.99);
  const push=n=>{let i=heap.length;heap.push(n);while(i){const p=(i-1)>>1;if(heap[p].f<=n.f)break;heap[i]=heap[p];i=p}heap[i]=n},pop=()=>{const t=heap[0],n=heap.pop();if(heap.length){let i=0;for(;;){let c=2*i+1;if(c>=heap.length)break;if(c+1<heap.length&&heap[c+1].f<heap[c].f)c++;if(heap[c].f>=n.f)break;heap[i]=heap[c];i=c}heap[i]=n}return t};
  push({x,z,a,g:0,f:h(x,z),k:0,up:null});let n,c=0;while(heap.length&&c++<16000){n=pop();const id=key(n.x,n.z,n.a);if(best.get(id)<=n.g)continue;best.set(id,n.g);if(n.up&&goalFn(n.x,n.z,n.a)){const o=[];for(;n.up;n=n.up)o.push([n.x,n.z]);return o.reverse()}
    for(const k of K){const m=n.a+k*L/2,e=n.a+k*L,X=n.x+Math.cos(m)*L,Z=n.z-Math.sin(m)*L,w=far(X,Z);if(w<Math.min(wide,far(n.x,n.z)+.02)||inHide(X,Z)<Math.min(8.4,inHide(n.x,n.z)+.02))continue;if(far(X+Math.cos(e)*4.6,Z-Math.sin(e)*4.6)<Math.min(head,far(n.x+Math.cos(n.a)*4.6,n.z-Math.sin(n.a)*4.6)+.02))continue;
      const g=n.g+L*(1+Math.abs(k)*.7+Math.abs(k-n.k)*.6+.5*Math.max(0,4-w)/4);push({x:X,z:Z,a:e,g,f:g+h(X,Z),k,up:n})}}return null};

// ---- what the body is doing, each eased towards its aim
const zero=()=>({low:0,alert:0,lid:0,gape:0,yaw:0,pitch:0,nose:0,wag:0,bow:0,dig:0}),aim=zero(),now=zero(),vel=zero();let mood=1;
let look=0,range=45,phase=.1,move=0,back=false,time=0,breath=0,calmT=0,doing='';
const spring=(k,f,dt)=>{const w=f*f;vel[k]+=((aim[k]-now[k])*w-2*f*vel[k])*dt;now[k]+=vel[k]*dt};
const bend={a:0,b:0,c:0,d:0,av:0,bv:0,cv:0,dv:0};let dodge=0,dodgeV=0,lidT=-1,blinkAt=2.5;

// ---- days: small steps strung together
const wait=(t,also)=>dt=>{also&&also(dt);return(t-=dt)<=0};
const until=f=>()=>f();
const arrive=()=>until(()=>Math.abs(S-goal)<.06&&Math.abs(v)<.3);
function*reach(goalFn,h,opt){// from here, or after backing off along its own track
  for(const b of[0,2.5,5,7.5,10,13]){const s=S-b;if(b){if(s-22<base)break;let ok=true;for(let u=5;u<15.6;u+=1.5){pt(s-u,pC);if(far(pC.x,pC.z)<(u<9?1.6:.9))ok=false}if(!ok)break}pt(s,pC);const p=plan(pC.x,pC.z,dirAt(s),goalFn,h,opt);if(!p){yield wait(.05);continue}
    if(b){aim.alert=.2;cruise=3.2;goal=s;yield arrive();yield wait(rnd(.2,.6))}
    cut();add(p);aim.alert=.25;cruise=opt&&opt.dash?rnd(11,15):pace(4.4,7.6);
    const e=end();while(goal<e-.01){// it goes in spurts
      const r=e-S;goal=r>9&&!(opt&&opt.dash)&&Math.random()<.6?S+rnd(6,r-5):e;yield arrive();if(goal<e-.01){aim.alert=rnd(0,.8);yield wait(rnd(.3,2.4)/mood);cruise=pace(3.6,8)}}
    return true}
  return false}
const pC=V();
const spot=(x,z,r=1)=>[(X,Z)=>Math.hypot(X-x,Z-z)<r,(X,Z)=>Math.max(0,Math.hypot(X-x,Z-z)-r)];
const facing=(x,z,a,b,tol=.2)=>[(X,Z,A)=>{const d=Math.hypot(x-X,z-Z);return d>a&&d<b&&Math.abs(wrap(yawOf(x-X,z-Z)-A))<tol},(X,Z)=>Math.max(0,Math.hypot(X-x,Z-z)-b)];
const chance=p=>Math.random()<p,gaze=(y,p=0)=>{look=99;aim.yaw=y*rad;aim.pitch=p*rad},free=(r=45)=>{look=0;range=r},pace=(a,b)=>rnd(a,b)*(.75+.35*mood);
function*run(to,sp){goal=to;cruise=sp;yield arrive()}
function*wander(dash){for(let i=0;i<12;i++){const x=rnd(-15,8),z=rnd(-10,11);pt(S,pC);if(far(x,z)<3.1||inHide(x,z)<9||Math.hypot(x-pC.x,z-pC.z)<7)continue;if(yield*reach(...spot(x,z),{dash}))break}doing='look';aim.alert=rnd(.1,1);yield wait(rnd(.8,4)/mood)}
function*sniff(n){for(let i=0;i<n;i++){aim.nose=rnd(.5,1);aim.yaw=rnd(-16,16)*rad;yield wait(rnd(.35,1.1));aim.nose=rnd(0,.35);yield wait(rnd(.2,.7))}aim.nose=0}
function*nose(){const g=chance(.6)?facing(dish.x,dish.z,dish.r+5.15,dish.r+5.9):facing(tub.x-tub.w,tub.z+rnd(-1,3),5.3,6,.3);if(!(yield*reach(...g,{head:.35})))return false;doing='nose';gaze(0);aim.alert=0;yield*sniff(2+rnd(0,4)|0);free();return true}
// low and slow with the tail tip going, then a rush
function*stalk(){for(let i=0;i<10;i++){const x=rnd(-14,6),z=rnd(1,11);pt(S,pC);if(far(x,z)<3.1||inHide(x,z)<9||Math.hypot(x-pC.x,z-pC.z)<9)continue;pt(S,pC);const p=plan(pC.x,pC.z,dirAt(S),...spot(x,z));if(!p){yield wait(.05);continue}
    doing='stalk';cut();add(p);const e=end();if(e-S<8)return true;aim.low=.45;gaze(0,-3);range=4;yield*run(S+(e-S)*.45,1.7);aim.wag=1;yield wait(rnd(1.2,2.6));yield*run(goal+.8,1.2);yield wait(rnd(.4,1));aim.low=.15;aim.wag=.2;yield*run(e,15);aim.wag=0;aim.nose=1;yield wait(.35);aim.nose=0;aim.low=0;yield wait(rnd(.8,2));free();return true}yield*wander();return false}
// scraping at the ground
function*dig(low=.3){doing='dig';gaze(0,-6);aim.low=low;for(let i=0;i<1+rnd(0,2.5);i++){aim.dig=1;aim.nose=.5;yield wait(rnd(1.1,2.4));aim.dig=0;yield wait(.3);aim.nose=chance(.5)?1:.1;yield wait(rnd(.5,1.2))}aim.nose=0;if(low<.5)aim.low=0;free();return true}
function*stretch(){doing='stretch';gaze(0);aim.bow=1;yield wait(rnd(1.3,2));aim.bow=0;yield wait(.9);free();return true}
function*idle(){doing='look';for(let i=0;i<1+rnd(0,3);i++){aim.alert=rnd(-.1,1);range=rnd(20,60);yield wait(rnd(1,3))}range=45;return true}
// hands up on the front pane for a look; seldom, as it is a restless animal's habit
function*rear(){if(!(yield*reach((X,Z,A)=>Z>7.4&&Z<8.6&&Math.abs(wrap(A+Math.PI/2))<.25,(X,Z)=>Math.max(0,7.4-Z),{head:.3})))return false;doing='rear';const s0=S;pt(S,pC);cut();const x=pC.x,z=pC.z;
  add([[x,z+1.5],[x,12.75]],a=>a.map(([X,Z])=>[X,Z,Math.max(ground.body(X,Z),table([[9.6,.6],[11,2],[12,4.1],[12.8,6.4]],Z)),Z>z+.4?3:0]));gaze(0,0);yield*run(end(),3.6);free(35);yield wait(rnd(1.5,3.5));gaze(0);yield*run(s0-1.5,3);cut();free();return true}
function*settle(t,inside){doing='rest';aim.alert=0;yield wait(rnd(.6,1.4));aim.low=1;range=inside?12:22;yield wait(rnd(2,5));aim.lid=.5;yield wait(rnd(1.5,4));gaze(0);const sleeps=inside||chance(.45);if(sleeps){doing='sleep';aim.lid=1}
  while(t>0){const a=Math.min(t,rnd(5,12));yield wait(a);t-=a;if(t>3&&chance(.4)){aim.lid=.45;aim.yaw=rnd(-12,12)*rad;yield wait(rnd(1,2));aim.lid=sleeps?1:.5}}
  aim.lid=.35;yield wait(1.2);aim.lid=0;free(inside?12:22);yield wait(rnd(1,3));if(chance(.45)){gaze(0);aim.low=inside?.8:.4;yield wait(.5);aim.lid=.55;aim.gape=inside===2?.45:1;yield wait(1.7);aim.gape=0;yield wait(.7);aim.lid=0}}
function*up(inside){aim.low=0;aim.alert=inside?0:.4;yield wait(rnd(.8,2));if(!inside&&chance(.5))yield*stretch();free()}
function*rest(){yield*settle(rnd(6,18),false);yield*up();return true}
function*denning(){const c=Math.cos(hide.a),s=-Math.sin(hide.a),w=chance(.5)?1:-1,at=(a,l)=>[hide.x+c*a-s*l*w,hide.z+s*a+c*l*w],[x,z]=at(12.2,0);
  if(!(yield*reach((X,Z,A)=>Math.hypot(X-x,Z-z)<1.3&&Math.abs(wrap(A-hide.a-Math.PI))<.3,(X,Z)=>Math.max(0,Math.hypot(X-x,Z-z)-1.3))))return false;
  doing='in';range=10;aim.alert=0;aim.nose=.35;yield wait(rnd(.8,1.6));
  // round the inside wall and back to the door, to lie with its nose at the sill
  cut();add([[8.8,-.1],[6.6,-.3],[4.8,-.7],[2.9,-1.7],[.6,-2.6],[-1.8,-2.2],[-2.9,0],[-1.8,2.2],[.5,2.7],[1.9,2.2]].map(p=>at(...p)));yield*run(end(),3.6);aim.nose=0;
  yield*settle(rnd(12,32),1);yield*up(1);doing='out';range=30;cut();add([[3.6,1.3],[5.4,.6],[7.2,.2],[9.5,.2],[13.5,0]].map(p=>at(...p)));yield*run(S+4.2,3.8);range=40;yield wait(rnd(1,4));if(chance(.4))yield*stretch();yield*run(end(),4.5);free();return true}
// up on the damp box; then perhaps down through its lid to the moist bed
const onLid=a=>a.map(([x,z])=>[x,z,rise(x,z),rim(x,z)<7?1:0]);
const through=inward=>a=>{let c=0,b=9;a.forEach(([x,z],i)=>{const d=Math.hypot(x-hole.x,z-hole.z);if(d<b-1e-6&&(b>1.2||d<b)){b=d;c=i}});return a.map(([x,z],i)=>{const t=(i-c)*DS*(inward?1:-1),y=bed.body(x,z);return t>2.6?[x,z,y,2]:[x,z,Math.min(rise(x,z),table([[-3.6,TOP],[-2.4,6.3],[-1,5.3],[.6,4.1],[1.9,3.25],[2.6,y]],t)),t>.2?2:1]})};
function*climb(){if(!(yield*reach((X,Z,A)=>Math.hypot(X+3.9,Z-.3)<1.1&&Math.abs(wrap(A-40*rad))<.28,(X,Z)=>Math.max(0,Math.hypot(X+3.9,Z-.3)-1.1),{head:.6})))return false;
  doing='climb';gaze(0,8);aim.alert=.5;yield wait(rnd(.8,2));aim.alert=0;gaze(0,0);cut();const inside=chance(.68);
  if(inside)add([[.2,-3.2],[3,-5.3],[6,-6.1],[9.2,-6]],onLid);else add([[.2,-3.1],[3,-4.6],[6,-3.7],[10,-3.1],[13.6,-3.2],[16.1,-5.4],[16.2,-8.8],[13.8,-11.4],[9.5,-11.3],[5.5,-9.2]],onLid);
  const top=end();yield*run(S+5.2,3.2);if(chance(.6))yield wait(rnd(.3,1.2));yield*run(Math.min(top,S+9),3.4);
  if(!inside){doing='lid';free(50);aim.alert=.8;yield wait(rnd(1,3));gaze(0);aim.alert=.1;yield*run(S+(top-S)*rnd(.4,.7),pace(4,6));free(55);aim.alert=.9;yield wait(rnd(1,3.5));if(chance(.4)){yield*settle(rnd(6,14),false);yield*up(1)}aim.alert=0;yield*run(top,pace(4,6))}
  else{yield*run(top,3.6);doing='peek';gaze(0,-4);yield*sniff(2+rnd(0,2)|0);gaze(0);
    cut();add([[11.2,-6.3],[13.2,-7.4],[15,-8.9],[15.2,-10.5],[13.2,-11],[9,-10.9],[6,-10.6],[4.7,-8.4],[5,-5.6],[7,-4.3],[8.9,-4.7]],through(true));doing='down';aim.low=.25;yield*run(S+5,2.6);aim.low=.85;yield*run(S+9,2.8);if(chance(.5)){yield*dig(.9);gaze(0)}doing='bed';yield*run(end(),3);
    yield*settle(rnd(12,30),2);aim.low=.85;gaze(0);cut();add([[11,-5.9],[13.2,-7.4],[15.3,-9.2],[15.5,-10.9],[13.3,-11.6],[9,-11.4],[5.5,-9.2]],through(false));doing='out';const n=S;yield*run(S+4.6,2.6);aim.low=.5;free(40);yield wait(rnd(1.5,4.5));
    if(chance(.3)){gaze(0);yield*run(n,2.4);yield*settle(rnd(6,14),2);aim.low=.7;yield*run(n+4.6,2.6)}gaze(0);aim.low=.2;yield*run(S+7,3.2);aim.low=0;if(chance(.5)){free(50);aim.alert=.7;yield wait(rnd(1,3));gaze(0);aim.alert=0}yield*run(end(),4)}
  // head first down the side
  doing='off';cut();add([[3.2,-7.4],[1.2,-5.5],[-1.6,-2.7],[-4.6,.4],[-7.6,3.3],[-10,5]],onLid);yield*run(S+4,3);gaze(0,-4);yield wait(rnd(.5,1.8));gaze(0);yield*run(end(),3.6);free();return true}
// what next is drawn by lot, less likely if it was done lately
const LOT=[['walk',wander,5],['dash',()=>wander(true),1.1],['nose',nose,2.6],['idle',idle,1.8],['stalk',stalk,1.3],['dig',()=>dig(),.9],['stretch',stretch,.5],['rest',rest,1.5],['den',denning,1.7],['climb',climb,2.1],['rear',rear,.3]],since={};
function*life(){yield wait(1.4);let tired=0;for(;;){if(chance(.25))mood=rnd(.65,1.35);tired+=.12;const w=LOT.map(([n,,k])=>{const s=since[n]===undefined?6:since[n];return k*(n==='walk'?1:Math.min(1,s/(n==='den'||n==='climb'||n==='rest'?6:3)))*(n==='den'||n==='rest'?.5+tired:1)});let x=Math.random()*w.reduce((a,b)=>a+b),i=0;while((x-=w[i])>0)i++;const [n,f]=LOT[me.next?LOT.findIndex(l=>l[0]===me.next):i];me.next=null;for(const k in since)since[k]++;doing=n==='dash'?'walk':n;aim.low=0;const did=yield*f();if(me.debug.log)me.debug.log.push([n,did!==false,+B.neck.p.x.toFixed(1),+B.neck.p.z.toFixed(1),Math.round(dirAt(S)/rad)]);free();if(did!==false){since[n]=0;if(n==='den'||n==='rest')tired=0}yield wait(rnd(0,.8))}}
const days=life();let step=null;

// ---- one moment
const STAY=.64,tmp=V(),tA=V(),tB=V();
const spine=['neck','chest','spine','hips'].map(n=>B[n]),tail=[1,2,3,4,5,6,7,8].map(k=>B['tail'+k]),tip=V().copy(B.tail8.J).add(V(-1.05,-.12,.45));
const LOW=[.95,.66,.64,.62],BOW=[-.95,-.75,-.1,.3],TLOW=[.55,.33,.12,0,0,0,0,0,0];
const seat=(s,y,b,o)=>{pt(s,o);o.y+=y+b;return o};
const chord=(b,A,E,a,e,extra=0)=>{// turn bone b so that its rest line A-E lies along a-e
  const rx=E.x-A.x,rz=E.z-A.z,rh=Math.hypot(rx,rz),h=Math.hypot(e.x-a.x,e.z-a.z)||1e-6,d=Math.atan2(e.y-a.y,h)-Math.atan2(E.y-A.y,rh);tmp.set(rx,0,rz).normalize().cross(UP);b.q.setFromAxisAngle(UP,wrap(yawOf(e.x-a.x,e.z-a.z)-yawOf(rx,rz))+extra).multiply(turn(tmp,d))};
const backBy=(s,p,l)=>{let u=s-l;for(let i=0;i<4;i++){pt(u,pA);u+=Math.hypot(pA.x-p.x,pA.y-p.y,pA.z-p.z)-l}return u};
// the shoulders or the hips as they will be when the neck is at s: feet are set for that, so the outer foot of a turn steps further round
const SL=[0,1,2,3].map(i=>i&&Math.hypot(spine[i].J.x-spine[i-1].J.x,spine[i].J.z-spine[i-1].J.z)),gw=[V(),V(),V(),V()],ZZ=V(0,0,1);
const girdle=(s,fore,G)=>{pt(s,gw[0]);let u=s;for(let i=1;i<(fore?2:4);i++){u=backBy(u,gw[i-1],SL[i]);pt(u,gw[i])}const a=fore?gw[1]:gw[3],b=fore?gw[0]:gw[2],h=Math.hypot(b.x-a.x,b.z-a.z);
  G.a=yawOf(b.x-a.x,b.z-a.z);G.up=Math.atan2(b.y-a.y,h);G.q.setFromAxisAngle(UP,G.a).multiply(turn(ZZ,G.up));G.p.copy(fore?b:a);G.p.y+=fore?2.15:1.75;G.m=mode(fore?s+.5:u);return G};
const newG=()=>({q:Q(),p:V(),a:0,up:0,m:0}),G1=newG(),G2=newG(),nn0=V(),OFF=(L,w)=>L.fore?V(.44,-1.98,-L.side*2.3*w):V(.55,-1.58,-L.side*2.4*w);
const home=(L,s,o,n)=>{const G=girdle(s,L.fore,G1);let yaw;for(const w of[1,.88,.76,.64,.52]){o.copy(OFF(L,w)).applyQuaternion(G.q).add(G.p);if(G.up&&G.m===1)o.addScaledVector(V(1,0,0).applyQuaternion(G.q),.25);hold(o,G.m,n);yaw=G.a+L.side*(L.fore?30:36)*rad*w;if(G.m||(far(o.x,o.z)>.75&&far(o.x+Math.cos(yaw)*.8,o.z-Math.sin(yaw)*.8)>.3))break}
  const F=ry(yaw-L.fan);if(n.y<.5)F.copy(ry(yawOf(-n.x,-n.z)+L.side*20*rad-L.fan)).premultiply(turn(V().crossVectors(n,UP).negate(),78*rad));o.addScaledVector(n,.17);return F};
for(const L of legs){L.n0=V(0,1,0);L.n1=V(0,1,0);L.F=home(L,0,L.pos,L.n1);L.Fa=L.F.clone()}
const place=b=>b.p.copy(b.J).sub(b.up.J).applyQuaternion(b.up.q).add(b.up.p);
const joints=[...Array(9)].map(()=>V()),body=[V(),V(),V(),V()],line=[V(),V(),V(),V()];
const update=dt=>{dt=clamp(dt,0,.05);time+=dt;
  if(!step||step(dt)){step=days.next().value}
  // pace
  const left=goal-S,dir=Math.sign(left),want=Math.abs(left)<.03?0:dir*Math.min(cruise/(1+2.2*Math.abs(wrap(dirAt(S+2.5)-dirAt(S-2.5)))/1.35),Math.sqrt(2*9*Math.abs(left)),.5+Math.abs(left)*4);v+=clamp(want-v,-16*dt,16*dt);S+=v*dt;if(Math.abs(goal-S)<.03&&Math.abs(v)<.6){v=0;S=goal}
  const sp=Math.abs(v),kap=Math.abs(wrap(dirAt(S+1)-dirAt(S-3.5)))/4.5,stride=clamp(2.3+.27*sp,2.3,4.6)/(1+2.1*kap)*(1-.25*clamp(now.low,0,1)),half=stride*STAY/2,hz=sp/stride;back=v<0;phase=(phase+hz*dt)%1;move+=(Math.min(1,sp/3)-move)*Math.min(1,dt*7);calmT=sp<.2?calmT+dt:0;
  if(base<S-60){const n=Math.floor((S-45-base)/DS);way.splice(0,n);base+=n*DS}
  // glances
  if(look<90&&(look-=dt)<=0){const walk=sp>1;look=walk?rnd(.8,2):rnd(.7,2.6);aim.yaw=rnd(-1,1)*range*(walk?.35:1)*rad;aim.pitch=rnd(-6,walk?4:13)*rad}
  spring('yaw',now.low>.5?5:8,dt);spring('pitch',7,dt);spring('low',2.6,dt);spring('alert',4,dt);spring('nose',7,dt);spring('wag',4,dt);spring('bow',3,dt);spring('dig',9,dt);
  now.gape+=clamp(aim.gape-now.gape,-dt/.55,dt/1.1);const gape=ss(0,1,now.gape);
  if(aim.lid<.3&&(blinkAt-=dt)<=0){blinkAt=rnd(3.5,8);lidT=.2}lidT-=dt;const lid=lidT>0?1:aim.lid,quick=lidT>-.3&&aim.lid<.3?1:.22;now.lid+=clamp(lid-now.lid,-dt/.2*quick,dt/.13*quick);
  for(const o of lids){const d=o.morphTargetDictionary,w=o.morphTargetInfluences,k=now.lid;w[d.half]=k<.5?k*2:2-k*2;w[d.closed]=k<.5?0:k*2-1}
  // trunk along the way, then its own sway about that line
  const w=TAU*phase,c=ph=>Math.cos(w-TAU*ph),low=clamp(now.low,0,1),al=now.alert,step_=(.10+.05*Math.cos(2*w))*move;let s=S;
  body.forEach((p,i)=>{if(i)s=backBy(s,line[i-1],SL[i]);pt(s,line[i]);seat(s,spine[i].J.y,step_-LOW[i]*low+al*[.55,.36,.1,-.05][i]+now.bow*BOW[i],p);if(mode(s)===2)p.y=Math.min(p.y,4.3+4*ss(2.5,.4,Math.hypot(p.x-hole.x,p.z-hole.z))/* the lid is just over its back */);p.s=s});
  const sway=move*rad*clamp((room(body[2].x,body[2].z,mode(body[2].s))-1.6)/1.2,.35,1)*(back?.6:1),yh=-11*c(0)*sway,yc=-9*c(.42)*sway;
  chord(B.hips,B.hips.J,B.spine.J,body[3],body[2],yh);chord(B.spine,B.spine.J,B.chest.J,body[2],body[1],(yh+yc)/2);chord(B.chest,B.chest.J,B.neck.J,body[1],body[0],yc);
  B.hips.p.copy(body[3]);let ox=0,oz=0;for(const [i,b] of[[2,B.spine],[1,B.chest],[0,B.neck]]){place(b);ox+=body[i].x-b.p.x;oz+=body[i].z-b.p.z}B.hips.p.x+=ox/4;B.hips.p.z+=oz/4;for(const n of['spine','chest','neck'])place(B[n]);
  // neck and head lead into the bend and look where they like
  const a0=yawOf(body[0].x-body[1].x,body[0].z-body[1].z),lead=back?0:1,ease=(k,to)=>{const w=81;bend[k+'v']+=((to-bend[k])*w-18*bend[k+'v'])*dt;return bend[k]+=bend[k+'v']*dt},n1=ease('a',clamp(wrap(dirAt(S+1.5*lead)-a0),-.6,.6)),n2=ease('b',clamp(wrap(dirAt(S+3.5*lead)-a0),-.9,.9)),ny=clamp(n1+now.yaw*.45,-.7,.7),hy=clamp(n2+now.yaw,-1.05,1.05);
  // it does not put its nose through things: turn aside just enough
  const mS=mode(S),clear=h=>{if(mS===1||mS===3||mode(S+4)!==mS)return 1;const x=B.head.p.x,z=B.head.p.z,c=Math.cos(a0+h),s_=-Math.sin(a0+h);return Math.min(room(x+c*3.5,z+s_*3.5,mS)-.45,room(x+c*2.2,z+s_*2.2,mS)-1.1)};let turnBy=0,bestC=-9;for(const o of[0,.12,-.12,.25,-.25,.4,-.4,.6,-.6,.85,-.85,1.1,-1.1]){if(Math.abs(hy+o)>1.2)continue;const q=clear(hy+o);if(q>=0){turnBy=o;break}if(q>bestC+.05){bestC=q;turnBy=o}}
  dodgeV+=((turnBy-dodge)*100-20*dodgeV)*dt;dodge+=dodgeV*dt;
  const lift=(21*gape)*rad,p1=ease('c',clamp(slope(S+1.2),-1,1.05)),p2=ease('d',clamp(slope(S+3),-1.05,1.1)),np=al*7*rad+now.pitch*.35-low*13*rad-now.nose*13*rad+lift+p1+now.bow*14*rad,hp=now.pitch-low*4*rad-now.nose*20*rad+al*2*rad+lift-7*rad*gape+p2+now.bow*24*rad;
  const Z=V(0,0,1);B.neck.q.setFromAxisAngle(UP,a0+ny+dodge*.5-4*rad*c(.45)*move*.6).multiply(turn(Z,np));B.head.q.setFromAxisAngle(UP,a0+hy+dodge-1.5*rad*c(.5)*move).multiply(turn(Z,hp));
  B.jaw.q.copy(B.head.q).multiply(turn(Z,-49*rad*gape));B.throat.q.copy(B.head.q);B.gular.q.copy(B.jaw.q);B.breath.q.copy(B.spine.q);
  // tail: trails along the way with a wave, quieter where there is no room
  place(tail[0]);joints[0].copy(tail[0].p);let ts=body[3].s-(.8);for(let i=0;i<8;i++){const A=tail[i].J,E=i<7?tail[i+1].J:tip,l=Math.hypot(E.x-A.x,E.z-A.z);place(tail[i]);const a=tail[i].p;ts-=l;seat(ts,E.y,.03-TLOW[i]*low,joints[i+1]);
    const space=clamp((room(joints[i+1].x,joints[i+1].z,mode(ts))-1.1)/1.8,.12,1),amp=((11+1.6*i)*move*Math.cos(w-.42*(i+1))+(1-move)*(1-low*.7)*1.1*i*Math.sin(time*1.05-.45*i)+now.wag*2.6*i**1.25*Math.sin(time*6.2-.75*i))*rad*space;chord(tail[i],A,E,a,joints[i+1],0);tail[i].q.premultiply(ry(-amp))}
  // feet: planted until the body has passed over them, then lifted clear and set down ahead of where the body will be
  for(const L of legs){const g=B[L.fore?'chest':'hips'],hip=L.up.p.copy(L.J[0]).sub(g.J).applyQuaternion(g.q).add(g.p),p=(phase-L.ph+2)%1,D=back?-1:1;
    if(L.fore&&now.dig>.4){// scraping: one hand, then the other
      const F=home(L,S,L.to,L.n1),c=TAU*(time*2.3+(L.side>0?0:.5));L.to.add(V(.75*Math.cos(c)+.35,Math.max(0,-Math.sin(c))*.75,L.side*.5).applyQuaternion(ry(G1.a)));const k=Math.min(1,dt*20);L.pos.lerp(L.to,k);L.F.slerp(F,k);L.lift+=(-.5*Math.max(0,-Math.sin(c))-L.lift)*k;L.curl=0;L.q=1;L.dug=true}
    else{if(L.q>=1){const mate=legs.find(o=>o!==L&&o.fore===L.fore),G=girdle(S,L.fore,G2),rel=tB.copy(L.pos).sub(G.p).applyQuaternion(G.q.clone().invert()).sub(OFF(L,1)),x=rel.x*D,off=Math.abs(rel.z);let go=sp>.3&&L.p<STAY&&p>=STAY;
      if(!go&&(mate.q>=1||mate.q>.7)&&((sp>.3&&(x<-half-.55||L.gap>.01))||(calmT>.35&&low<.3&&(L.dug||L.gap>.05||Math.abs(x)>1.4||off>1.2))))go=true;
      if(go){L.q=0;L.dug=false;L.from.copy(L.pos);L.Fa.copy(L.F);L.n0.copy(L.n1)}
      const pr=clamp((half-x)/(2*half),0,1),k=move*(back?0:ss(.62,1,pr));L.lift+=clamp(42*rad*k-L.lift,-dt*9,dt*9);L.curl*=1-Math.min(1,dt*18)}
    if(L.q<1){const T_=(1-STAY)/Math.max(hz,1.15),m=Math.min(1,sp/2.5);const fix=L.q>0&&(L.held===1||L.held===3);L.q=Math.min(1,L.q+dt/T_);const q=L.q;if(!fix){L.Fb=home(L,clamp(S+D*half*m+v*(1-q)*T_,base+30,1e9),L.to,L.n1);L.held=G1.m}/* a hold on the box is chosen once */const F=L.Fb,e=ss(-.12,1,q),e0=ss(-.12,1,0),k=(e-e0)/(1-e0),far_=L.from.distanceTo(L.to),u=(.5+.12*Math.min(3,far_))*Math.sin(Math.PI*q**.85)*(.6+.4*m)*(1-.3*low);
      L.pos.lerpVectors(L.from,L.to,k).addScaledVector(nn0.copy(L.n0).add(L.n1).normalize(),u);L.F.copy(L.Fa).slerp(F,k);
      const a=42*rad*move*(back?0:1)*(1-ss(0,.75,q))-12*rad*Math.sin(Math.PI*q)*q;L.lift+=clamp(a-L.lift,-dt*9,dt*9);L.curl=38*rad*Math.sin(Math.PI*Math.min(1,q*1.25))-10*rad*ss(.6,.85,q)*ss(1,.85,q)}}
    L.p=p;
    // two-bone reach, elbow back and knee forward, both out flatter as the body sinks
    const F=L.F,wr=tA.copy(L.heel).applyQuaternion(turn(L.ax,L.lift)).applyQuaternion(F).add(L.pos),Sh=L.up.p,d3=tB.subVectors(wr,Sh);let d=d3.length();const u=d3.clone().divideScalar(d),most=(L.la+L.lb)*.985;
    // the shoulder blade slides a little before the reach runs out
    const slide=clamp(d-most+.12,0,L.fore?.42:.3);L.slide=(L.slide||0)+(slide-(L.slide||0))*Math.min(1,dt*30);Sh.addScaledVector(u,L.slide);d=clamp(wr.distanceTo(Sh),Math.abs(L.la-L.lb)+.05,most);
    const ca=(L.la**2+d*d-L.lb**2)/(2*L.la*d),ga=L.fore?a0:yawOf(body[2].x-body[3].x,body[2].z-body[3].z),pl=(L.fore?V(-.75,.75-.5*low,-.65*L.side):V(.8,.5-.25*low,-.75*L.side)).applyQuaternion(Q().setFromAxisAngle(UP,ga).multiply(turn(ZZ,L.fore?slope(S-1):slope(body[3].s))));pl.addScaledVector(u,-pl.dot(u)).normalize();if(L.bd){L.bd.addScaledVector(u,-L.bd.dot(u)).normalize();const g=Math.atan2(V().crossVectors(L.bd,pl).dot(u),L.bd.dot(pl));pl.copy(L.bd.applyAxisAngle(u,clamp(g*Math.min(1,dt*18),-dt*7,dt*7)))}else L.bd=pl.clone();
    const el=V().copy(Sh).addScaledVector(u,L.la*ca).addScaledVector(pl,L.la*Math.sqrt(Math.max(0,1-ca*ca))),wq=V().copy(Sh).addScaledVector(u,d),a=V().subVectors(el,Sh),b=V().subVectors(wq,el),nn=V().crossVectors(a,b);L.gap=wq.distanceTo(wr);L.sh=Sh;
    L.up.q.copy(frame(a,nn)).multiply(L.F0);L.lo.q.copy(frame(b,nn)).multiply(L.F1||(L.F1=frame(V().subVectors(L.J[2],L.J[1]),V().crossVectors(V().subVectors(L.J[1],L.J[0]),V().subVectors(L.J[2],L.J[1]))).invert()));L.ft.q.copy(F).multiply(turn(L.ax,L.lift));for(const t of L.toes)t.q.copy(F).multiply(turn(L.ax,L.curl))}
  // into the bones
  breath+=dt*(aim.lid>.9?.38:.62);const swell=1+.035*(.5-.5*Math.cos(TAU*breath));B.breath.o.scale.set(swell,1,swell);
  for(const b of order){b.o.quaternion.copy(b.q).multiply(b.W);if(b.up)b.o.quaternion.premultiply(Q().copy(b.up.q).multiply(b.up.W).invert())}
  for(const L of legs){const b=L.up;b.o.position.copy(b.p).sub(b.up.p).applyQuaternion(Q().copy(b.up.q).multiply(b.up.W).invert()).multiplyScalar(.01)}
  B.hips.o.position.copy(B.hips.p).multiplyScalar(.01).applyMatrix4(rootInv);
  for(const n of['throat','gular']){const b=B[n];b.o.position.copy(b.at);if(gape>0)b.o.position.add(V(0,-.0074*gape,0).applyQuaternion(B.head.q).applyQuaternion(Q().copy(b.up.q).multiply(b.up.W).invert()))}
  if(folds)folds.morphTargetInfluences[folds.morphTargetDictionary.folds]=fold.value=gape;
  me.pos.copy(B.spine.p).lerp(B.neck.p,.45).multiplyScalar(.01);me.moving=sp>.1||legs.some(L=>L.q<1);me.doing=doing};
const me={next:null,update,pos:V(),moving:false,doing:'',debug:{log:null,mode,B,legs,far,ground,now,aim,body,tail,joints,get S(){return S},get v(){return v},get goal(){return goal}}};
update(0);return me};
