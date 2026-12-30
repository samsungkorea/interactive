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

// ---- the damp box and the dish: climbed over, stood on, never passed through
const TOP=6.58,LOWER=5.9,lx=tub.x-.1,lz=tub.z+.1,LW=8.9,LD=6.7,LR=1.35,hole=tub.hole;
const rim=(x,z,o)=>{const u=Math.abs(x-lx)-LW+LR,w=Math.abs(z-lz)-LD+LR,a=Math.max(u,0),b=Math.max(w,0),l=Math.hypot(a,b);if(o){if(l)o.set(a/l*Math.sign(x-lx),0,b/l*Math.sign(z-lz));else if(u>w)o.set(Math.sign(x-lx),0,0);else o.set(0,0,Math.sign(z-lz))}return l+Math.min(Math.max(u,w),0)-LR};
const table=(T_,x)=>{let i=0;while(i<T_.length-2&&x>T_[i+1][0])i++;const [a,b]=T_[i],[c,d]=T_[i+1];return b+(d-b)*clamp((x-a)/(c-a),0,1)};
const BOWL=[[0,.99],[1.5,1.09],[2.5,1.3],[3,1.5],[3.5,1.85],[4,2.35],[4.35,2.57],[4.5,2.55]],inBowl=(x,z)=>Math.hypot(x-dish.x,z-dish.z);
const RISE=[[-2,TOP],[-.6,TOP],[.4,6.3],[1.2,5.1],[2,3.3],[3,1.5],[4.2,.6]],OVER=[[0,1.35],[2.6,1.7],[4.2,2.45],[5,2.2],[6,1.3],[7.4,.5]];
// the height the body is carried over
const under=(x,z)=>Math.max(ground.body(x,z),table(RISE,rim(x,z)),table(OVER,inBowl(x,z)));
const roomIn=(x,z)=>Math.min(17.75-x,x-2.65,z+12.75,-2.1-z),atHole=(x,z)=>Math.hypot(x-hole.x,z-hole.z);
// how far a point is from anything solid; layer 2 is inside the box
const prism=(a,b)=>Math.hypot(Math.max(a,0),Math.max(b,0))+Math.min(Math.max(a,b),0);
const solid=(x,y,z,layer,thick=0)=>{const o=rim(x,z),h=atHole(x,z);let d=prism(Math.max(o,hole.r-h),Math.abs(y-(TOP+LOWER)/2)-(TOP-LOWER)/2-(thick&&h<4.4?1:0));
  if(layer===4)return Math.min(d,prism(o+.62,y-6),husk(x,y,z),wall(x,z),y-ground.foot(x,z));
  if(layer===2)return Math.min(d,h<4.4&&y>5?9:roomIn(x,z),y-bed.foot(x,z));
  if(h>hole.r+.6)d=Math.min(d,prism(o+.62,y-6));const q=inBowl(x,z);if(q<8)d=Math.min(d,q<4.4?(y-table(BOWL,q))*.85:Math.hypot(q-4.4,Math.max(0,y-2.5)));
  if(inHide(x,z)<8.5)d=Math.min(d,far(x,z));return Math.min(d,y-ground.foot(x,z))};
// the coconut from outside: its radius from the middle of its foot, by elevation; the doorway is a gap low on one side
const HUSK=[[0,5.9],[.2,6.25],[.33,6.65],[.46,7.05],[.6,7.5],[.72,7.9],[.85,8.25],[.98,8.45],[1.11,8.6],[1.24,8.75],[1.57,8.85]],HY=.5;
const DOME=[[0,9.35],[2,9.05],[3.3,8.4],[4.5,7.4],[5.6,6.2],[6.8,4.8],[8,3.1],[9.2,1.6],[10.6,.56]],wall=(x,z)=>Math.min(19-Math.abs(x),14-Math.abs(z));
const husk=(x,y,z)=>{const u=x-hide.x,w=z-hide.z,h=y-HY,l=Math.hypot(u,h,w);return(l-table(HUSK,Math.asin(clamp(h/(l||1),0,1))))*.93};
const doorway=(x,z)=>Math.abs(wrap(yawOf(x-hide.x,z-hide.z)-hide.a));
const gN=new T.Vector3(),grad=(x,y,z,m,k)=>gN.set(solid(x+.08,y,z,m,k)-solid(x-.08,y,z,m,k),solid(x,y+.08,z,m,k)-solid(x,y-.08,z,m,k),solid(x,y,z+.08,m,k)-solid(x,y,z-.08,m,k)).normalize();
// what a foot could take hold of near I, and which of it the leg can really reach from the joint J
let hind=false;const HU=2.5;const nA=new T.Vector3(),cand=[],toe=new T.Vector3();const hold=(I,m,n,J,reach,climb)=>{cand.length=0;const put=(x,y,z,nx,ny,nz,w)=>cand.push([x,y,z,nx,ny,nz,w]);const {x,y,z}=I;
  if(m===2){const X=clamp(x,3.5,16.9),Z=clamp(z,-11.9,-3);put(X,bed.foot(X,Z),Z,0,1,0,0);if(atHole(x,z)<5&&y>4.6){const u=x-hole.x,w=z-hole.z,d=Math.hypot(u,w)||1,k=hole.r+.45;put(hole.x+u/d*k,TOP,hole.z+w/d*k,0,1,0,.2)}}
  else if(m===4){const u=x-hide.x,w=z-hide.z,l=Math.hypot(u,w)||.01,a=u/l,b=w/l,e0=Math.atan2(y-HY,l),out=(E)=>[table(HUSK,E)*Math.cos(E),HY+table(HUSK,E)*Math.sin(E)];
    if(l>5.8){const R=Math.max(l,7.1);put(hide.x+a*R,ground.foot(hide.x+a*R,hide.z+b*R),hide.z+b*R,0,1,0,0)}
    for(const k of[-.36,-.24,-.12,0,.12,.24,.36]){const E=clamp(e0+k,.24,1.5);if(E<.8&&doorway(x,z)<.66&&(k<.36||cand.length))continue;const [r0,y0]=out(E<.8&&doorway(x,z)<.66?.86:E),[r1,y1]=out(E-.06),[r2,y2]=out(E+.06),g=Math.hypot(r2-r1,y2-y1);put(hide.x+a*r0,y0,hide.z+b*r0,a*(y2-y1)/g,(r1-r2)/g,b*(y2-y1)/g,.05)}}
  else if(m===3){put(x,ground.foot(x,z),Math.min(z,13.6),0,1,0,0);if(z>10)for(const k of[-1.2,0,1.2]){const Y=clamp(y+k,2.2,11);put(x,Y,14.42,0,0,-1,.3)}}
  else{const s=rim(x,z,nA),a=nA.x,b=nA.z,p=Math.max(0,(climb?.9:.5)-s),X=x+a*p,Z=z+b*p,q=inBowl(X,Z)||.01,u=(X-dish.x)/q,w=(Z-dish.z)/q;
    if(s>-2.6){if(q<4.2){const Q_=Math.min(q,2.4),X=dish.x+u*Q_,Z=dish.z+w*Q_,out=clamp(u*toe.x+w*toe.z,-1,1),A=Q_-1+Math.max(0,out),B_=Q_+1+.6*Math.max(0,out),hA=table(BOWL,Math.max(0,A)),e=(table(BOWL,B_)-hA)/(B_-A),h=hA+e*(Q_-A)+.05,l=Math.hypot(1,e);put(X,h,Z,-u*e/l,1/l,-w*e/l,0)}else if(q>5.1)put(X,ground.foot(X,Z),Z,0,1,0,0);
      if(q>2.6&&q<6.4){put(dish.x+u*4.3,2.56,dish.z+w*4.3,0,1,0,.1);const e=dish.x+u*5.2,f=dish.z+w*5.2;if(rim(e,f)>.3)put(e,ground.foot(e,f),f,0,1,0,.1)}}
    if(s<4.5){for(const k of[.2,1.1,1.9]){const g=Math.max(0,s+k);let X=x-a*g,Z=z-b*g;const c=X-hole.x,d=Z-hole.z,l=Math.hypot(c,d)||1,o=hole.r+.45;if(l<o){X=hole.x+c/l*o;Z=hole.z+d/l*o}put(X,TOP,Z,0,1,0,0);if(s<-.5)break}
      if(climb&&s>-1.5)for(const Y of[2,2.6,3.2,3.9])put(x-a*(s+.56+(6-Y)*.17),Y,z-b*(s+.56+(6-Y)*.17),a*.985,-.17,b*.985,.45)}}
  let best=1e9,k=0;cand.forEach((c,i)=>{const e=Math.hypot(c[0]-x,c[1]-y,c[2]-z)+c[6]+(J?6*Math.max(0,Math.hypot(c[0]+c[3]*.4-J.x,c[1]+c[4]*.4-J.y,c[2]+c[5]*.4-J.z)-reach)+5*Math.max(0,reach*.7-Math.hypot(c[0]+c[3]*.3-J.x,c[1]+c[4]*.3-J.y,c[2]+c[5]*.3-J.z)):0)+(J&&hind&&c[4]>.7&&rim(J.x,J.z)>-.3?HU*Math.max(0,c[1]+.8-J.y):0)+(m!==2&&m!==4&&farC(c[0],c[2])<.7?3*(.7-farC(c[0],c[2])):0);if(e<best){best=e;k=i}});
  const c=cand[k];n.set(c[3],c[4],c[5]);return I.set(c[0],c[1],c[2])};
const farC=(x,z)=>far(x,z),far0=far;

// ---- the skeleton at rest
model.updateMatrixWorld(true);const B={},order=[];let lids=[],folds=null;const fold={value:0};
model.traverse(o=>{if(o.isBone){const p=V().setFromMatrixPosition(o.matrixWorld).multiplyScalar(100);B[o.name]={o,J:p,W:o.getWorldQuaternion(Q()),q:Q(),p:V(),up:o.parent.isBone?B[o.parent.name]:null,at:o.position.clone()};order.push(B[o.name])}
  if(o.morphTargetDictionary){if('closed'in o.morphTargetDictionary)lids.push(o);else if('folds'in o.morphTargetDictionary)folds=o}
  if(o.isMesh&&o.material.name==='skin'){o.material.customProgramCacheKey=()=>'skin';o.material.onBeforeCompile=s=>{s.uniforms.fold=fold;s.vertexShader='attribute vec2 uv2;varying float vCrease;\n'+s.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\nvCrease=uv2.x;');s.fragmentShader='uniform float fold;varying float vCrease;\n'+s.fragmentShader.replace('#include <color_fragment>','#include <color_fragment>\ndiffuseColor.rgb*=1.-fold*vCrease*vec3(.42,.52,.56);')}}});
// how thick the tail is along each bone and how far each toe reaches, taken from the skin itself
const fat=[],toeTip={};model.traverse(o=>{if(!o.isSkinnedMesh||o.material.name!=='skin')return;const g=o.geometry.attributes,p=V(),nm=o.skeleton.bones.map(b=>b.name),far_={},rs=[...Array(8)].map(()=>[]);
  for(let i=0;i<g.position.count;i+=2){let k=0;for(let j=1;j<4;j++)if(g.skinWeight.array[i*4+j]>g.skinWeight.array[i*4+k])k=j;const n=nm[g.skinIndex.array[i*4+k]];if(!/^tail|_toe/.test(n))continue;p.fromBufferAttribute(g.position,i).applyMatrix4(o.matrixWorld).multiplyScalar(100);
    if(n[0]==='t'){const b=+n[4],A=B[n].J,E=B['tail'+(b+1)]?B['tail'+(b+1)].J:V(A.x-1.15,A.y-.12,A.z-.55),d=V().subVectors(E,A),f=clamp(p.clone().sub(A).dot(d)/d.lengthSq(),0,1);rs[b-1].push(p.distanceTo(d.multiplyScalar(f).add(A)))}
    else{const d=p.distanceTo(B[n].J);if(d>(far_[n]||0)){far_[n]=d;toeTip[n]=p.clone().sub(B[n].J)}}}
  rs.forEach((a,i)=>{a.sort((x,y)=>x-y);fat[i]=a[a.length*.93|0]})});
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
{const [x,z,a]=start,c=Math.cos(a),s=-Math.sin(a);for(let i=-120;i<=2;i++){const X=x+c*i*DS,Z=z+s*i*DS;way.push([X,Z,under(X,Z),0])}base=-120*DS}
const even=(raw,D)=>{const out=[];let acc=0;for(let i=1;i<raw.length;i++){const a=raw[i-1],b=raw[i],l=Math.hypot(...[0,1,2].map(k=>(b[k]||0)-(a[k]||0)));if(!l)continue;let t=D-acc;while(t<=l){out.push(a.map((q,k)=>k===3?b[3]:q+(b[k]-q)*t/l));t+=D}acc=l-(t-D)}return out};
const flat=a=>a.map(([x,z])=>[x,z,under(x,z),0]);
const over=a=>{const o=flat(a),r=a.map(([x,z])=>inHide(x,z));for(let i=0;i<o.length;){if(r[i]>=10.7){i++;continue}let j=i,m=9e9;while(j<o.length&&r[j]<10.7)m=Math.min(m,r[j++]);if(m<7||(i<7&&way[way.length-1][3]===4))for(let k=i;k<j;k++){o[k][2]=Math.max(o[k][2],table(DOME,r[k]));o[k][3]=4}i=j}return o};
const add=(pts,laid)=>{// corners eased, then laid on what is there
  const all=[...way.slice(-6).map(p=>[p[0],p[1]])];all.push(...even([all[all.length-1],...pts],DS));for(let k=0;k<14;k++){const c=all.map(p=>p.slice());for(let i=6;i<all.length-1;i++)for(const j of[0,1])all[i][j]=.5*c[i][j]+.25*(c[i-1][j]+c[i+1][j])}
  const last=way[way.length-1],line=(laid||flat)(all);
  for(let k=0;k<5;k++){const c=line.map(p=>p[2]);for(let i=1;i<line.length-1;i++)line[i][2]=.5*c[i]+.25*(c[i-1]+c[i+1])}
  way.push(...even([last,...line.slice(6)],DS))};
let S=0,v=0,goal=0,cruise=5;const cut=()=>{way.length=Math.min(way.length,Math.max(2,Math.floor((S-base)/DS)+2))};

// the search: short arcs, forwards, kept clear of things
const room=(x,z,m)=>m===2?roomIn(x,z):m?9:far(x,z);
const inHide=(x,z)=>Math.hypot(x-hide.x,z-hide.z);
// It thinks for a few moments; the ground costs differently each time, so no two ways are alike.
let nimble=false;
function*plan(x,z,a,layer,goalFn,h,{wild=1}={}){const L=.9,heap=[],best=new Map(),sx=rnd(0,99),sz=rnd(0,99),whim=(x,z)=>1+wild*(1+Math.sin(x*.55+sx)*Math.sin(z*.6+sz)+.6*Math.sin(x*.23+z*.31+sx));
  const key=(x,z,a)=>(Math.floor((x+20)/.6)*64+Math.floor((z+15)/.6))*24+Math.floor((wrap(a)+Math.PI)/TAU*23.99);
  const push=n=>{let i=heap.length;heap.push(n);while(i){const p=(i-1)>>1;if(heap[p].f<=n.f)break;heap[i]=heap[p];i=p}heap[i]=n},pop=()=>{const t=heap[0],n=heap.pop();if(heap.length){let i=0;for(;;){let c=2*i+1;if(c>=heap.length)break;if(c+1<heap.length&&heap[c+1].f<heap[c].f)c++;if(heap[c].f>=n.f)break;heap[i]=heap[c];i=c}heap[i]=n}return t};
  // how badly a stance offends: 0 is fine, otherwise it may only get better
  const amiss=(X,Z,A)=>{const c=Math.cos(A),s=-Math.sin(A),hx=X+c*4.6,hz=Z+s*4.6;const far=layer===4?wall:far0,rh=inHide(X,Z);if(layer===2)return Math.max(0,1.75-roomIn(X,Z))+Math.max(0,.45-roomIn(hx,hz))+Math.max(0,1.1-roomIn(X+c*2.6,Z+s*2.6));
    const den=layer!==4&&rh<8.6;let e=Math.max(0,(den?1.45:2.6)-far(X,Z))+Math.max(0,(den||layer!==4&&inHide(hx,hz)<8.6?.45:1.1)-far(hx,hz));const o=rim(X,Z,nA),al=Math.abs(c*nA.x+s*nA.z);if(o>-1.6&&o<4.6)e+=o>3&&rim(hx,hz)>1?0:Math.max(0,.84-al)*2;else if(o>=4.6&&o<6.5&&rim(hx,hz)<1)e+=Math.max(0,.7-al)*2;
    if(layer===4&&rh>4.2&&rh<10.8&&!(rh>9.1&&inHide(hx,hz)>7.6)){e+=Math.max(0,.86-Math.abs(c*(X-hide.x)+s*(Z-hide.z))/rh)*2+Math.max(0,.8-doorway(X,Z))*2}return e};
  push({x,z,a,g:0,f:h(x,z),k:0,e:amiss(x,z,a),up:null});let n,c=0;while(heap.length&&c++<60000){if(c%1500===0)yield wait(0);n=pop();const id=key(n.x,n.z,n.a);if(best.get(id)<=n.g)continue;best.set(id,n.g);if(n.up&&n.e<.02&&goalFn(n.x,n.z,n.a)){const o=[];for(;n.up;n=n.up)o.push([n.x,n.z]);return o.reverse()}
    const tight=layer===2||inHide(n.x,n.z)<9;for(const k of nimble&&layer!==2?[0,-.2,.2,-.42,.42]:layer===2?[0,-.22,.22,-.5,.5]:tight?[0,-.15,.15,-.32,.32]:[0,-.1,.1,-.2,.2]){const m=n.a+k*L/2,X=n.x+Math.cos(m)*L,Z=n.z-Math.sin(m)*L,A=n.a+k*L,e=amiss(X,Z,A);if(e>.02&&e>=n.e+.015)continue;
      const g=n.g+L*(whim(X,Z)+Math.abs(k)*.7+Math.abs(k-n.k)*.6)+e+(layer===2?0:5*Math.max(0,3.4-atHole(X,Z)));push({x:X,z:Z,a:A,g,f:g+1.9*h(X,Z),k,e,up:n})}}return null}

// ---- what the body is doing, each eased towards its aim
const zero=()=>({low:0,alert:0,lid:0,gape:0,yaw:0,pitch:0,nose:0,wag:0,bow:0,dig:0}),aim=zero(),now=zero(),vel=zero();let mood=1,spirit=.8;
let look=0,range=45,phase=.1,move=0,back=false,time=0,breath=0,calmT=0,doing='';
const spring=(k,f,dt)=>{const w=f*f;vel[k]+=((aim[k]-now[k])*w-2*f*vel[k])*dt;now[k]+=vel[k]*dt};
const bend={a:0,b:0,c:0,d:0,av:0,bv:0,cv:0,dv:0};let lidT=-1,blinkAt=2.5;

// ---- nothing is written down beforehand: where to, which way, how fast, when to stop and what to do there are drawn each time
const pC=V(),chance=p=>Math.random()<p,wait=t=>dt=>(t-=dt)<=0,arrive=()=>()=>Math.abs(S-goal)<.06&&Math.abs(v)<.3;
const dir2=a=>[Math.cos(a),-Math.sin(a)],gaze=(y,p=0)=>{look=99;aim.yaw=y*rad;aim.pitch=p*rad},free=(r=45)=>{look=0;range=r};
const level=()=>{let a=9e9,b=-9e9;for(let u=0;u<13;u+=2){const y=pt(S-u,pC).y;a=Math.min(a,y);b=Math.max(b,y)}return b-a<.45};
const inside=()=>mode(S)===2,denned=()=>{pt(S,pC);return mode(S)!==4&& inHide(pC.x,pC.z)<6};let tired=.1;
const PLACES={floor:[5,0,(x,z)=>far(x,z)>3&&rim(x,z)>3.6&&inBowl(x,z)>5.6&&inHide(x,z)>9],dish:[1.7,0,(x,z)=>inBowl(x,z)<4.2],lid:[2.2,0,(x,z)=>rim(x,z)<-3.1&&atHole(x,z)>4],damp:[1.1,2,(x,z)=>roomIn(x,z)>2.1],dome:[2,4,(x,z)=>inHide(x,z)<2.8],den:[1.3,0,(x,z)=>inHide(x,z)<3.2&&far(x,z)>1.7]};
const choose=()=>{const need=tired>.75,W=Object.entries(PLACES).map(([k,[w]])=>[k,w*(need&&(k==='den'||k==='damp')?4:1)]);let q=Math.random()*W.reduce((a,b)=>a+b[1],0),i=0;while((q-=W[i][1])>0)i++;const kind=me.want||W[i][0];me.want=null;const [,layer,ok]=PLACES[kind];
  for(let n=0;n<400;n++){const x=rnd(-17,17),z=rnd(-12,12);pt(S,pC);if(ok(x,z)&&(Math.hypot(x-pC.x,z-pC.z)>5||n>300))return{kind,layer,x,z}}return null};
const near=(x,z,q=1.1)=>[(X,Z)=>Math.hypot(X-x,Z-z)<q,(X,Z)=>Math.max(0,Math.hypot(X-x,Z-z)-q)];
const towards=(x,z,a,q=1)=>[(X,Z,A)=>Math.hypot(X-x,Z-z)<q&&Math.abs(wrap(A-a))<.3,(X,Z)=>Math.max(0,Math.hypot(X-x,Z-z)-q)];
function*act(){const q=Math.random(),flat_=level();
  if(q<.3){const n=1+rnd(0,3)|0;for(let i=0;i<n;i++){aim.alert=rnd(-.1,1);range=rnd(15,60);yield wait(rnd(.4,2.6)/mood)}}
  else if(q<.55){gaze(rnd(-25,25),rnd(-6,4));const n=1+rnd(0,4)|0;for(let i=0;i<n;i++){aim.nose=rnd(.4,1);aim.yaw=clamp(aim.yaw+rnd(-18,18)*rad,-.7,.7);yield wait(rnd(.25,1));aim.nose=rnd(0,.4);yield wait(rnd(.15,.7))}aim.nose=0}
  else if(q<.68){gaze(rnd(-30,30),rnd(-4,12));yield wait(rnd(1.5,6))}// stock still
  else if(q<.78&&flat_){const l=aim.low;gaze(rnd(-10,10),-6);aim.low=rnd(.2,.4);const n=1+rnd(0,3)|0;for(let i=0;i<n;i++){aim.dig=1;aim.nose=rnd(.2,.6);yield wait(rnd(.7,2.4));aim.dig=0;yield wait(rnd(.3,.9))}aim.nose=0;aim.low=l}
  else if(q<.83&&flat_&&!inside()&&!denned()){gaze(0);aim.bow=rnd(.6,1);yield wait(rnd(1,2.2));aim.bow=0;yield wait(.8)}
  else if(q<.87){yield*yawn()}
  else if(q<.93&&flat_){aim.low=1;range=20;yield wait(rnd(2,7));aim.low=0;yield wait(.6)}
  else{const n=1+rnd(0,2)|0;for(let i=0;i<n;i++){gaze(rnd(-50,50),rnd(-4,10));yield wait(rnd(.15,.5));}}
  aim.alert=chance(.5)?0:rnd(0,.6);free(rnd(25,50))}
function*yawn(){gaze(0);const l=aim.lid;aim.lid=Math.max(l,.55);aim.gape=inside()?.4:rnd(.75,1);yield wait(rnd(1.3,2));aim.gape=0;yield wait(.7);aim.lid=0}
function*rest(){doing='rest';aim.alert=0;yield wait(rnd(.3,1.4));aim.low=1;range=14;yield wait(rnd(1,5));let t=rnd(4,14)+tired*rnd(4,22);const deep=(inside()||denned()?.85:.4);let out=chance(deep);
  while(t>0){if(out){doing='sleep';gaze(rnd(-6,6));aim.lid=1}else{doing='rest';aim.lid=rnd(0,.6);range=16;look=0}const a=rnd(2,11);yield wait(a);t-=a;if(chance(.35))out=!out&&chance(deep)}
  aim.lid=.35;yield wait(rnd(.6,1.6));aim.lid=0;free(18);yield wait(rnd(.5,3));if(chance(.4))yield*yawn();aim.low=0;yield wait(rnd(.4,1.6));tired*=rnd(0,.35);if(chance(.35)&&!inside()&&!denned()){gaze(0);aim.bow=1;yield wait(1.5);aim.bow=0;yield wait(.7)}free();doing='walk'}
// along a way in fits and starts; it may think better of it half-way
function*follow(p,laid,pause){cut();add(p,laid);const e=end(),from=S;doing='walk';while(S<e-.05){const flat_=level(),q=Math.random();aim.wag=0;aim.low=0;let n=S+rnd(2,16);
    if(q<.16&&flat_){aim.low=rnd(.25,.5);cruise=rnd(1.2,2.4);n=S+rnd(1.5,5);aim.wag=chance(.5)?rnd(.4,1):0;range=6;aim.alert=0}else if(q<.27&&flat_){cruise=rnd(12,17);aim.alert=.1}else{cruise=rnd(5,11)*(.7+.35*mood);aim.alert=rnd(0,.5);range=rnd(20,50)}
    if(e-n<2.5)n=e;for(let q=0;q<40&&n<e&&astride(n);q++)n=Math.min(e,n+.4);if(pause&&S<from+pause-.3&&n>from+pause){n=from+pause}goal=n;yield arrive();tired=Math.min(1,tired+.03);aim.wag=0;if(pause&&Math.abs(n-from-pause)<.1){pause=0;doing='peek';free(50);yield wait(rnd(1,5));doing='walk';continue}
    if(goal<e-.05&&chance(.7)){if(level()||(mode(S)===4&&inHide(pt(S,pC).x,pC.z)<4))yield*act();else if(!crossing())yield wait(rnd(.1,.9));if(!pause&&chance(.12)&&level()&&!laid)return}}aim.low=0}
// over the edge of the opening and down, or up and out: heights along the way, by distance from its middle
const through=down=>a=>{let c=0,b=1e9;a.forEach(([x,z],i)=>{const d=atHole(x,z);if(d<b&&(b>.9||d<b)){b=d;c=i}});return a.map(([x,z],i)=>{const t=(i-c)*DS*(down?1:-1),y=bed.body(x,z);return t>2.8?[x,z,y,2]:[x,z,Math.min(under(x,z),table([[-4,TOP],[-2.7,6.45],[-1.5,5.5],[-.2,3.9],[1,3.05],[2.8,y]],t)),t>.2?2:0]})};
const astride=s=>{for(let u=0;u<9;u+=1){pt(s-u,pC);if(mode(s-u)!==2&&atHole(pC.x,pC.z)<2.9)return true}return false};
const clearBack=s=>{if(s-22<base||mode(s)!==mode(s-.6))return false;return true};
let ways=null;// the headings from which there is room to turn round inside
function*travel(to){const from=[0,-1,2,4,7,10,14,18];
  for(let b of from){nimble=b!==0;if(b<0)b=0;const s=S-b;if(!clearBack(s))continue;pt(s,pC);const x=pC.x,z=pC.z,a=dirAt(s),here=mode(s)===2||mode(s)===4?mode(s):0;let p=null,laid=null,pause=0;if((here===4&&(b>4||to.layer===2||to.kind==='den'))||(here===2&&to.layer===4))return false;if(!here&&to.layer===4&&inHide(x,z)<9.5)continue;
    if(here===4||to.layer===4||(here===to.layer&&!here&&to.kind!=='den'&&!denned()&&chance(.12))){p=yield*plan(x,z,a,4,...near(to.x,to.z));laid=over}
    else if(here===to.layer){p=yield*plan(x,z,a,here,...near(to.x,to.z));if(p&&here===2)laid=q=>q.map(([x,z])=>[x,z,bed.body(x,z),2])}
    else for(let n=0,tries=0;n<60&&tries<7&&!p;n++){const th=rnd(-Math.PI,Math.PI),[c,d]=dir2(th),hx=hole.x,hz=hole.z;// any heading through the opening that has room on both sides
      if(to.layer===2){if(n>3)break;const shy=rnd(0,TAU);
        if(!ways)for(ways=[],n=0;n<36;n++){const a=n*TAU/36,[c,d]=dir2(a);ways.push(roomIn(hx+c*3,hz+d*3)>1&&!!(yield*plan(hx+c*2.6,hz+d*2.6,a,2,...near(8,-7.4,3))))}if(n>3)n=0;
        const o=yield*plan(x,z,a,0,(X,Z,A)=>{const u=hx-X,w=hz-Z,l=Math.hypot(u,w);if(l<2.9||l>4.3||rim(X,Z)>-1.7)return false;const A2=yawOf(u/l,w/l);return Math.abs(wrap(A-A2))<.24&&ways[(Math.round(A2/TAU*36)+36)%36]&&Math.abs(wrap(A2-shy))>.35},(X,Z)=>Math.max(0,atHole(X,Z)-4.2));if(!o)continue;
        const E=o[o.length-1],l=atHole(...E),c=(hx-E[0])/l,d=(hz-E[1])/l,q=yield*plan(hx+c*2.6,hz+d*2.6,yawOf(c,d),2,...near(to.x,to.z,3));if(!q)continue;p=[...o,[hx-c*1.2,hz-d*1.2],[hx,hz],[hx+c*1.3,hz+d*1.3],...q];laid=through(true);pause=chance(.5)?o.length*.9:0}
      else{if(roomIn(hx-c*3,hz-d*3)<1.2||rim(hx+c*3.4,hz+d*3.4)>-1.6||far(hx+c*8,hz+d*8)<.5)continue;tries++;const o=yield*plan(hx+c*3.4,hz+d*3.4,th,0,...near(to.x,to.z,1.6));if(!o)continue;const q=yield*plan(x,z,a,2,...towards(hx-c*2.8,hz-d*2.8,th));if(!q)continue;p=[...q,[hx-c*1.2,hz-d*1.2],[hx,hz],[hx+c*1.4,hz+d*1.4],...o];laid=through(false);pause=chance(.65)?q.length*.9+3.6:0}}
    if(!p)continue;if(b){aim.alert=0;free(15);goal=s;cruise=rnd(2.2,3.6);yield arrive();yield wait(rnd(.1,.7))}
    yield*follow(p,laid,pause);return true}return false}
// hands up on the front pane; seldom, as it is a restless animal's habit
function*rear(){const x=rnd(-14,0),p=(pt(S,pC),yield*plan(pC.x,pC.z,dirAt(S),0,(X,Z,A)=>X<3&&Z>7.4&&Z<8.6&&Math.abs(wrap(A+Math.PI/2))<.25,(X,Z)=>Math.max(0,7.4-Z)));if(!p)return;yield*follow(p);pt(S,pC);if(Math.abs(wrap(dirAt(S)+Math.PI/2))>.3||pC.z<7)return;const s0=S,X0_=pC.x,z=pC.z;cut();
  add([[X0_,z+1.5],[X0_,12.75]],a=>a.map(([X,Z])=>[X,Z,Math.max(ground.body(X,Z),table([[9.6,.6],[11,2],[12,4.1],[12.8,6.4]],Z)),Z>z+.4?3:0]));gaze(0,0);goal=end();cruise=3.2;yield arrive();free(35);yield wait(rnd(1.2,3.5));gaze(0);goal=s0-1.5;cruise=2.8;yield arrive();cut();free()}
function*life(){yield wait(1.2);for(;;){if(chance(.3))mood=rnd(.6,1.4);doing='walk';if(chance(.012)&&!inside()&&!denned()&&!me.want){yield*rear();continue}
  const to=choose();if(to){const ok=yield*travel(to);if(me.log)me.log.push(ok?to.kind:'x'+to.kind)}yield wait(.05);if(level()||mode(S)===4){if(chance(tired*tired*(inside()||denned()?1.6:.55)))yield*rest();else if(chance(.65))yield*act()}}}
const days=life();let step=null;

const tilt=x=>x>0?x*ss(.45,1.1,x):x;
// part of it is in the opening
const crossing=()=>{const m=mode(S+6)===2;for(let s=-3;s<6;s++)if((mode(S+s)===2)!==m)return true;return false};
const steep=()=>{for(let s=-9;s<=3;s+=3)if(Math.abs(slope(S+s))>.22)return true;return mode(S)===2||mode(S-9)===2||mode(S-14)===2};
const reaching=()=>{let n=0;for(const L of legs)if(L.q<1&&L.rough||L.gap>.05||L.due)n++;for(const L of legs)if(L.q>=1&&L.gap>.004&&!L.dug)return .03;for(const L of legs)if(L.due)return .55;return n>2?.25:n>1?.6:1};
// ---- one moment
const STAY=.64,tmp=V(),tA=V(),tB=V();
const spine=['neck','chest','spine','hips'].map(n=>B[n]),tail=[1,2,3,4,5,6,7,8].map(k=>B['tail'+k]),tip=V().copy(B.tail8.J).add(V(-1.15,-.12,-.55));
const LOW=[.95,.66,.64,.62],BOW=[-.95,-.75,-.1,.3],TLOW=[.55,.33,.12,0,0,0,0,0,0];
const seat=(s,y,b,o)=>{pt(s,o);o.y+=y+b;return o};
const chord=(b,A,E,a,e,extra=0)=>{// turn bone b so that its rest line A-E lies along a-e
  const rx=E.x-A.x,rz=E.z-A.z,rh=Math.hypot(rx,rz),h=Math.hypot(e.x-a.x,e.z-a.z)||1e-6,d=Math.atan2(e.y-a.y,h)-Math.atan2(E.y-A.y,rh);tmp.set(rx,0,rz).normalize().cross(UP);b.q.setFromAxisAngle(UP,wrap(yawOf(e.x-a.x,e.z-a.z)-yawOf(rx,rz))+extra).multiply(turn(tmp,d))};
// the next bone goes on from the last one: no twist however steep it hangs, and no kinks
const tq2=Q(),dm4=L=>mode(L.fore?S+.5:body[3].s)===4;for(const L of legs)L.toes.forEach((b,j)=>{b.reach=toeTip[L.n+'_toe'+(j+1)]||V(.8,0,0);b.len=b.reach.length()});
const tq=Q(),bendOn=(q,A,E,a,e,most)=>{const from=V().subVectors(E,A).normalize().applyQuaternion(q),to=V().subVectors(e,a).normalize(),k=from.angleTo(to),b=Q().setFromUnitVectors(from,to);if(k>most)b.slerp(Q(),1-most/k);q.premultiply(b)};
const backBy=(s,p,l)=>{let u=s-l;for(let i=0;i<4;i++){pt(u,pA);u+=Math.hypot(pA.x-p.x,pA.y-p.y,pA.z-p.z)-l}return u};
// the shoulders or the hips as they will be when the neck is at s: feet are set for that, so the outer foot of a turn steps further round
const SL=[0,1,2,3].map(i=>i&&Math.hypot(spine[i].J.x-spine[i-1].J.x,spine[i].J.z-spine[i-1].J.z)),gw=[V(),V(),V(),V()],RL=[0,1,2,3].map(i=>i&&spine[i].J.distanceTo(spine[i-1].J)),ZZ=V(0,0,1),XX=V(1,0,0);
const bA=V(),bB=V(),bM=V(),ribs=(P,n=4)=>{for(let k=0;k<14;k++){for(let i=1;i<n-1;i++){const a=P[i-1],b=P[i],c=P[i+1];bA.subVectors(b,a).normalize();bB.subVectors(c,b).normalize();const an=bA.angleTo(bB),up=Math.min(1,Math.abs(bA.y-bB.y)/Math.max(an,.05)),m=(21+17*up*up)*rad;if(an>m){bM.copy(a).add(c).multiplyScalar(.5).sub(b).multiplyScalar((1-m/an)*.42);b.add(bM);c.addScaledVector(bM,-.7);if(i>1)a.addScaledVector(bM,-.5)}}
  for(let i=1;i<n;i++){bA.subVectors(P[i],P[i-1]);P[i].copy(P[i-1]).addScaledVector(bA.normalize(),RL[i])}}};
const girdle=(s,fore,G)=>{pt(s,gw[0]);let u=s;for(let i=1;i<4;i++){u=backBy(u,gw[i-1],SL[i]);pt(u,gw[i])}ribs(gw);const a=fore?gw[1]:gw[3],b=fore?gw[0]:gw[2],h=Math.hypot(b.x-a.x,b.z-a.z);
  G.a=yawOf(b.x-a.x,b.z-a.z);G.up=Math.atan2(b.y-a.y,h);G.q.setFromAxisAngle(UP,G.a).multiply(turn(ZZ,G.up));G.p.copy(fore?b:a);G.p.y+=fore?2.15:1.75;G.m=mode(fore?s+.5:u);return G};
const LZ=2.72,newG=()=>({q:Q(),p:V(),a:0,up:0,m:0}),G1=newG(),G2=newG(),nn0=V(),OFF=(L,w)=>L.fore?V(.44,-1.98,-L.side*2.3*w):V(L.side<0?.2:.5,-1.58,-L.side*LZ*w);
const home=(L,s,o,n)=>{hind=!L.fore;const G=girdle(s,L.fore,G1);let yaw;for(const w of[1,.88,.76,.64,.52]){o.copy(OFF(L,w)).applyQuaternion(G.q).add(G.p);o.y+=.17;toe.set(1,0,0).applyQuaternion(G.q);const J=V(L.fore?-.21:-.2,L.fore?-.35:-.17,-L.side*(L.fore?.62:.5)).applyQuaternion(G.q).add(G.p);hold(o,G.m,n,J,(L.la+L.lb)*.84,Math.abs(G.up)>.2);yaw=G.a+L.side*(L.fore?30:36)*rad*w;if(G.m||(far(o.x,o.z)>.75&&far(o.x+Math.cos(yaw)*.8,o.z-Math.sin(yaw)*.8)>.3))break}
  const F=ry((n.y<.5?yawOf(-n.x,-n.z)*(G.up<0?0:1)+(G.up<0?yawOf(n.x,n.z):0)+L.side*20*rad:yaw)-L.fan).premultiply(Q().setFromUnitVectors(UP,n));o.addScaledVector(n,.17);return F};
const nA2=V(),nA3=V();for(const L of legs){L.sh_=V();L.n0=V(0,1,0);L.n1=V(0,1,0);L.F=home(L,0,L.pos,L.n1);L.Fa=L.F.clone()}
const FAR=.945,ROLL=.55,NEAR=.56,about=(q,x)=>{const a=2*Math.atan2(q.x*x.x+q.y*x.y+q.z*x.z,q.w);return wrap(a)};
const place=b=>b.p.copy(b.J).sub(b.up.J).applyQuaternion(b.up.q).add(b.up.p);
// gives way like something soft: no starts, no stops
const yield3=(o,to,w,dt)=>{const u=o.u||(o.u=V());u.x+=((to.x-o.x)*w*w-2*w*u.x)*dt;u.y+=((to.y-o.y)*w*w-2*w*u.y)*dt;u.z+=((to.z-o.z)*w*w-2*w*u.z)*dt;return o.addScaledVector(u,dt)};
const tmp2=V(),TT=[...Array(8)].map(()=>V()),TV=[...Array(8)].map(()=>V()),TM=[],TN=[],tl=(i,g)=>TN[i]&&g.y<6&&rim(g.x,g.z)<-.7?2:TM[i],TS=[],TL=[...Array(8)].map((_,i)=>tail[i].J.distanceTo(i<7?tail[i+1].J:tip)),TR=fat.map(x=>x+.03),TY=[...Array(8)].map((_,i)=>(i<7?tail[i+1].J:tip).y+.08);
const TE=TR.map((r,i)=>i<7?.5*r+.42*TR[i+1]:.85*r);const tdir=[],joints=[...Array(9)].map(()=>V()),body=[V(),V(),V(),V()],line=[V(),V(),V(),V()],raw=[V(),V(),V(),V()],off_=[],nose_={y:0,p:0,v:0,w:0};
let yaw0=null,laze=0,S_=null;const KH=8,KA=5,KB=6,KU=18,KF=.05,KO=13;const update=dt=>{dt=clamp(dt,0,.05);time+=dt;
  if(!step||step(dt)){step=days.next().value}
  // pace
  const left=goal-S,dir=Math.sign(left),want=Math.abs(left)<.03?0:dir*Math.min(steep()?2.7:99,reaching()*cruise/(1+1.3*Math.abs(wrap(dirAt(S+2.5)-dirAt(S-2.5)))/1.35),Math.sqrt(2*9*Math.abs(left)),.5+Math.abs(left)*4);{let g=0;for(const L of legs)if(L.q>=1&&!L.dug)g=Math.max(g,L.gap,L.due?.01:0);v+=clamp(want-v,-(v>0&&g>.004?70:16)*dt,(v<0&&g>.004?70:16)*dt)};S+=v*dt;if(Math.abs(goal-S)<.03&&Math.abs(v)<.6){v=0;S=goal}
  const sp=Math.abs(v),kap=Math.abs(wrap(dirAt(S+1)-dirAt(S-3.5)))/4.5,stride=clamp(2.3+.27*sp,2.3,4.6)/(1+2.1*kap)*(1-.25*clamp(now.low,0,1)),half=stride*STAY/2,hz=sp/stride;back=v<0;phase=(phase+hz*dt)%1;move+=(Math.min(1,sp/3)-move)*Math.min(1,dt*7);calmT=sp<.2?calmT+dt:0;laze+=clamp((calmT>.5&&now.wag<.2?1:0)-laze,-dt*2.5,dt*.9);
  if(base<S-60){const n=Math.floor((S-45-base)/DS);way.splice(0,n);base+=n*DS}
  // glances
  if(look<90&&(look-=dt)<=0){const walk=sp>1;look=walk?rnd(.8,2):rnd(.7,2.6);aim.yaw=rnd(-1,1)*range*(walk?.35:1)*rad;aim.pitch=rnd(-6,walk?4:13)*rad}
  spring('yaw',now.low>.5?5:8,dt);spring('pitch',7,dt);{const was=aim.low,m=mode(S);aim.low=Math.max(was,m===2||mode(S-6)===2?.88:mode(S+4)===2?.35:m===4?.22:0);if(m===2||mode(S+3)===2)aim.alert=Math.min(aim.alert,0);spring('low',mode(S+1)===2?4.5:2.6,dt);aim.low=was;if(crossing()){aim.yaw=clamp(aim.yaw,-.1,.1);aim.pitch=clamp(aim.pitch,-.1,.1)}}spring('alert',4,dt);spring('nose',7,dt);spring('wag',4,dt);spring('bow',3,dt);spring('dig',9,dt);
  now.gape+=clamp(aim.gape-now.gape,-dt/.55,dt/1.1);const gape=ss(0,1,now.gape);
  if(aim.lid<.3&&(blinkAt-=dt)<=0){blinkAt=rnd(3.5,8);lidT=.2}lidT-=dt;const lid=lidT>0?1:aim.lid,quick=lidT>-.3&&aim.lid<.3?1:.22;now.lid+=clamp(lid-now.lid,-dt/.2*quick,dt/.13*quick);
  for(const o of lids){const d=o.morphTargetDictionary,w=o.morphTargetInfluences,k=now.lid;w[d.half]=k<.5?k*2:2-k*2;w[d.closed]=k<.5?0:k*2-1}
  // trunk along the way, then its own sway about that line
  const w=TAU*phase,c=ph=>Math.cos(w-TAU*ph),low=clamp(now.low,0,1),al=now.alert,step_=(.10+.05*Math.cos(2*w))*move;let s=S;if(S_===null)S_=S;
  body.forEach((p,i)=>{if(i){s=backBy(s,line[i-1],SL[i]);if(p.s!==undefined){const e=p.s+S-S_;s=e+clamp(s-e,-6*dt,6*dt)}}pt(s,line[i]);seat(s,spine[i].J.y,step_-LOW[i]*low+al*[.55,.36,.1,-.05][i]+now.bow*BOW[i],p);raw[i].copy(p);p.s=s});S_=S;
  ribs(body);
  // nothing goes through the body: it is moved off whatever it would sink into
  for(let k=0;k<4;k++)for(let i=0;i<3;i++)for(const f of[0,.34,.67,1]){if(f===1&&i<2)continue;const a=body[i],b=body[i+1],m=mode(a.s+(b.s-a.s)*f),x=a.x+(b.x-a.x)*f,y=a.y+(b.y-a.y)*f,z=a.z+(b.z-a.z)*f,q=solid(x,y,z,m);if(q>1.5)continue;const n=grad(x,y,z,m),need=n.y>.35?(m===4?1.44:1.16-.12*low):n.y<-.35?1.42:1.3,p=need-q;if(p>0){const w=p*.8;a.addScaledVector(n,w*(1-f));b.addScaledVector(n,w*f)}}
  ribs(body);body.forEach((p,i)=>{const d=tmp.copy(p).sub(raw[i]);if(!off_[i])off_[i]=d.clone();yield3(off_[i],d,13,dt);p.copy(raw[i]).add(off_[i])});
  const roll=(b,a)=>b.q.multiply(turn(XX,-a*rad*move*(1-.5*low)*(back?.6:1)));const sway=move*rad*clamp((room(body[2].x,body[2].z,mode(body[2].s))-1.6)/1.2,.35,1)*(back?.6:1)*(1-.6*ss(8*rad,34*rad,tA.subVectors(body[0],body[1]).angleTo(tB.subVectors(body[2],body[3])))),yh=-12.5*c(0)*sway,yc=-10.5*c(.42)*sway;
  chord(B.hips,B.hips.J,B.spine.J,body[3],body[2],yh);chord(B.spine,B.spine.J,B.chest.J,body[2],body[1],(yh+yc)/2);chord(B.chest,B.chest.J,B.neck.J,body[1],body[0],yc);
  // no part of the trunk can whip round
  for(const b of[B.hips,B.spine,B.chest]){if(!b.was)b.was=b.q.clone();const k=b.was.angleTo(b.q),m=5*dt;if(k>m)b.q.copy(b.was.clone().slerp(b.q,m/k));b.was.copy(b.q)}
  roll(B.hips,4.5*c(.82));roll(B.spine,2.2*(c(.82)+c(.24)));roll(B.chest,5*c(.24));
  B.hips.p.copy(body[3]);let ox=0,oz=0;for(const [i,b] of[[2,B.spine],[1,B.chest],[0,B.neck]]){place(b);ox+=body[i].x-b.p.x;oz+=body[i].z-b.p.z}B.hips.p.x+=ox/4;B.hips.p.z+=oz/4;for(const n of['spine','chest','neck'])place(B[n]);
  // neck and head lead into the bend and look where they like
  const h0=(body[0].x-body[1].x)**2+(body[0].z-body[1].z)**2,ay=yawOf(body[0].x-body[1].x,body[0].z-body[1].z);if(yaw0===null)yaw0=ay;yaw0+=clamp(wrap(ay-yaw0)*(1-Math.exp(-dt*60*h0)),-6*dt,6*dt);const a0=yaw0,lead=back?0:1,ease=(k,to)=>{const w=81;bend[k+'v']+=((to-bend[k])*w-18*bend[k+'v'])*dt;return bend[k]+=bend[k+'v']*dt},n1=ease('a',clamp(wrap(dirAt(S+1.5*lead)-a0),-.6,.6)),n2=ease('b',clamp(wrap(dirAt(S+3.5*lead)-a0),-.9,.9)),ny=clamp(n1+now.yaw*.45,-.7,.7),hy=clamp(n2+now.yaw,-1.05,1.05);
  const m2=crossing(),lift=(21*gape)*rad,p1=ease('c',clamp(tilt(slope(S+1.2)),-1,m2?1.05:.75)),p2=ease('d',clamp(tilt(slope(S+3)),-1.15,m2?1.05:.6)),np=al*7*rad+now.pitch*.35-low*13*rad-now.nose*13*rad+lift+p1+now.bow*14*rad,hp=now.pitch-low*4*rad-now.nose*20*rad+al*2*rad+lift-7*rad*gape+p2+now.bow*24*rad;
  const Z=V(0,0,1);B.neck.q.setFromAxisAngle(UP,a0+ny-4*rad*c(.45)*move*.6).multiply(turn(Z,np));B.head.q.setFromAxisAngle(UP,a0+hy-1.5*rad*c(.5)*move).multiply(turn(Z,hp));
  // the head turns and tips away from what it would run into
  {let fy=0,fp=0;const q=Q(),v=V(),m=mode(S),hd=V(),mh=m===2||mode(S+3)===2?2:m;if(m!==3)for(let k=0;k<5;k++)for(const [l,h,R] of[[.9,.05,1.12],[2.3,.05,.98],[3.4,-.2,.62]]){q.setFromAxisAngle(UP,a0+ny+fy*.4).multiply(turn(Z,np+fp*.45));hd.subVectors(B.head.J,B.neck.J).applyQuaternion(q).add(body[0]);q.setFromAxisAngle(UP,a0+hy+fy).multiply(turn(Z,hp+fp));v.set(l,h,0).applyQuaternion(q).add(hd);const d=R-solid(v.x,v.y,v.z,mh,1);if(d>0){const n=grad(v.x,v.y,v.z,mh,1),s=Math.sin(a0+hy+fy),c_=Math.cos(a0+hy+fy);fp+=.7*d*(n.y*Math.cos(hp+fp)-(n.x*c_-n.z*s)*Math.sin(hp+fp))/(l+1);fy+=.7*d*(-n.x*s-n.z*c_)/(l+.8)}}
    fy=clamp(fy,-1.1,1.1);fp=clamp(fp,-1.1,1.1);B.head.p.copy(hd);nose_.v+=((fy-nose_.y)*196-28*nose_.v)*dt;nose_.y+=nose_.v*dt;nose_.w+=((fp-nose_.p)*196-28*nose_.w)*dt;nose_.p+=nose_.w*dt;B.neck.q.setFromAxisAngle(UP,a0+ny+nose_.y*.4-4*rad*c(.45)*move*.6).multiply(turn(Z,np+nose_.p*.45));B.head.q.setFromAxisAngle(UP,a0+hy+nose_.y-1.5*rad*c(.5)*move).multiply(turn(Z,hp+nose_.p))}
  B.jaw.q.copy(B.head.q).multiply(turn(Z,-49*rad*gape));B.throat.q.copy(B.head.q);B.gular.q.copy(B.jaw.q);B.breath.q.copy(B.spine.q);
  // tail: where it would lie along the way with the wave of the walk in it, bent evenly, clear of things; each part then swings after the one before
  {place(tail[0]);let ts=body[3].s-.8;pt(ts,pC);joints[0].copy(tail[0].p);const n=8,len=TL;
    for(let i=0;i<n;i++){const e=joints[i+1],E=i<7?tail[i+1].J:tip,a=joints[i];ts=backBy(ts,nA2.copy(pC),len[i]);seat(ts,E.y,.03-Math.max(TLOW[i]*low,(E.y-TR[i]*.8-.05)*ss(.3,1,i/3)*laze),e);if(laze>.01&&TM[i]!==2&&!TN[i])e.y+=(Math.min(e.y,under(e.x,e.z)+TR[i]*.8+.1)-e.y)*laze*ss(.3,1,i/3);const in_=TM[i]===2||TN[i],jt=tail[i].p;TM[i]=mode(ts);TN[i]=TM[i]===0&&(in_&&jt.y<5.9&&rim(jt.x,jt.z)<-.7||[2,5,8,11,-3].some(d=>mode(ts+d)===2));pt(ts,pC);const space=clamp((room(e.x,e.z,TM[i])-1.1)/1.8,.12,1);
      const amp=((10+2*i)*move*Math.cos(w-.42*(i+1))+(1-move)*(1-low*.7)*1.3*i*Math.sin(time*.9-.45*i)+now.wag*2.6*i**1.25*Math.sin(time*6.2-.6*i))*rad*space;TT[i].subVectors(e,a).normalize().applyAxisAngle(UP,-amp);e.copy(a).addScaledVector(TT[i],len[i])}
    for(let k=0;k<5;k++){if(k<4)for(let i=n-1;i>0;i--){tmp.copy(TT[i-1]);if(i<n-1)tmp.add(TT[i+1]).multiplyScalar(.5);else tmp.multiplyScalar(2).sub(TT[i-2]);TT[i].lerp(tmp,.25).normalize()}
      for(let i=0;i<n;i++){const a=joints[i],e=joints[i+1];e.copy(a).addScaledVector(TT[i],len[i]);for(const f of[1,.66,.33]){const g=tmp.copy(a).lerp(e,f),tm=tl(i,g),th=tm===2&&g.y<5.6?0:1,rr=TR[i],ry_=Math.min(f<1?(TY[i]+(TY[i-1]||1.6))/2:TY[i],laze>.05?rr*.8+.1:9),q=solid(g.x,g.y,g.z,tm,th);if(q<rr){const n=grad(g.x,g.y,g.z,tm,th),d=(n.y>.7?Math.min(rr,ry_):rr)-q;if(d>0)e.addScaledVector(n,Math.min(d,.5)/f*.8)}if(f===1&&i>1&&tm===0&&laze>.01){const lo=TE[i];if(q>lo)e.y-=Math.min(q-lo,.4)*.8*laze}}TT[i].subVectors(e,a).normalize()}}
    tq.copy(B.hips.q);for(let i=0;i<n;i++){const A=tail[i].J,E=i<7?tail[i+1].J:tip,W_=18-.9*i,u=TV[i];if(!tdir[i]){tdir[i]=TT[i].clone();TS[i]=TT[i].clone()}TS[i].lerp(TT[i],1-Math.exp(-dt*16)).normalize();const D=tdir[i];u.addScaledVector(tmp.subVectors(TS[i],D),W_*W_*dt).multiplyScalar(1/(1+1.8*W_*dt));D.addScaledVector(u,dt).normalize();u.addScaledVector(D,-u.dot(D));u.clampLength(0,5);{const k=D.angleTo(TS[i]);if(k>.35)D.lerp(TS[i],(1-.35/k)*Math.min(1,dt*9)).normalize()}
      place(tail[i]);{const g=tmp.copy(tail[i].p).addScaledVector(D,len[i]),R=Math.min(TE[i],TY[i]),tm=tl(i,g),th=tm===2&&g.y<5.6?0:1,q=solid(g.x,g.y,g.z,tm,th);if(q<R){D.multiplyScalar(len[i]).addScaledVector(grad(g.x,g.y,g.z,tm,th),Math.min(R-q,9*dt)).normalize()}}
      bendOn(tq,A,E,tail[i].p,tmp2.copy(tail[i].p).add(D),i?.4-.02*i:.7);{const b=tail[i];if(!b.was)b.was=tq.clone();const k=b.was.angleTo(tq),m=5.5*dt;if(k>m)tq.copy(b.was.clone().slerp(tq,m/k));
        let left=8*dt;for(let n=0;n<4&&left>0;n++)for(const f of[1,.5]){const w=V().subVectors(E,A).applyQuaternion(tq).multiplyScalar(f),g=tmp.copy(b.p).add(w),tm=tl(i,g),th=tm===2&&g.y<5.6?0:1,q=solid(g.x,g.y,g.z,tm,th),nr=grad(g.x,g.y,g.z,tm,th),R=nr.y>.7?Math.min(f===1?TE[i]:TR[i],TY[i]+(1-f)*.15):TR[i];if(q<R){const to=w.clone().addScaledVector(nr,R-q),an=w.angleTo(to);if(an<1e-4)continue;const c=Math.min(1,left/an);left-=an*c;tq.premultiply(Q().slerp(Q().setFromUnitVectors(w.normalize(),to.normalize()),c))}}{const k=b.was.angleTo(tq),m=5.8*dt;if(k>m)tq.copy(b.was.clone().slerp(tq,m/k))}b.was.copy(tq);
        // the push off a surface comes and goes from frame to frame; the flesh of the tail follows it with weight and never chatters
        if(!b.out){b.out=tq.clone();b.om=V()}const d=Q().copy(b.out).invert().premultiply(tq);if(d.w<0)d.set(-d.x,-d.y,-d.z,-d.w);const s=Math.hypot(d.x,d.y,d.z),W=8,r=tmp.set(d.x,d.y,d.z).multiplyScalar(s>1e-6?2*Math.atan2(s,d.w)/s:2);
        b.om.addScaledVector(r,W*W*dt).multiplyScalar(1/(1+2*W*dt+W*W*dt*dt));const l=b.om.length();if(l>1e-7)b.out.premultiply(Q().setFromAxisAngle(tmp.copy(b.om).divideScalar(l),l*dt)).normalize();b.q.copy(b.out);tq.copy(b.out)}}}
  // feet: planted until the body has passed over them, then lifted clear and set down ahead of where the body will be
  for(const L of legs){const g=B[L.fore?'chest':'hips'],hip=L.up.p.copy(L.J[0]).sub(g.J).applyQuaternion(g.q).add(g.p),p=(phase-L.ph+2)%1,D=back?-1:1;
    if(L.fore&&now.dig>.4){// scraping: one hand, then the other
      const F=home(L,S,L.to,L.n1),c=TAU*(time*2.3+(L.side>0?0:.5));L.to.add(V(.75*Math.cos(c)+.35,Math.max(0,-Math.sin(c))*.75,L.side*.5).applyQuaternion(ry(G1.a)));const k=Math.min(1,dt*20);L.pos.lerp(L.to,k);L.F.slerp(F,k);L.lift+=(-.5*Math.max(0,-Math.sin(c))-L.lift)*k;L.curl=0;L.q=1;L.dug=true}
    else{if(L.q>=1){const mate=legs.find(o=>o!==L&&o.fore===L.fore),G=girdle(S,L.fore,G2),rel=tB.copy(L.pos).sub(G.p).applyQuaternion(G.q.clone().invert()).sub(OFF(L,1)),x=rel.x*D,off=Math.abs(rel.z),hh=Math.max(half,.95),twist=Math.abs(wrap(G.a-(L.a0||0)));let go=sp>.3&&L.p<STAY&&p>=STAY;if((L.d_<.5*(L.la+L.lb)||L.d_>.925*(L.la+L.lb)&&x<0)&&calmT<.1)go=true;
      // the inner foot of a turn has hardly anywhere to go: it stays down and turns under the body until a real step is due
      if(go&&twist<.6&&x>-hh-.3&&L.gap<.002){home(L,S+D*Math.max(half,.75),nA2,nn0);if(nA2.distanceTo(L.pos)<1.35)go=false}
      go=go||L.gap>.004||L.due;
      if(!go&&(mate.q>=1||mate.q>.7)&&((sp>.3&&(x<-hh-.55||twist>.75||L.gap>.01))||(calmT>.35&&low<.3&&(L.dug||L.gap>.05||(L.out<.55&&calmT>.6&&(calmT%1.2)<.1)||(home(L,S,nA2,nn0),nA2.distanceTo(L.pos)>.75)))))go=true;
      {let up=0;for(const o of legs)if(o!==L&&o.q<1)up+=o.fore!==L.fore&&o.side!==L.side?1:2;L.held=L.gap>.004?(L.held||0)+dt:0;L.due=go&&up>(L.held>.12?9:L.held>.03?2:1);if(L.due)go=false}
      if(go){L.q=0;L.dug=false;L.from.copy(L.pos);L.Fa.copy(L.F);L.n0.copy(L.n1)}
      const pr=clamp((hh-x)/(2*hh),0,1),k=move*(back?0:ss(.62,1,pr));L.lift+=clamp(42*rad*k-L.lift,-dt*9,dt*9);L.curl*=1-Math.min(1,dt*18)}
    if(L.q<1){L.at=(L.at||V()).copy(L.pos);const T_=(1-STAY)/Math.max(hz,1.15),m=Math.min(1,sp/2.5);const fix=L.q>0&&L.rough;L.q=Math.min(1,L.q+dt/Math.min(T_*(1+.3*clamp(L.from.distanceTo(L.to)-2,0,4)*ss(9,4,sp))*(L.rough?1.45:1),Math.max(.2,.4/Math.max(hz,.35))));const q=L.q;if(fix&&L.go){const e=q>=1?1:1-Math.exp(-dt*20);L.to.lerp(L.go.p,e);L.n1.lerp(L.go.n,e).normalize()}if(!fix){const fresh=!L.go;if(fresh)L.go={p:V(),n:V()};const g=L.go,F1=home(L,clamp(S+D*Math.max(half,.75)*m+v*(1-q)*T_,base+30,1e9),g.p,g.n),e=fresh?1:1-Math.exp(-dt*14);L.to.lerp(g.p,e);L.n1.lerp(g.n,e).normalize();if(q>=1){L.to.copy(g.p);L.n1.copy(g.n)}if(fresh)L.Fb=F1;else L.Fb.slerp(F1,e);L.rough=L.n1.y<.9||L.to.y-L.from.y>.7||L.from.y-L.to.y>.7||G1.m===3}
      L.a0=G1.a;const go0=L.go;if(q>=1)L.go=null;
      // it does not put weight on a hold it cannot reach yet: it feels on for another
      if(q>.82&&tB.copy(L.heel).applyQuaternion(L.Fb).add(L.to).distanceTo(hip)>(L.la+L.lb)*.985+(L.fore?.3:.2)){L.q=.82;L.seek=(L.seek||0)+dt;if(L.seek>.12){L.seek=0;L.from.copy(L.pos);L.Fa.copy(L.F);L.n0.copy(L.n1);L.q=0;L.rough=false;L.go=null}}
      L.via=null;if(L.rough&&G1.m!==4&&(L.from.y<5.9)!==(L.to.y<5.9)&&Math.max(L.from.y,L.to.y)>6.3){const up=L.from.y>L.to.y?L.from:L.to,h=atHole(up.x,up.z);L.via=nA3;if(h<4&&G1.m===2||h<3.2)nA3.set(hole.x+(up.x-hole.x)/h*.5,6.5,hole.z+(up.z-hole.z)/h*.5);else{const s=rim(up.x,up.z,nA2);nA3.set(up.x+nA2.x*(2.1-s),6.9,up.z+nA2.z*(2.1-s))}}
      const F=L.Fb,e=ss(-.12,1,q),e0=ss(-.12,1,0),k=(e-e0)/(1-e0),far_=L.from.distanceTo(L.to),u=(.2+.3*Math.min(1.3,far_)+.09*Math.min(3,far_))*Math.sin(Math.PI*q**.85)*(.6+.4*m)*(1-.3*low);
      L.vw=L.via&&q>0?Math.min(1,(L.vw||0)+dt*(q<.08?60:7)):0;if(L.vw){const b=1-k;L.via.lerp(nA2.copy(L.from).add(L.to).multiplyScalar(.5),1-L.vw);L.pos.set(0,0,0).addScaledVector(L.from,b*b).addScaledVector(L.via,2*b*k).addScaledVector(L.to,k*k)}else L.pos.lerpVectors(L.from,L.to,k);L.pos.addScaledVector(nn0.copy(L.n0).add(L.n1).normalize(),u);L.F.copy(L.Fa).slerp(F,k);
      if(!L.rough&&!G1.m)L.pos.addScaledVector(tmp.set(-Math.sin(G1.a),0,-Math.cos(G1.a)),L.side*.6*Math.min(1,far_/2)*Math.sin(Math.PI*q)**2);// it swings out and round, not straight through
      // a moving foot goes round edges, not through them
      const dm=G1.m===4;if(dm||(L.pos.x>-1&&(rim(L.pos.x,L.pos.z)<3||inBowl(L.pos.x,L.pos.z)<7))){const w=Math.sin(Math.PI*q),was=nA2.copy(L.pos);for(let i=0;i<3;i++)for(const f of[0,.7,1.3,-.6]){const g=tmp.set(f,.1,0).applyQuaternion(L.F).add(L.pos),y=g.y,m=dm?4:rim(g.x,g.z)<-1&&y<6.1?2:0,d=.6*w-solid(g.x,y,g.z,m);if(d>0)L.pos.addScaledVector(grad(g.x,y,g.z,m),Math.min(d,.6*w))}yield3(L.sh_,L.pos.sub(was),24,dt);L.pos.copy(was).addScaledVector(L.sh_,Math.min(1,w*1.5))}else{L.sh_.set(0,0,0);if(L.sh_.u)L.sh_.u.set(0,0,0)}
      {const mn=NEAR*(L.la+L.lb),c=tA.copy(L.heel).applyQuaternion(L.F).add(L.pos).sub(hip),l=c.length();if(l<mn){const o=tB.set(L.fore?.35:-.1,-.1,-L.side).applyQuaternion(g.q).normalize();c.divideScalar(l||1).addScaledVector(o,1.2).normalize();const k=Math.min(1,6*q,6*(1-q));const n=tB.copy(L.pos).addScaledVector(c,(mn-l)*k);if(L.pos.y<6&&rim(L.pos.x,L.pos.z)<-.5){n.x=clamp(n.x,Math.min(3.5,L.pos.x),Math.max(16.9,L.pos.x));n.z=clamp(n.z,Math.min(-11.9,L.pos.z),Math.max(-3,L.pos.z));L.pos.copy(n)}else if(far(n.x,n.z)>.6&&(n.y>6||rim(n.x,n.z)>.2))L.pos.copy(n)}}
      // no foot is anywhere at once
      {const d=L.pos.distanceTo(L.at),m=Math.min(26+3*sp,(L.fv||0)+520*dt)*dt;L.fv=Math.min(d,m)/dt;if(d>m){L.pos.lerpVectors(L.at,L.pos,m/d);if(q>=1){L.q=.985;L.go=go0}}}
      const a=42*rad*move*(back?0:1)*(1-ss(0,.75,q))-12*rad*Math.sin(Math.PI*q)*q;L.lift+=clamp(a-L.lift,-dt*9,dt*9);L.curl=38*rad*Math.sin(Math.PI*Math.min(1,q*1.25))-10*rad*ss(.6,.85,q)*ss(1,.85,q)}}
    L.p=p;
    // two-bone reach, elbow back and knee forward, both out flatter as the body sinks
    const F=L.F,wr=tA.copy(L.heel).applyQuaternion(turn(L.ax,L.lift)).applyQuaternion(F).add(L.pos),Sh=L.up.p,d3=tB.subVectors(wr,Sh);let d=d3.length();const u=d3.clone().divideScalar(d),most=(L.la+L.lb)*FAR;
    // the shoulder blade slides a little before the reach runs out
    const slide=clamp(d-most+.12,0,L.fore?.3:.22);L.slide=(L.slide||0)+(slide-(L.slide||0))*Math.min(1,dt*30);Sh.addScaledVector(u,L.slide);d=clamp(wr.distanceTo(Sh),Math.abs(L.la-L.lb)+.05,most);
    L.d_=d;L.A0=L.A0||V().subVectors(L.J[1],L.J[0]).normalize();L.B0=L.B0||V().subVectors(L.J[2],L.J[1]).normalize();const ca=(L.la**2+d*d-L.lb**2)/(2*L.la*d),ga=L.fore?a0:yawOf(body[2].x-body[3].x,body[2].z-body[3].z),pl=(L.fore?V(-.75,.75-.5*low,-.65*L.side):V(.8,.5-.25*low,-.75*L.side)).applyQuaternion(Q().setFromAxisAngle(UP,ga).multiply(turn(ZZ,L.fore?slope(S-1):slope(body[3].s))));pl.addScaledVector(u,-pl.dot(u)).normalize();
    // the elbow lifts clear of an edge it would lie in
    const on4=mode(L.fore?S:body[3].s)===4;if(on4||(Sh.x>0&&(crossing()||rim(Sh.x,Sh.z)<3))){const hgt=L.la*Math.sqrt(Math.max(0,1-ca*ca));for(let k=0;k<3;k++)for(const f of[1,.6,1.5]){const g=tmp.copy(Sh).addScaledVector(u,L.la*ca).addScaledVector(pl,hgt);if(f<1)g.lerp(Sh,1-f);else if(f>1)g.lerp(wr,f-1);const y=g.y,m=on4?4:rim(g.x,g.z)<-1&&y<6.1&&mode(S)===2?2:0,q=.62-solid(g.x,y,g.z,m,1);if(q>0){pl.addScaledVector(grad(g.x,y,g.z,m,1),q*.5);pl.addScaledVector(u,-pl.dot(u)).normalize()}}}
    {const hgt=Math.sqrt(Math.max(0,1-ca*ca)),fr=tq2.copy(g.q).slerp(B.spine.q,.4),X_=V(1,0,0).applyQuaternion(fr),Y_=V(0,1,0).applyQuaternion(fr),Z_=V(0,0,-L.side).applyQuaternion(fr),w=V().crossVectors(u,pl),e=V(),bo=L.bd?V().copy(L.bd).addScaledVector(u,-L.bd.dot(u)):null,hA=V().copy(L.A0).applyQuaternion(g.q),fB=V().copy(L.B0).applyQuaternion(turn(L.ax,L.lift)).applyQuaternion(F),cost=f=>{e.copy(u).multiplyScalar(ca).addScaledVector(pl,hgt*Math.cos(f)).addScaledVector(w,hgt*Math.sin(f));const o=e.dot(Z_),y=e.dot(Y_);const b=(pl.dot(X_)*Math.cos(f)+w.dot(X_)*Math.sin(f))*(L.fore?-1:1);const st=(u.dot(fB)*d-e.dot(fB)*L.la)/L.lb;return KH*Math.max(0,.75-e.dot(hA))**2+KA*Math.max(0,.6-st)**2+(L.bd?.3*(1-(pl.dot(bo)*Math.cos(f)+w.dot(bo)*Math.sin(f))):0)+.12*(1-Math.cos(f))+KB*Math.max(0,KF-b)**2+KO*Math.max(0,(L.side<0&&!L.fore?.95:.82)-o)**2+KU*Math.max(0,y-.04)**2+1.2*Math.max(0,-.45-y)**2+(L.n1.y>.7?10*Math.max(0,(Math.min(L.pos.y,Sh.y-.5)+.4-Sh.y)/L.la-e.y)**2:0)};
      let f=0,c=cost(0);for(let k=-11;k<=12;k++){const q=cost(k*Math.PI/12);if(q<c-1e-6){c=q;f=k*Math.PI/12}}for(let h=.13;h>.01;h/=2)for(const s of[-h,h]){const q=cost(f+s);if(q<c){c=q;f+=s}}
      cost(f);L.out=e.dot(Z_);pl.multiplyScalar(Math.cos(f)).addScaledVector(w,Math.sin(f)).normalize()}
    if(L.bd){L.bd.addScaledVector(u,-L.bd.dot(u)).normalize();const g=Math.atan2(V().crossVectors(L.bd,pl).dot(u),L.bd.dot(pl));pl.copy(L.bd.applyAxisAngle(u,clamp(g*Math.min(1,dt*14),-dt*4.5,dt*4.5)))}else L.bd=pl.clone();
    const el=V().copy(Sh).addScaledVector(u,L.la*ca).addScaledVector(pl,L.la*Math.sqrt(Math.max(0,1-ca*ca))),wq=V().copy(Sh).addScaledVector(u,d),a=V().subVectors(el,Sh),b=V().subVectors(wq,el),nn=V().crossVectors(a,b);L.gap=wq.distanceTo(wr);L.sh=Sh;
    {const A0=L.A0,an=a.clone().normalize(),bn=b.clone().normalize(),hq=frame(a,nn).multiply(L.F0),hl=frame(b,nn).multiply(L.F1||(L.F1=frame(V().subVectors(L.J[2],L.J[1]),V().crossVectors(V().subVectors(L.J[1],L.J[0]),V().subVectors(L.J[2],L.J[1]))).invert())),sq=Q().setFromUnitVectors(tmp.copy(A0).applyQuaternion(g.q),an).multiply(g.q),w=Math.sin(about(hq.clone().multiply(sq.invert()),an));
      L.r1=L.r1===undefined?w:L.r1+clamp((w-L.r1)*Math.min(1,dt*16),-dt*6,dt*6);const un=Q().setFromAxisAngle(an,-L.r1);L.up.q.copy(un).multiply(hq);L.ft.q.copy(F).multiply(turn(L.ax,L.lift));
      const lq=Q().setFromUnitVectors(tmp.copy(bn).applyQuaternion(un),bn).multiply(un).multiply(hl),y=.5*Math.sin(about(L.ft.q.clone().multiply(lq.clone().invert()),bn));L.r2=L.r2===undefined?y:L.r2+clamp((y-L.r2)*Math.min(1,dt*16),-dt*6,dt*6);L.lo.q.setFromAxisAngle(bn,L.r2).multiply(lq)}
    const ft=L.ft.q,lm=G2.m===4||dm4(L)?4:mode(L.fore?S:body[3].s)===2&&L.pos.y<5.8?2:0,fp=wq.clone(),fu=tA.set(0,1,0).applyQuaternion(F).clone();L.toes.forEach((t,j)=>{const b=t,base=L.curl*(.78+.11*j),at=V().subVectors(b.J,L.J[2]).applyQuaternion(ft).add(fp);b.off=b.off||0;let a=b.off*.8;for(let n=0;n<4;n++){const g=tmp.copy(b.reach).applyQuaternion(tq2.copy(F).multiply(turn(L.ax,base+a))),len=b.len;let need=0;for(const f of[1,.6]){const x=at.x+g.x*f,y=at.y+g.y*f,z=at.z+g.z*f,d=.13-solid(x,y,z,lm);if(d>0&&d<1.2){const s=grad(x,y,z,lm).dot(fu);if(s>.15)need=Math.max(need,d/(len*f))}}if(!need)break;a-=need}
      a=clamp(a,-1.2,0);b.off+=clamp(a-b.off,-12*dt,5*dt);b.q.copy(F).multiply(turn(L.ax,base+b.off))})}
  // into the bones
  breath+=dt*(aim.lid>.9?.38:.62);const swell=1+.035*(.5-.5*Math.cos(TAU*breath));B.breath.o.scale.set(swell,1,swell);
  for(const b of order){b.o.quaternion.copy(b.q).multiply(b.W);if(b.up)b.o.quaternion.premultiply(Q().copy(b.up.q).multiply(b.up.W).invert())}
  for(const L of legs){const b=L.up;b.o.position.copy(b.p).sub(b.up.p).applyQuaternion(Q().copy(b.up.q).multiply(b.up.W).invert()).multiplyScalar(.01)}
  B.hips.o.position.copy(B.hips.p).multiplyScalar(.01).applyMatrix4(rootInv);
  for(const n of['throat','gular']){const b=B[n];b.o.position.copy(b.at);if(gape>0)b.o.position.add(V(0,-.0074*gape,0).applyQuaternion(B.head.q).applyQuaternion(Q().copy(b.up.q).multiply(b.up.W).invert()))}
  if(folds)folds.morphTargetInfluences[folds.morphTargetDictionary.folds]=fold.value=gape;
  me.pos.copy(B.spine.p).lerp(B.neck.p,.45).multiplyScalar(.01);me.moving=sp>.1||legs.some(L=>L.q<1);me.doing=doing};
const me={want:null,log:null,update,pos:V(),moving:false,doing:'',debug:{fat,toeTip,bed,mode,solid,under,rim,B,legs,far,ground,now,aim,body,tail,joints,get S(){return S},get v(){return v},get goal(){return goal}}};
update(0);return me};
