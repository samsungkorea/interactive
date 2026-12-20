// MCL39 → web: bake transforms, split each wheel into its own hub-centred node, simplify, webp, meshopt
import {NodeIO,Document} from '@gltf-transform/core';
import {ALL_EXTENSIONS} from '@gltf-transform/extensions';
import {flatten,clearNodeTransform,weld,simplify,textureCompress,meshopt,dedup,prune,getBounds,join} from '@gltf-transform/functions';
import {MeshoptEncoder,MeshoptSimplifier} from 'meshoptimizer';
import sharp from 'sharp';
const [,,src,dst,ratioArg,texArg]=process.argv;
const RATIO=+ratioArg||.3,TEX=+texArg||1024;
await MeshoptEncoder.ready;await MeshoptSimplifier.ready;
const io=new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({'meshopt.encoder':MeshoptEncoder,'meshopt.decoder':MeshoptEncoder});
const doc=await io.read(src);const root=doc.getRoot();const scene=root.listScenes()[0];
const groupOf=new Map();
for(const n of root.listNodes())if(n.getMesh())groupOf.set(n,n.getParentNode()?.getName()||'');
await doc.transform(flatten());
for(const n of root.listNodes())if(n.getMesh())clearNodeTransform(n);
// subset of a primitive by triangle predicate
function subset(prim,keep){
  const idx=prim.getIndices(),pos=prim.getAttribute('POSITION');const ia=idx.getArray();
  const map=new Map(),order=[],out=[];
  for(let t=0;t<ia.length;t+=3){if(!keep(ia[t],ia[t+1],ia[t+2],pos))continue;
    for(let k=0;k<3;k++){const v=ia[t+k];if(!map.has(v)){map.set(v,order.length);order.push(v);}out.push(map.get(v));}}
  if(!out.length)return null;
  const np=doc.createPrimitive().setMaterial(prim.getMaterial()).setMode(prim.getMode());
  for(const sem of prim.listSemantics()){const a=prim.getAttribute(sem),el=a.getElementSize(),src=a.getArray();
    const arr=new src.constructor(order.length*el);order.forEach((v,i)=>{for(let e=0;e<el;e++)arr[i*el+e]=src[v*el+e];});
    np.setAttribute(sem,doc.createAccessor().setType(a.getType()).setArray(arr).setNormalized(a.getNormalized()).setBuffer(a.getBuffer()));}
  np.setIndices(doc.createAccessor().setType('SCALAR').setArray(order.length>65535?new Uint32Array(out):new Uint16Array(out)).setBuffer(idx.getBuffer()));
  return np;}
const cx=(a,b,c,pos)=>(pos.getElement(a,[])[0]+pos.getElement(b,[])[0]+pos.getElement(c,[])[0])/3;
const WHEELS={rear_tire_7:'R',front_tire_8:'F',front_wheel_windlet_0:'W'};
const parts={};
for(const [n,g] of groupOf){const tag=WHEELS[g];if(!tag)continue;
  for(const side of[-1,1]){const key=tag+(side<0?'L':'R');parts[key]??=doc.createMesh(key);
    for(const p of n.getMesh().listPrimitives()){const s=subset(p,(a,b,c,pos)=>Math.sign(cx(a,b,c,pos))===side);if(s)parts[key].addPrimitive(s);}}
  n.getMesh().dispose();n.dispose();}
// hub centre of each wheel from its tyre; shift geometry so node origin = hub
const hub={};
for(const k of['RL','RR','FL','FR']){const tmp=doc.createNode().setMesh(parts[k[0]+k[1]]);const b=getBounds(tmp);tmp.dispose();
  hub[k]=[(b.min[0]+b.max[0])/2,(b.min[1]+b.max[1])/2,(b.min[2]+b.max[2])/2];}
const shifted=new Set();
for(const [k,m] of Object.entries(parts)){const h=k[0]==='W'?hub['F'+k[1]]:hub[k];
  for(const p of m.listPrimitives()){const a=p.getAttribute('POSITION');if(shifted.has(a))continue;shifted.add(a);const arr=a.getArray();
    for(let i=0;i<arr.length;i+=3){arr[i]-=h[0];arr[i+1]-=h[1];arr[i+2]-=h[2];}}
  const node=doc.createNode('wheel_'+k).setMesh(m).setTranslation(h);scene.addChild(node);}
console.log('hubs',JSON.stringify(hub));
await doc.transform(
  dedup(),weld(),
  simplify({simplifier:MeshoptSimplifier,ratio:RATIO,error:.0008,lockBorder:false}),
  prune(),
  textureCompress({encoder:sharp,targetFormat:'webp',resize:[TEX,TEX],quality:82}),
  meshopt({encoder:MeshoptEncoder,level:'medium'}));
let tri=0;for(const m of root.listMeshes())for(const p of m.listPrimitives())tri+=(p.getIndices()?.getCount()||0)/3;console.log('tris',tri);
await io.write(dst,doc);
