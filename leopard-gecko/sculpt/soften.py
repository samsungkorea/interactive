# wider, softer hold between limb and trunk (and a little at knee/ankle). soften.py in.glb out.glb iters [edges.json]
import sys,json,struct,numpy as np
from scipy.sparse import coo_matrix
src,out,it=sys.argv[1],sys.argv[2],int(sys.argv[3])
b=bytearray(open(src,'rb').read());n=struct.unpack('<I',b[12:16])[0];j=json.loads(b[20:20+n]);base=28+n
m=[m for m in j['meshes'] if m['name']=='leopard_gecko'][0]['primitives'][0]
def arr(a,dt,c):
    A=j['accessors'][a];v=j['bufferViews'][A['bufferView']];o=base+v['byteOffset']+A.get('byteOffset',0);return np.frombuffer(b,dt,A['count']*c,o).reshape(-1,c),o
P,_=arr(m['attributes']['POSITION'],'<f4',3);J,jo=arr(m['attributes']['JOINTS_0'],'u1',4);W,wo=arr(m['attributes']['WEIGHTS_0'],'<f4',4);I,_=arr(m['indices'],'<u4',1);I=I.reshape(-1,3)
node=[x for x in j['nodes'] if x.get('mesh') is not None and j['meshes'][x['mesh']]['name']=='leopard_gecko'][0]
nm=[j['nodes'][k]['name'] for k in j['skins'][node['skin']]['joints']];nb=len(nm)
u,inv=np.unique(np.round(P,6),axis=0,return_inverse=True);inv=inv.ravel();nu=len(u)
F=np.zeros((nu,nb));cnt=np.bincount(inv,minlength=nu)
for k in range(4):np.add.at(F,(inv,J[:,k]),W[:,k])
F/=cnt[:,None]
limb=np.array([x[:4] in('arm_','leg_') for x in nm]);foot=np.array(['_toe' in x or '_foot' in x for x in nm])
L=F[:,limb].sum(1);T=I;e=np.r_[T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]
if len(sys.argv)>4:
    rng=np.random.default_rng(1);E={}
    lu=L[inv]
    for s in('arm_L','arm_R','leg_L','leg_R'):
        c=np.array([x.startswith(s) and '_toe' not in x for x in nm]);w=F[:,c].sum(1)[inv];q=e[(w[e[:,0]]>.04)&(w[e[:,1]]>.04)];q=q[rng.choice(len(q),900,False)]
        up=[nm.index(s+t) for t in('_upper','_lower','_foot')];r=F[inv[q[:,0]]][:,up].argmax(1);E[s]=[[int(a),int(b_),['upper','lower','foot'][k]] for(a,b_),k in zip(q,r)]
    json.dump(E,open(sys.argv[4],'w'))
g=inv[e];g=g[g[:,0]!=g[:,1]];ln=np.linalg.norm(u[g[:,0]]-u[g[:,1]],axis=1);w=1/np.maximum(ln,1e-5)
A=coo_matrix((np.r_[w,w],(np.r_[g[:,0],g[:,1]],np.r_[g[:,1],g[:,0]])),shape=(nu,nu)).tocsr();A=A.multiply(1/np.maximum(np.asarray(A.sum(1)),1e-9)).tocsr()
# where: around the limb roots; feet, toes, head and tail keep theirs
Jn=[j['nodes'][k] for k in j['skins'][node['skin']]['joints']]
near=L.copy()
for _ in range(60):near=np.maximum(near*.0+A@near,near*.97)
mask=np.clip(near*8,0,1)*np.clip(1-F[:,foot].sum(1)*3,0,1)
keep=np.array([x in('head','jaw','throat','gular') for x in nm]);mask*=np.clip(1-3*F[:,keep].sum(1),0,1)
G=F.copy()
for _ in range(it):G+=mask[:,None]*.6*(A@G-G)
G[G<np.sort(G,1)[:,[-4]]]=0
G/=G.sum(1,keepdims=True)
o=np.argsort(-G,1)[:,:4];w4=np.take_along_axis(G,o,1);w4/=w4.sum(1,keepdims=True);o=np.where(w4>0,o,0)
ch=np.abs(G-F).max(1)>1e-4;s=ch[inv];J2,W2=J.copy(),W.copy();J2[s]=o[inv][s];W2[s]=w4[inv][s]
b[jo:jo+J2.nbytes]=J2.astype('u1').tobytes();b[wo:wo+W2.nbytes]=W2.astype('<f4').tobytes();open(out,'wb').write(b);print(out,'changed',ch.sum(),'of',nu,'max',np.abs(G-F).max().round(2),'median edge cm',np.median(ln)*100)
