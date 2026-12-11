import bpy, sys
from mathutils.bvhtree import BVHTree
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[-1])
bpy.context.view_layer.update()
dg=bpy.context.evaluated_depsgraph_get()
trees={}
res=[]
for o in bpy.data.objects:
    if not o.name.startswith('L_') or o.parent is None or o.parent.type!='MESH': continue
    p=o.parent
    if p.name not in trees:
        me=p.data.copy(); me.transform(p.matrix_world)
        trees[p.name]=BVHTree.FromPolygons([v.co.copy() for v in me.vertices],[tuple(f.vertices) for f in me.polygons])
    c=o.matrix_world.translation
    loc,nor,idx,d=trees[p.name].find_nearest(c)
    inside=(c-loc).dot(nor)<0
    res.append((0.0 if inside else round(d/0.04,1),o.name,p.name))
res.sort(reverse=True)
print('GAPS',res[:12]); print('GAPN',len(res),'outside>1px',sum(r[0]>1 for r in res),'>3px',sum(r[0]>3 for r in res))
