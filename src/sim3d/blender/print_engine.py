import bpy
s = bpy.context.scene
print(f"[engine] {s.render.engine}, 월드 노드 {[n.name for n in s.world.node_tree.nodes] if s.world and s.world.use_nodes else '없음'}")
print(f"[engine] 바닥 후보 {[o.name for o in bpy.data.objects if o.type == 'MESH' and o.name.lower().startswith(('plane', 'floor'))]}")
