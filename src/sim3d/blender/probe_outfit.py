import bpy

rig = bpy.data.objects["Human.rig"]
for o in rig.children_recursive:
    if o.type != "MESH":
        continue
    mods = [m.type for m in o.modifiers]
    slots = [(s.link, s.material.name if s.material else None) for s in o.material_slots]
    attrs = [a.name for a in o.data.color_attributes]
    print(f"[probe] {o.name}: 정점 {len(o.data.vertices)}, 렌더숨김 {o.hide_render}, 모디파이어 {mods}")
    print(f"[probe]   슬롯 {slots}, 색속성 {attrs}")
