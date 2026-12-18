import bpy
rig = bpy.data.objects["Human.rig"]
names = [b.name for b in rig.pose.bones]
toes = [n for n in names if "toe" in n.lower()]
fingers = [n for n in names if any(k in n.lower() for k in ("finger", "thumb", "metacarpal"))]
print("[bones] 전체", len(names), "개")
print("[bones] 발가락:", toes)
print("[bones] 손가락:", fingers)
pb = rig.pose.bones
for n in ([t for t in toes if t.endswith(".L")][:1] + [f for f in fingers if f.endswith(".L")][:2]):
    print("[bones] 부모", n, "->", pb[n].parent.name if pb[n].parent else None, "| 회전모드", pb[n].rotation_mode)
