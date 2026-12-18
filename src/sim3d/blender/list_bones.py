import bpy
rig = bpy.data.objects["Human.rig"]
names = [b.name for b in rig.pose.bones]
face = [n for n in names if any(k in n.lower() for k in ("eye", "ear", "nose", "jaw", "head", "neck"))]
print("[bones] 얼굴·머리 관련:", face)
