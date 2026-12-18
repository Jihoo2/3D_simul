import bpy

RIG_NAME = "Human.rig"
CHAIN = ["root", "spine05", "spine04", "spine03", "spine02", "spine01", "neck01", "head"]
FRAMES = (120, 150, 183)


def heights(rig):
    mw = rig.matrix_world
    return [(mw @ rig.pose.bones[n].head).z * 100 for n in CHAIN]


def main():
    rig, scene = bpy.data.objects[RIG_NAME], bpy.context.scene
    print("[probe] 캐릭터 척추 높이(cm):", " / ".join(CHAIN))
    for f in FRAMES:
        scene.frame_set(f)
        print(f"[probe] {f:4d}", " ".join(f"{h:6.1f}" for h in heights(rig)))


main()
