import bpy
import numpy as np

RIG_NAME = "Human.rig"
BONES = ["root", "spine03", "spine01", "head", "upperleg01.L", "upperleg01.R", "lowerleg01.L",
         "lowerleg01.R", "foot.L", "foot.R", "lowerarm01.L", "lowerarm01.R", "wrist.L", "wrist.R"]
START = 100


def positions(rig, scene):
    mw, out = rig.matrix_world, []
    for f in range(START, scene.frame_end + 1):
        scene.frame_set(f)
        out.append([list(mw @ rig.pose.bones[b].head) for b in BONES])
    return np.array(out)


def knee_deg(p, side):
    hip, knee, ankle = (p[BONES.index(f"{n}.{side}")] for n in ("upperleg01", "lowerleg01", "foot"))
    a, b = hip - knee, ankle - knee
    return np.degrees(np.arccos(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b)))


def main():
    rig, scene = bpy.data.objects[RIG_NAME], bpy.context.scene
    p = positions(rig, scene)
    acc = np.linalg.norm(np.diff(p, 2, axis=0), axis=2) * 100
    print("[jump] 캐릭터 튐 상위 8개 (프레임, 뼈, cm)")
    for i in np.argsort(acc, axis=None)[::-1][:8]:
        f, b = np.unravel_index(i, acc.shape)
        print(f"[jump]   {START + f + 1:4d} {BONES[b]:14s} {acc[f, b]:5.1f}")
    for f in (150, scene.frame_end):
        q = p[f - START]
        print(f"[jump] {f} 오른다리 높이(cm) 엉덩이 {q[5, 2]*100:.1f} 무릎 {q[7, 2]*100:.1f} 발목 {q[9, 2]*100:.1f}, 무릎각 {knee_deg(q, 'R'):.0f}°")


main()
