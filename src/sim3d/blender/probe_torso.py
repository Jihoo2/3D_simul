import bpy
import numpy as np

RIG_NAME = "Human.rig"
FRAMES = (120, 150, 183)
BINS = 10
RADIUS = 0.20


def mesh_object(rig):
    return next(c for c in rig.children if c.type == "MESH")


def evaluated_xyz(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    co = np.empty(len(ev.data.vertices) * 3, dtype=np.float32)
    ev.data.vertices.foreach_get("co", co)
    mw = np.array(ev.matrix_world)
    return co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]


def head(rig, name):
    return np.array(rig.matrix_world @ rig.pose.bones[name].head)


def roll_deg(rig):
    side = head(rig, "upperarm01.L") - head(rig, "upperarm01.R")
    return np.degrees(np.arcsin(side[2] / np.linalg.norm(side)))


def along_axis(xyz, a, b):
    axis = b - a
    t = (xyz - a) @ axis / (axis @ axis)
    dist = np.linalg.norm(xyz - (a + np.outer(np.clip(t, 0, 1), axis)), axis=1)
    return t, dist


def profile(xyz, rig):
    t, dist = along_axis(xyz, head(rig, "root"), head(rig, "neck01"))
    near = dist < RADIUS
    return [xyz[near & (t >= i / BINS) & (t < (i + 1) / BINS), 2].min() * 100 for i in range(BINS)]


def main():
    rig, scene = bpy.data.objects[RIG_NAME], bpy.context.scene
    obj = mesh_object(rig)
    print("[torso] 구간별 최저 높이(cm): 골반 → 목, 롤(+는 왼쪽 어깨가 위)")
    for f in FRAMES:
        scene.frame_set(f)
        p = profile(evaluated_xyz(obj), rig)
        print(f"[torso] {f:4d}", " ".join(f"{h:5.1f}" for h in p), f"| 롤 {roll_deg(rig):5.1f}°")


main()
