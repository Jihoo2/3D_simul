import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector

RIG_NAME = "Human.rig"
ROOT_BONE = "root"
REF_ACTION = "tpose_ref"
DEFAULT_CLIP = "test_01"

SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]

BONE_JOINT = {
    "root": 0,
    "spine05": (0, 3, 0.5), "spine04": 3, "spine03": (3, 6, 0.5),
    "spine02": (6, 9, 0.5), "spine01": 9,
    "neck01": 12, "neck02": 12, "neck03": 12, "head": 15,
    "upperleg01.L": 1, "upperleg01.R": 2,
    "lowerleg01.L": 4, "lowerleg01.R": 5,
    "foot.L": 7, "foot.R": 8,
    "clavicle.L": 13, "clavicle.R": 14,
    "upperarm01.L": 16, "upperarm01.R": 17,
    "lowerarm01.L": 18, "lowerarm01.R": 19,
    "wrist.L": 20, "wrist.R": 21,
}

SMPL_CHILD = {0: 3, 1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11, 9: 12,
              12: 15, 13: 16, 14: 17, 16: 18, 17: 19, 18: 20, 19: 21}
CORRECTED_BONES = {
    "upperleg01.L", "upperleg01.R", "lowerleg01.L", "lowerleg01.R", "foot.L", "foot.R",
    "upperarm01.L", "upperarm01.R", "lowerarm01.L", "lowerarm01.R",
}

LEGS = {
    "L": ("upperleg01.L", "lowerleg01.L", "foot.L"),
    "R": ("upperleg01.R", "lowerleg01.R", "foot.R"),
}
ANKLE_MARGIN = 0.03
CONTACT_NEAR = 0.15
CONTACT_FAR = 0.25
LYING_FULL = 0.26
LYING_NONE = 0.50
SHOULDER_BONE = "upperarm01.L"
NECK_BONE = "neck01"
BONE_AXIS = Vector((0, 1, 0))

Y_UP_TO_Z_UP = Quaternion((1, 0, 0), np.pi / 2)


# 1. 불러오기
def project_root():
    return Path(bpy.data.filepath).parents[1]


def clip_id_from_args():
    argv = sys.argv
    return argv[argv.index("--") + 1] if "--" in argv else DEFAULT_CLIP


def load_motion(clip_id):
    return np.load(project_root() / "outputs" / clip_id / "smpl_rot.npz")


def get_rig():
    return bpy.data.objects[RIG_NAME]


# 2. 좌표축 변환
def to_blender_axes(q):
    return Y_UP_TO_Z_UP @ q @ Y_UP_TO_Z_UP.inverted()


def root_deltas(transl):
    rel = transl - transl[0]
    return [Y_UP_TO_Z_UP @ Vector(v.tolist()) for v in rel]


# 3. 월드 회전 계산 (FK)
def world_rotations(root_wxyz, joint_wxyz):
    world = [Quaternion(root_wxyz.tolist())]
    for i in range(1, 22):
        world.append(world[SMPL_PARENTS[i]] @ Quaternion(joint_wxyz[i - 1].tolist()))
    return [to_blender_axes(q) for q in world]


# 4. 기준 자세 (tpose_ref + SMPL 기준 자세 보정)
def capture_reference(rig):
    rig.animation_data_create().action = bpy.data.actions[REF_ACTION]
    bpy.context.scene.frame_set(1)
    return {pb.name: (pb.matrix.to_quaternion(), pb.matrix_basis.copy()) for pb in rig.pose.bones}


def rest_rotations(rig):
    return {b.name: b.matrix_local.to_quaternion() for b in rig.data.bones}


def primary_joint(spec):
    return spec if isinstance(spec, int) else spec[0]


def joint_rotation(world, spec):
    if isinstance(spec, int):
        return world[spec]
    a, b, t = spec
    return world[a].slerp(world[b], t)


def smpl_rest_dir(rest_joints, joint):
    seg = rest_joints[SMPL_CHILD[joint]] - rest_joints[joint]
    return (Y_UP_TO_Z_UP @ Vector(seg.tolist())).normalized()


def rest_correction(ref_quat, rest_joints, joint):
    ref_dir = ref_quat @ BONE_AXIS
    return ref_dir.rotation_difference(smpl_rest_dir(rest_joints, joint))


def rest_corrections(ref, rest_joints):
    return {
        bone: rest_correction(ref[bone][0], rest_joints, primary_joint(spec))
        for bone, spec in BONE_JOINT.items()
        if bone in CORRECTED_BONES
    }


def ordered_bones(rig):
    return sorted(rig.pose.bones, key=lambda pb: len(pb.parent_recursive))


# 5~6. 본 매핑 + 회전 적용
def local_converter(pb, pose_rot, rest):
    if pb.parent is None:
        return rest[pb.name].inverted()
    parent = pb.parent.name
    return rest[pb.name].inverted() @ rest[parent] @ pose_rot[parent].inverted()


def solve_frame(bones, world, ref, rest, corr, overrides=None):
    overrides = overrides or {}
    pose_rot, basis = {}, {}
    for pb in bones:
        to_local = local_converter(pb, pose_rot, rest)
        if pb.name in BONE_JOINT:
            fix = corr.get(pb.name, Quaternion())
            extra = overrides.get(pb.name, Quaternion())
            pose_rot[pb.name] = extra @ joint_rotation(world, BONE_JOINT[pb.name]) @ fix @ ref[pb.name][0]
            basis[pb.name] = to_local @ pose_rot[pb.name]
        else:
            pose_rot[pb.name] = to_local.inverted() @ ref[pb.name][1].to_quaternion()
    return basis


def set_rotation(pb, q):
    if pb.rotation_mode == "QUATERNION":
        pb.rotation_quaternion = q
    else:
        pb.rotation_euler = q.to_euler(pb.rotation_mode, pb.rotation_euler)


def apply_frame(rig, basis, root_delta, rest):
    for name, q in basis.items():
        set_rotation(rig.pose.bones[name], q)
    rig.pose.bones[ROOT_BONE].location = rest[ROOT_BONE].inverted() @ root_delta


# 7. 접지 (체형 비율 + 접촉 판단 + 다리 IK)
def mesh_object(rig):
    return next(c for c in rig.children if c.type == "MESH")


def evaluated_mesh(rig):
    bpy.context.view_layer.update()
    obj = mesh_object(rig)
    return obj, obj.evaluated_get(bpy.context.evaluated_depsgraph_get())


def vertex_xyz(rig):
    _, ev = evaluated_mesh(rig)
    co = np.empty(len(ev.data.vertices) * 3, dtype=np.float32)
    ev.data.vertices.foreach_get("co", co)
    mw = np.array(ev.matrix_world)
    return co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]


def vertex_z(rig):
    return vertex_xyz(rig)[:, 2]


def lowest_point(rig):
    return float(vertex_z(rig).min())


def leg_masks(rig):
    co = vertex_xyz(rig)
    knee_z = rig.pose.bones[LEGS["L"][1]].head.z
    ankle_z = rig.pose.bones[LEGS["L"][2]].head.z
    shoulder_x = abs(rig.pose.bones[SHOULDER_BONE].head.x)
    body = (co[:, 2] > knee_z) & (np.abs(co[:, 0]) < shoulder_x)
    feet_zone = co[:, 2] < ankle_z + ANKLE_MARGIN
    feet = {"L": feet_zone & (co[:, 0] > 0), "R": feet_zone & (co[:, 0] < 0)}
    return body, feet


def root_height(rig):
    return (rig.matrix_world @ rig.pose.bones[ROOT_BONE].head).z


def scale_deltas(deltas, ratio):
    return [d * ratio for d in deltas]


def leg_positions(rig, side):
    return [rig.pose.bones[name].head.copy() for name in LEGS[side]]


def torso_upright(rig):
    mw = rig.matrix_world
    up = mw @ rig.pose.bones[NECK_BONE].head - mw @ rig.pose.bones[ROOT_BONE].head
    return up.normalized().z


def measure_frame(rig, basis, delta, rest, masks):
    apply_frame(rig, basis, delta, rest)
    z = vertex_z(rig)
    body, feet = masks
    return {
        "low": float(z.min()),
        "body_low": float(z[body].min()),
        "foot_low": {side: float(z[mask].min()) for side, mask in feet.items()},
        "upright": torso_upright(rig),
        "legs": {side: leg_positions(rig, side) for side in LEGS},
    }


def contact_weight(gap):
    t = (gap - CONTACT_NEAR) / (CONTACT_FAR - CONTACT_NEAR)
    return 1.0 - min(max(t, 0.0), 1.0)


def lying_weight(upright):
    t = (upright - LYING_FULL) / (LYING_NONE - LYING_FULL)
    return 1.0 - min(max(t, 0.0), 1.0)


def contact_lift(m):
    gap = m["body_low"] - m["low"]
    weight = max(contact_weight(gap), lying_weight(m["upright"]))
    return -(m["low"] + weight * gap)


def smooth(values, window=5):
    pad = window // 2
    padded = np.pad(np.array(values), pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def foot_sink(m, side, lift):
    return -(m["foot_low"][side] + lift)


def two_bone_ik(hip, knee, ankle, target):
    a, b = (knee - hip).length, (ankle - knee).length
    u = (target - hip).normalized()
    d = min((target - hip).length, a + b - 1e-4)
    bend = (knee - hip) - u * (knee - hip).dot(u)
    v = bend.normalized()
    cos_a = (a * a + d * d - b * b) / (2 * a * d)
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    return hip + a * (cos_a * u + sin_a * v), hip + d * u


def leg_rotations(hip, knee, ankle, sink):
    new_knee, new_ankle = two_bone_ik(hip, knee, ankle, ankle + Vector((0, 0, sink)))
    q_thigh = (knee - hip).rotation_difference(new_knee - hip)
    q_shin = (q_thigh @ (ankle - knee)).rotation_difference(new_ankle - new_knee)
    return q_thigh, q_shin @ q_thigh


def leg_overrides(m, lift):
    overrides = {}
    for side, (thigh, shin, _) in LEGS.items():
        sink = foot_sink(m, side, lift)
        if sink > 0:
            overrides[thigh], overrides[shin] = leg_rotations(*m["legs"][side], sink)
    return overrides


def max_sink(measures, lifts):
    return max(max(foot_sink(m, s, l) for s in LEGS) for m, l in zip(measures, lifts))


# 키프레임
def rotation_path(pb):
    return "rotation_quaternion" if pb.rotation_mode == "QUATERNION" else "rotation_euler"


def new_action(rig, clip_id):
    name = f"{clip_id}_motion"
    if name in bpy.data.actions:
        bpy.data.actions.remove(bpy.data.actions[name])
    rig.animation_data.action = bpy.data.actions.new(name)


def reset_to_reference(rig, ref):
    for pb in rig.pose.bones:
        pb.matrix_basis = ref[pb.name][1]
        pb.keyframe_insert("location", frame=1)
        pb.keyframe_insert(rotation_path(pb), frame=1)


def key_frame(rig, frame):
    for name in BONE_JOINT:
        pb = rig.pose.bones[name]
        pb.keyframe_insert(rotation_path(pb), frame=frame)
    rig.pose.bones[ROOT_BONE].keyframe_insert("location", frame=frame)


def setup_scene(fps, frame_count):
    scene = bpy.context.scene
    scene.render.fps = round(float(fps))
    scene.frame_start = 1
    scene.frame_end = frame_count


def main():
    clip_id = clip_id_from_args()
    motion = load_motion(clip_id)
    rig = get_rig()
    ref = capture_reference(rig)
    masks = leg_masks(rig)
    rest = rest_rotations(rig)
    bones = ordered_bones(rig)
    worlds = [world_rotations(r, j) for r, j in zip(motion["root_quat"], motion["joint_quat"])]
    corr = rest_corrections(ref, motion["rest_joints"])
    bases = [solve_frame(bones, world, ref, rest, corr) for world in worlds]

    new_action(rig, clip_id)
    reset_to_reference(rig, ref)
    apply_frame(rig, bases[0], Vector(), rest)
    ratio = (root_height(rig) - lowest_point(rig)) / float(motion["pelvis_height"])
    deltas = scale_deltas(root_deltas(motion["transl"]), ratio)
    measures = [measure_frame(rig, b, d, rest, masks) for b, d in zip(bases, deltas)]
    lifts = smooth([contact_lift(m) for m in measures])
    print(f"[retarget] {clip_id} scale ratio = {ratio:.3f}, 최대 발 보정 = {max(0.0, max_sink(measures, lifts)) * 100:.1f}cm")

    for frame, (world, delta, lift, m) in enumerate(zip(worlds, deltas, lifts, measures), start=1):
        basis = solve_frame(bones, world, ref, rest, corr, leg_overrides(m, lift))
        apply_frame(rig, basis, delta + Vector((0, 0, lift)), rest)
        key_frame(rig, frame)
    setup_scene(motion["fps"], len(worlds))

main()
