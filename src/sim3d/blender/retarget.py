import json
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
    "toe1-1.L": 10, "toe1-1.R": 11,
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
TOES = {"L": "toe1-1.L", "R": "toe1-1.R"}
FINGER_CURL = {"1": 25, "2": 30, "3": 20}
THUMB_CURL = 10
HAND_SIDES = ("L", "R")
ANKLE_MARGIN = 0.03
CONTACT_NEAR = 0.15
CONTACT_FAR = 0.25
LYING_FULL = 0.26
LYING_NONE = 0.64
LYING_ENTER = 0.70
LYING_EXIT = 0.82
BACK_NEAR = 0.45
SEAT_TOP = 0.15
STRAIGHT_BEND = math.radians(35)
TWIST_LIMIT = math.radians(80)
LYING_RAMP = 7
SHOULDER_BONE = "upperarm01.L"
FLAT_BONES = ("spine05", "spine04", "spine03", "spine02", "spine01",
              "neck01", "neck02", "neck03", "head", "clavicle.L", "clavicle.R")
TILT_BINS = 10
TORSO_FIX_BONES = ()
TORSO_RADIUS = 0.20
NECK_BONE = "neck01"
BONE_AXIS = Vector((0, 1, 0))

Y_UP_TO_Z_UP = Quaternion((1, 0, 0), np.pi / 2)


# 1. 불러오기
def save_stats(clip_id, stats):
    out = project_root() / "outputs" / clip_id / "retarget_stats.json"
    out.write_text(json.dumps(stats, indent=1))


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


def torso_correction(rig, rest_joints):
    bones = rig.pose.bones
    ref_dir = (bones[NECK_BONE].head - bones[ROOT_BONE].head).normalized()
    seg = rest_joints[12] - rest_joints[0]
    return ref_dir.rotation_difference((Y_UP_TO_Z_UP @ Vector(seg.tolist())).normalized())


def with_torso(corr, fix):
    return {**corr, **{name: fix for name in TORSO_FIX_BONES}}


def with_toes(corr):
    return {**corr, **{toe: corr[LEGS[side][2]] for side, toe in TOES.items()}}


# 손가락: 데이터가 없으므로 살짝 오므린 편한 손 모양으로 고정
def head_of(rig, name):
    return rig.pose.bones[name].head


def palm_axis(rig, side):
    lateral = (head_of(rig, f"finger5-1.{side}") - head_of(rig, f"finger2-1.{side}")).normalized()
    along = (head_of(rig, f"finger3-3.{side}") - head_of(rig, f"finger3-1.{side}")).normalized()
    normal = along.cross(lateral)
    thumb = head_of(rig, f"finger1-3.{side}") - head_of(rig, f"finger2-1.{side}")
    if normal.dot(thumb) < 0:
        normal = -normal
    return along.cross(normal).normalized()


def curl_angle(name):
    finger, joint = name.split(".")[0].replace("finger", "").split("-")
    return THUMB_CURL if finger == "1" else FINGER_CURL[joint]


def curled_basis(pb, axis):
    world = pb.matrix.to_quaternion()
    basis = pb.matrix_basis.to_quaternion()
    local_axis = (basis @ world.inverted()) @ axis
    return Quaternion(local_axis, math.radians(curl_angle(pb.name))) @ basis


def relaxed_hands(rig, ref):
    out = dict(ref)
    for side in HAND_SIDES:
        axis = palm_axis(rig, side)
        for pb in rig.pose.bones:
            if pb.name.startswith("finger") and pb.name.endswith(f".{side}"):
                out[pb.name] = (ref[pb.name][0], curled_basis(pb, axis).to_matrix().to_4x4())
    return out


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
    hip_z = rig.pose.bones[LEGS["L"][0]].head.z
    body = (co[:, 2] > knee_z) & (np.abs(co[:, 0]) < shoulder_x)
    seat = body & (co[:, 2] < hip_z + SEAT_TOP)
    feet_zone = co[:, 2] < ankle_z + ANKLE_MARGIN
    feet = {"L": feet_zone & (co[:, 0] > 0), "R": feet_zone & (co[:, 0] < 0)}
    return body, seat, feet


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


def bone_head(rig, name):
    return rig.matrix_world @ rig.pose.bones[name].head


def torso_axis(rig):
    return np.array(bone_head(rig, NECK_BONE) - bone_head(rig, ROOT_BONE))


def back_profile(xyz, root, axis):
    t = (xyz - root) @ axis / (axis @ axis)
    dist = np.linalg.norm(xyz - (root + np.outer(np.clip(t, 0, 1), axis)), axis=1)
    near = dist < TORSO_RADIUS
    centers, lows = [], []
    for i in range(TILT_BINS):
        sel = near & (t >= i / TILT_BINS) & (t < (i + 1) / TILT_BINS)
        if sel.any():
            centers.append((i + 0.5) / TILT_BINS)
            lows.append(xyz[sel, 2].min())
    return np.array(centers), np.array(lows)


def back_tilt(rig, xyz):
    axis = torso_axis(rig)
    t, lows = back_profile(xyz, np.array(bone_head(rig, ROOT_BONE)), axis)
    if len(t) < 3:
        return 0.0
    rise = np.polyfit(t, lows, 1)[0]
    return math.atan2(rise, max(float(np.hypot(axis[0], axis[1])), 1e-3))


def back_height(rig, xyz):
    t, lows = back_profile(xyz, np.array(bone_head(rig, ROOT_BONE)), torso_axis(rig))
    return float(lows.max()) if len(lows) else 1.0


def flat_axis(rig):
    axis = Vector(torso_axis(rig).tolist()).cross(Vector((0, 0, 1)))
    return axis.normalized() if axis.length > 1e-6 else None


def measure_frame(rig, basis, delta, rest, masks):
    apply_frame(rig, basis, delta, rest)
    xyz = vertex_xyz(rig)
    z = xyz[:, 2]
    body, seat, feet = masks
    return {
        "low": float(z.min()),
        "body_low": float(z[body].min()),
        "seat_low": float(z[seat].min()),
        "foot_low": {side: float(z[mask].min()) for side, mask in feet.items()},
        "upright": torso_upright(rig),
        "tilt": back_tilt(rig, xyz),
        "back_high": back_height(rig, xyz),
        "flat_axis": flat_axis(rig),
        "legs": {side: leg_positions(rig, side) for side in LEGS},
    }


def contact_weight(gap):
    t = (gap - CONTACT_NEAR) / (CONTACT_FAR - CONTACT_NEAR)
    return 1.0 - min(max(t, 0.0), 1.0)


def lying_weight(upright):
    t = (upright - LYING_FULL) / (LYING_NONE - LYING_FULL)
    return 1.0 - min(max(t, 0.0), 1.0)


def contact_lift(m, lying):
    seat_gap = m["seat_low"] - m["low"]
    sit = -(m["low"] + contact_weight(seat_gap) * seat_gap)
    return (1 - lying) * sit + lying * -m["body_low"]


def lying_states(measures):
    on, states = False, []
    for m in measures:
        near_floor = m["back_high"] < BACK_NEAR
        if not on and near_floor and m["upright"] < LYING_ENTER:
            on = True
        elif on and m["upright"] > LYING_EXIT:
            on = False
        states.append(1.0 if on else 0.0)
    return list(smooth(states, LYING_RAMP))


def flat_angle(m, lying):
    return m["tilt"] * lying


def flat_override(axis, angle):
    if axis is None or abs(angle) < 1e-4:
        return {}
    q = Quaternion(axis, -angle)
    return {name: q for name in FLAT_BONES}


def flat_overrides(measures, lyings):
    angles = smooth([flat_angle(m, w) for m, w in zip(measures, lyings)])
    return [flat_override(m["flat_axis"], a) for m, a in zip(measures, angles)], angles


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


def knee_bend(hip, knee, ankle):
    return (knee - hip).angle(ankle - knee)


def hip_lift(hip, ankle, sink):
    leg = ankle - hip
    axis = leg.cross(Vector((0, 0, 1)))
    if axis.length < 1e-6:
        return Quaternion()
    goal = min(max((ankle.z + sink - hip.z) / leg.length, -1.0), 1.0)
    angle = math.asin(goal) - math.asin((ankle.z - hip.z) / leg.length)
    return Quaternion(axis.normalized(), angle)


def twist_candidates(hip, knee, ankle, goal):
    axis = (knee - hip).normalized()
    shin = ankle - knee
    par = axis * shin.dot(axis)
    perp = shin - par
    a, b = perp.z, axis.cross(perp).z
    c = goal - knee.z - par.z
    r = math.hypot(a, b)
    if r < 1e-6:
        return axis, [0.0]
    base = math.atan2(b, a)
    if c >= r:
        return axis, [base]
    spread = math.acos(max(c / r, -1.0))
    return axis, [base + spread, base - spread]


def pick_twist(angles, prev):
    angles = [math.remainder(x, math.tau) for x in angles]
    ref = 0.0 if prev is None else prev
    best = min(angles, key=lambda x: abs(math.remainder(x - ref, math.tau)))
    return min(max(best, -TWIST_LIMIT), TWIST_LIMIT)


def bent_fix(hip, knee, ankle, sink, prev):
    goal = ankle.z + sink
    axis, angles = twist_candidates(hip, knee, ankle, goal)
    angle = pick_twist(angles, prev)
    q_twist = Quaternion(axis, angle)
    new_ankle = knee + q_twist @ (ankle - knee)
    rest = goal - new_ankle.z
    q_lift = hip_lift(hip, new_ankle, rest) if rest > 0 else Quaternion()
    return q_lift @ q_twist, angle


def lying_runs(lyings):
    runs, start = [], None
    for i, w in enumerate(lyings):
        if w > 0.01 and start is None:
            start = i
        if w <= 0.01 and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(lyings)))
    return runs


def run_is_straight(measures, run, side):
    bends = [knee_bend(*measures[i]["legs"][side]) for i in range(*run)]
    return float(np.median(bends)) < STRAIGHT_BEND


def segment_modes(measures, lyings):
    modes = [{} for _ in measures]
    for run in lying_runs(lyings):
        for side in LEGS:
            straight = run_is_straight(measures, run, side)
            for i in range(*run):
                modes[i][side] = straight
    return modes


def lying_rotation(m, side, sink, straight, prev):
    hip, knee, ankle = m["legs"][side]
    if straight:
        return hip_lift(hip, ankle, sink), None
    return bent_fix(hip, knee, ankle, sink, prev)


def side_overrides(m, side, sink, lying, straight, prev):
    thigh, shin, foot = LEGS[side]
    q_thigh, q_shin = leg_rotations(*m["legs"][side], sink)
    if lying <= 0.01:
        return {thigh: q_thigh, shin: q_shin}, None
    q_lie, angle = lying_rotation(m, side, sink, straight, prev)
    q_foot = Quaternion().slerp(q_lie, lying)
    return {thigh: q_thigh.slerp(q_lie, lying), shin: q_shin.slerp(q_lie, lying),
            foot: q_foot, TOES[side]: q_foot}, angle


def leg_override_track(measures, lifts, lyings):
    modes = segment_modes(measures, lyings)
    prev = {side: None for side in LEGS}
    track = []
    for m, lift, lying, mode in zip(measures, lifts, lyings, modes):
        frame = {}
        for side in LEGS:
            sink = foot_sink(m, side, lift)
            if sink <= 0:
                prev[side] = None
                continue
            rot, prev[side] = side_overrides(m, side, sink, lying, mode.get(side, False), prev[side])
            frame.update(rot)
        track.append(frame)
    return track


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
    torso_fix = torso_correction(rig, motion["rest_joints"])
    masks = leg_masks(rig)
    rest = rest_rotations(rig)
    bones = ordered_bones(rig)
    worlds = [world_rotations(r, j) for r, j in zip(motion["root_quat"], motion["joint_quat"])]
    corr = with_toes(with_torso(rest_corrections(ref, motion["rest_joints"]), torso_fix))
    ref = relaxed_hands(rig, ref)
    bases = [solve_frame(bones, world, ref, rest, corr) for world in worlds]

    new_action(rig, clip_id)
    reset_to_reference(rig, ref)
    apply_frame(rig, bases[0], Vector(), rest)
    ratio = (root_height(rig) - lowest_point(rig)) / float(motion["pelvis_height"])
    deltas = scale_deltas(root_deltas(motion["transl"]), ratio)
    measures = [measure_frame(rig, b, d, rest, masks) for b, d in zip(bases, deltas)]
    lyings = lying_states(measures)
    flats, angles = flat_overrides(measures, lyings)
    print(f"[retarget] 누운 상태 프레임 {sum(w > 0.5 for w in lyings)}개")
    print(f"[retarget] 누운 자세 등 펴기 최대 {math.degrees(max(map(abs, angles))):.1f}°")
    bases = [solve_frame(bones, w, ref, rest, corr, f) for w, f in zip(worlds, flats)]
    measures = [measure_frame(rig, b, d, rest, masks) for b, d in zip(bases, deltas)]
    lifts = smooth([contact_lift(m, w) for m, w in zip(measures, lyings)])
    foot_fix = max(0.0, max_sink(measures, lifts)) * 100
    flat_deg = math.degrees(max(map(abs, angles)))
    print(f"[retarget] {clip_id} scale ratio = {ratio:.3f}, 최대 발 보정 = {foot_fix:.1f}cm")
    save_stats(clip_id, {"scale_ratio": ratio, "foot_fix_cm": foot_fix, "flat_deg": flat_deg, "frames": len(worlds)})

    legs = leg_override_track(measures, lifts, lyings)
    for frame, (world, delta, lift, flat, leg) in enumerate(zip(worlds, deltas, lifts, flats, legs), start=1):
        basis = solve_frame(bones, world, ref, rest, corr, {**flat, **leg})
        apply_frame(rig, basis, delta + Vector((0, 0, lift)), rest)
        key_frame(rig, frame)
    setup_scene(motion["fps"], len(worlds))

main()
