import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

RIG_NAME = "Human.rig"
DEFAULT_CLIP = "test_01"
FRAMES = [1, 60, 100, 150]

SEGMENTS = [
    ("몸통", (0, 9), ("root", "spine01")),
    ("목", (12, 15), ("neck01", "head")),
    ("허벅지.L", (1, 4), ("upperleg01.L", "lowerleg01.L")),
    ("정강이.L", (4, 7), ("lowerleg01.L", "foot.L")),
    ("허벅지.R", (2, 5), ("upperleg01.R", "lowerleg01.R")),
    ("정강이.R", (5, 8), ("lowerleg01.R", "foot.R")),
    ("위팔.L", (16, 18), ("upperarm01.L", "lowerarm01.L")),
    ("아래팔.L", (18, 20), ("lowerarm01.L", "wrist.L")),
    ("위팔.R", (17, 19), ("upperarm01.R", "lowerarm01.R")),
    ("아래팔.R", (19, 21), ("lowerarm01.R", "wrist.R")),
]


def project_root():
    return Path(bpy.data.filepath).parents[1]


def clip_id_from_args():
    argv = sys.argv
    return argv[argv.index("--") + 1] if "--" in argv else DEFAULT_CLIP


def load_joints(clip_id):
    return np.load(project_root() / "outputs" / clip_id / "smpl_rot.npz")["joints"]


def to_z_up(p):
    return Vector((float(p[0]), -float(p[2]), float(p[1])))


def smpl_dir(joints, frame, a, b):
    return (to_z_up(joints[frame - 1, b]) - to_z_up(joints[frame - 1, a])).normalized()


def rig_dir(rig, a, b):
    mw = rig.matrix_world
    return (mw @ rig.pose.bones[b].head - mw @ rig.pose.bones[a].head).normalized()


def angle_deg(u, v):
    return math.degrees(u.angle(v))


def report_frame(rig, joints, frame):
    bpy.context.scene.frame_set(frame)
    rows = []
    for name, (ja, jb), (ba, bb) in SEGMENTS:
        rows.append(f"{name} {angle_deg(smpl_dir(joints, frame, ja, jb), rig_dir(rig, ba, bb)):5.1f}")
    print(f"[frame {frame}] " + " | ".join(rows))


def main():
    rig = bpy.data.objects[RIG_NAME]
    joints = load_joints(clip_id_from_args())
    for frame in FRAMES:
        report_frame(rig, joints, frame)


main()
