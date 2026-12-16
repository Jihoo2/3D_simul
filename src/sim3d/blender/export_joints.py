import sys
from pathlib import Path

import bpy
import numpy as np

RIG_NAME = "Human.rig"
DEFAULT_CLIP = "test_01"
# COCO 17점 중 몸통·팔다리 12점(5~16번) 순서
COCO_BONES = [
    "upperarm01.L", "upperarm01.R", "lowerarm01.L", "lowerarm01.R", "wrist.L", "wrist.R",
    "upperleg01.L", "upperleg01.R", "lowerleg01.L", "lowerleg01.R", "foot.L", "foot.R",
]


def project_root():
    return Path(bpy.data.filepath).parents[1]


def clip_id_from_args():
    argv = sys.argv
    return argv[argv.index("--") + 1] if "--" in argv else DEFAULT_CLIP


def out_path(clip_id):
    return project_root() / "outputs" / clip_id / "char_joints.npz"


def bone_heads(rig):
    mw = rig.matrix_world
    return [list(mw @ rig.pose.bones[name].head) for name in COCO_BONES]


def collect(rig, scene):
    frames = []
    for f in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(f)
        frames.append(bone_heads(rig))
    return np.array(frames, dtype=np.float32)


def main():
    clip_id = clip_id_from_args()
    joints = collect(bpy.data.objects[RIG_NAME], bpy.context.scene)
    np.savez(out_path(clip_id), joints=joints)
    print(f"[export] {clip_id} 관절 {joints.shape}")


main()
