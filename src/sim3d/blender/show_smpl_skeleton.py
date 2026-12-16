import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

DEFAULT_CLIP = "test_01"
COLLECTION = "smpl_skeleton"
SIDE_OFFSET = Vector((1.0, 0, 0))


def project_root():
    return Path(bpy.data.filepath).parents[1]


def clip_id_from_args():
    argv = sys.argv
    return argv[argv.index("--") + 1] if "--" in argv else DEFAULT_CLIP


def load_joints(clip_id):
    return np.load(project_root() / "outputs" / clip_id / "smpl_rot.npz")["joints"]


def to_z_up(p):
    return Vector((float(p[0]), -float(p[2]), float(p[1])))


def start_offset(joints):
    pelvis = to_z_up(joints[0, 0])
    return SIDE_OFFSET - Vector((pelvis.x, pelvis.y, 0))


def fresh_collection():
    if COLLECTION in bpy.data.collections:
        old = bpy.data.collections[COLLECTION]
        for obj in list(old.objects):
            bpy.data.objects.remove(obj)
        bpy.data.collections.remove(old)
    coll = bpy.data.collections.new(COLLECTION)
    bpy.context.scene.collection.children.link(coll)
    return coll


def make_joint(coll, index):
    empty = bpy.data.objects.new(f"smpl_j{index:02d}", None)
    empty.empty_display_type = "SPHERE"
    empty.empty_display_size = 0.03
    coll.objects.link(empty)
    return empty


def key_joint(empty, track, offset):
    for frame, p in enumerate(track, start=1):
        empty.location = to_z_up(p) + offset
        empty.keyframe_insert("location", frame=frame)


def main():
    joints = load_joints(clip_id_from_args())
    coll = fresh_collection()
    offset = start_offset(joints)
    for i in range(joints.shape[1]):
        key_joint(make_joint(coll, i), joints[:, i], offset)


main()
