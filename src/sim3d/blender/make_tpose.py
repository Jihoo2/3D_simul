import bpy
from mathutils import Matrix, Vector

RIG_NAME = "Human.rig"
ACTION_NAME = "tpose_ref"

RIGHT = Vector((1, 0, 0))
LEFT = Vector((-1, 0, 0))
DOWN = Vector((0, 0, -1))

TARGETS = [
    ("upperarm01.L", RIGHT), ("upperarm02.L", RIGHT),
    ("lowerarm01.L", RIGHT), ("lowerarm02.L", RIGHT), ("wrist.L", RIGHT),
    ("upperarm01.R", LEFT), ("upperarm02.R", LEFT),
    ("lowerarm01.R", LEFT), ("lowerarm02.R", LEFT), ("wrist.R", LEFT),
    ("upperleg01.L", DOWN), ("upperleg02.L", DOWN),
    ("lowerleg01.L", DOWN), ("lowerleg02.L", DOWN),
    ("upperleg01.R", DOWN), ("upperleg02.R", DOWN),
    ("lowerleg01.R", DOWN), ("lowerleg02.R", DOWN),
]


def get_rig():
    return bpy.data.objects[RIG_NAME]


def bone_dir(pb):
    return (pb.tail - pb.head).normalized()


def to_armature_space(rig, world_dir):
    return (rig.matrix_world.to_3x3().inverted() @ world_dir).normalized()


def align_bone(rig, name, world_dir):
    pb = rig.pose.bones[name]
    target = to_armature_space(rig, world_dir)
    rot = bone_dir(pb).rotation_difference(target).to_matrix().to_4x4()
    pivot = Matrix.Translation(pb.head)
    pb.matrix = pivot @ rot @ pivot.inverted() @ pb.matrix
    bpy.context.view_layer.update()


def rotation_path(pb):
    return "rotation_quaternion" if pb.rotation_mode == "QUATERNION" else "rotation_euler"


def key_pose(rig):
    for pb in rig.pose.bones:
        pb.keyframe_insert("location", frame=1)
        pb.keyframe_insert(rotation_path(pb), frame=1)


def name_action(rig):
    action = rig.animation_data.action
    action.name = ACTION_NAME
    action.use_fake_user = True


def main():
    rig = get_rig()
    for name, world_dir in TARGETS:
        align_bone(rig, name, world_dir)
    key_pose(rig)
    name_action(rig)


main()
