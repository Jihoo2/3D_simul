import sys
from pathlib import Path

import bpy
import numpy as np

DEFAULT_CLIP = "test_01"
HIDDEN_COLLECTIONS = ("smpl_skeleton",)


def project_root():
    return Path(bpy.data.filepath).parents[1]


def clip_id_from_args():
    argv = sys.argv
    return argv[argv.index("--") + 1] if "--" in argv else DEFAULT_CLIP


def clip_dir(clip_id):
    return project_root() / "outputs" / clip_id


def video_size(clip_id):
    return np.load(clip_dir(clip_id) / "smpl_rot.npz")["video_size"]


def require_camera():
    if bpy.context.scene.camera is None:
        raise RuntimeError("씬에 카메라가 없습니다. 카메라를 추가하고 Active Camera로 지정하세요.")


def hide_helpers():
    for name in HIDDEN_COLLECTIONS:
        if name in bpy.data.collections:
            bpy.data.collections[name].hide_render = True


def setup_resolution(size):
    render = bpy.context.scene.render
    render.resolution_x, render.resolution_y = int(size[0]), int(size[1])
    render.resolution_percentage = 100


def frames_dir(clip_id):
    return clip_dir(clip_id) / "character_frames"


def clear_frames(clip_id):
    for png in frames_dir(clip_id).glob("*.png"):
        png.unlink()


def setup_output(clip_id):
    render = bpy.context.scene.render
    render.image_settings.file_format = "PNG"
    render.filepath = str(frames_dir(clip_id)) + "/"


def main():
    clip_id = clip_id_from_args()
    require_camera()
    hide_helpers()
    setup_resolution(video_size(clip_id))
    clear_frames(clip_id)
    setup_output(clip_id)
    bpy.ops.render.render(animation=True)


main()
