import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

DEFAULT_CLIP = "test_01"
SENSOR_WIDTH = 36.0
CV_TO_BLENDER = Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))


def project_root():
    return Path(bpy.data.filepath).parents[1]


def clip_id_from_args():
    argv = sys.argv
    return argv[argv.index("--") + 1] if "--" in argv else DEFAULT_CLIP


def load_camera(clip_id):
    return json.loads((project_root() / "outputs" / clip_id / "camera.json").read_text())


def world_matrix(R, t):
    R, t = Matrix(R), Vector(t)
    m = (R.transposed() @ CV_TO_BLENDER).to_4x4()
    m.translation = -(R.transposed() @ t)
    return m


def set_lens(cam_data, K, size):
    w, h = size
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = SENSOR_WIDTH
    cam_data.lens = K[0][0] * SENSOR_WIDTH / w
    cam_data.shift_x = (w / 2 - K[0][2]) / max(w, h)
    cam_data.shift_y = (K[1][2] - h / 2) / max(w, h)
    cam_data.clip_start = 0.05


def detach(obj):
    obj.animation_data_clear()
    obj.constraints.clear()
    obj.parent = None


FLOOR_NAMES = ("plane", "floor", "바닥")
FLOOR_SCALE = 20.0


def enlarge_floor():
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj.parent is None and obj.name.lower().startswith(FLOOR_NAMES):
            obj.scale.x *= FLOOR_SCALE
            obj.scale.y *= FLOOR_SCALE
            print(f"[camera] 바닥 넓힘: {obj.name}")


def main():
    cam = load_camera(clip_id_from_args())
    obj = bpy.context.scene.camera
    detach(obj)
    obj.matrix_world = world_matrix(cam["R"], cam["t"])
    set_lens(obj.data, cam["K"], cam["size"])
    enlarge_floor()
    print(f"[camera] 재투영 오차 중앙값 {cam['error_px']:.1f}px")


main()
