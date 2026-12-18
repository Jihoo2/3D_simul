import os
import subprocess
import sys

from sim3d import paths

BLENDER_EXE = os.getenv("BLENDER_EXE", "/mnt/c/Program Files/Blender Foundation/Blender 5.2/blender.exe")


def windows_path(path):
    out = subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True)
    return out.stdout.strip()


def script_args(names):
    args = []
    for name in names:
        args += ["-P", windows_path(paths.BLENDER_SCRIPT_DIR / name)]
    return args


def run_blender(names, clip_id, *extra):
    cmd = [BLENDER_EXE, "-b", windows_path(paths.CHARACTER_BLEND), "--python-exit-code", "1",
           *script_args(names), "--", clip_id, *extra]
    subprocess.run(cmd, check=True)


def retarget_and_export(clip_id):
    run_blender(["retarget.py", "export_joints.py"], clip_id)
    return paths.char_joints_path(clip_id)


def render_with_camera(clip_id):
    run_blender(["retarget.py", "apply_camera.py", "render.py"], clip_id)
    return paths.character_frames_dir(clip_id)


if __name__ == "__main__":
    print(render_with_camera(sys.argv[1]))
