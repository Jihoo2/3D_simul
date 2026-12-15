import subprocess
import sys

from sim3d import paths


def demo_command(clip_id):
    return [sys.executable, "tools/demo/demo.py", f"--video={paths.video_path(clip_id)}", "-s"]


def extract(clip_id):
    subprocess.run(demo_command(clip_id), cwd=paths.GVHMR_DIR, check=True)
    return paths.gvhmr_result_path(clip_id)


if __name__ == "__main__":
    print(extract(sys.argv[1]))
