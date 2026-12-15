import re
import subprocess
import sys
from pathlib import Path

from sim3d import paths

TAKE_SUFFIX = re.compile(r"_take\d+$")


def clip_id_of(src):
    return TAKE_SUFFIX.sub("", Path(src).stem)


def to_constant_30fps(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-r", "30",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-an", str(dst)], check=True)


def ingest(src):
    dst = paths.video_path(clip_id_of(src))
    to_constant_30fps(src, dst)
    return dst


if __name__ == "__main__":
    for src in sys.argv[1:]:
        print(ingest(src))
