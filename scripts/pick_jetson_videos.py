"""Jetson 비교용 영상을 고른다: GMDCSA-24(CC BY 4.0)에서 사람마다 낙상·일상 앞 3개씩 → data/videos/jetson/
사용: PYTHONPATH=src python scripts/pick_jetson_videos.py"""
import shutil

import cv2

from sim3d import paths

SRC, OUT, EACH = paths.DATASET_DIR / "gmdcsa24", paths.VIDEO_DIR / "jetson", 3


def folders():
    return sorted(p for p in SRC.rglob("*") if p.is_dir() and p.name.upper() in ("FALL", "ADL"))


def size(path):
    cap = cv2.VideoCapture(str(path))
    return f"{cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} {cap.get(cv2.CAP_PROP_FPS):.0f}fps {cap.get(cv2.CAP_PROP_FRAME_COUNT):.0f}프레임"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for d in folders():
        for p in sorted(d.glob("*.mp4"))[:EACH]:
            out = OUT / f"{d.name.lower()}_s{d.parent.name.split()[-1]}_{p.stem}.mp4"
            shutil.copy(p, out)
            print(out.name, size(out))
    print(f"[pick] {len(list(OUT.glob('*.mp4')))}개 → {OUT}")


if __name__ == "__main__":
    main()
