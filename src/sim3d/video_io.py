"""영상 입력(파일·웹캠 번호)과 결과 영상 저장. (공통 엔진)"""
import cv2

from sim3d import paths

OUT_DIR = paths.ROOT / "runs" / "demo"


def open_source(src):
    return cv2.VideoCapture(int(src) if str(src).isdigit() else str(src))


def open_writer(cap, name, fps):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    path = OUT_DIR / f"{name}.mp4"
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size), path
