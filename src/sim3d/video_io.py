"""영상 입력(파일·웹캠 번호)과 결과 영상 저장. (공통 엔진)"""
import sys
import time

import cv2

from sim3d import paths

OUT_DIR = paths.ROOT / "runs" / "demo"


def open_webcam(index):
    """웹캠을 1280×720, 30fps로 연다 (MJPG: 압축해서 보내야 USB로 720p 30fps가 나옴). 지원하지 않으면 카메라가 가까운 값을 고른다."""
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2 if sys.platform == "linux" else cv2.CAP_ANY)
    for key, value in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (cv2.CAP_PROP_FRAME_WIDTH, 1280),
                       (cv2.CAP_PROP_FRAME_HEIGHT, 720), (cv2.CAP_PROP_FPS, 30)):
        cap.set(key, value)
    return cap


def open_source(src):
    return open_webcam(int(src)) if str(src).isdigit() else cv2.VideoCapture(str(src))


def real_fps(cap, warmup=20, count=45):
    """카메라가 실제로 보내는 속도. 카메라가 말하는 값은 어두울 때 등 실제와 다를 수 있다. 못 읽으면 None."""
    for _ in range(warmup):
        if not cap.read()[0]:
            return None
    t0 = time.perf_counter()
    for _ in range(count):
        if not cap.read()[0]:
            return None
    return round(count / max(time.perf_counter() - t0, 1e-6), 1)


def open_writer(cap, name, fps):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    path = OUT_DIR / f"{name}.mp4"
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size), path
