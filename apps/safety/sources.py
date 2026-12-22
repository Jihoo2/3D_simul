"""입력 확인: 웹캠·IP·파일을 한 번 열어 해상도·fps를 읽고, 자동 변환이 켜질지 미리 알려 준다."""
import shutil
from pathlib import Path

import cv2

from apps.safety.config import UPLOAD_DIR, VIDEO_EXT
from sim3d.enhance import resolve_sr
from sim3d.video_io import open_source


def source_path(kind, value):
    return str(UPLOAD_DIR / value) if kind == "file" else value


def probe(kind, value, sr_mode):
    cap = open_source(source_path(kind, value))
    ok, frame = cap.read()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    if not ok:
        return {"ok": False, "error": "영상을 읽지 못했어요 (주소·장치 번호·파일을 확인하세요)"}
    h, w = frame.shape[:2]
    return {"ok": True, "width": w, "height": h, "fps": round(fps, 1), "sr": resolve_sr(sr_mode, h) or "off"}


def save_upload(filename, fileobj):
    name = Path(filename).name
    if Path(name).suffix.lower() not in VIDEO_EXT:
        raise ValueError(f"지원하지 않는 형식이에요: {sorted(VIDEO_EXT)}")
    with open(UPLOAD_DIR / name, "wb") as out:
        shutil.copyfileobj(fileobj, out)
    return name


def source_label(source):
    kind, value = source["kind"], source["value"]
    return {"file": value, "ip": f"IP 카메라 ({value})", "webcam": f"웹캠 {value}"}[kind]


def source_label(source):
    kind, value = source["kind"], source["value"]
    return {"file": value, "ip": f"IP 카메라 ({value})", "webcam": f"웹캠 {value}"}[kind]
