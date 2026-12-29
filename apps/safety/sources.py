"""입력 확인: 웹캠·IP·파일을 한 번 열어 해상도·fps를 읽고, 자동 변환이 켜질지 미리 알려 준다."""
import shutil
import subprocess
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


def needs_convert(path):
    """압축하지 않은 AVI인지. OpenCV가 읽다가 프로그램째 죽는 형식이라 받을 때 바꿔 둔다 (RESULTS 44)."""
    with open(path, "rb") as f:
        head = f.read(100_000)
    k = head.find(b"vids")
    return head[:4] == b"RIFF" and k > 0 and head[k + 4:k + 8] in (b"DIB ", b"RAW ", b"\0\0\0\0")


def to_mp4(path):
    """소리를 빼고 화질 손실이 거의 없는 mp4로 바꾼 뒤 원본을 지운다."""
    out = path.with_name(f"{path.stem}_avi.mp4")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(path), "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
           "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(out)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as e:
        raise ValueError("이 AVI는 바로 읽을 수 없어 mp4로 바꾸려 했지만 실패했어요. mp4로 바꿔서 올려 주세요") from e
    finally:
        path.unlink(missing_ok=True)
    return out


def save_upload(filename, fileobj):
    name = Path(filename).name
    if Path(name).suffix.lower() not in VIDEO_EXT:
        raise ValueError(f"지원하지 않는 형식이에요: {sorted(VIDEO_EXT)}")
    with open(UPLOAD_DIR / name, "wb") as out:
        shutil.copyfileobj(fileobj, out)
    return to_mp4(UPLOAD_DIR / name).name if needs_convert(UPLOAD_DIR / name) else name


def source_label(source):
    kind, value = source["kind"], source["value"]
    return {"file": value, "ip": f"IP 카메라 ({value})", "webcam": f"웹캠 {value}"}[kind]
