"""화면 전송용 메시지: 프레임을 가로 960px로 맞춘 이미지(JPEG base64)와, 같은 좌표계의 사람별 상태."""
import base64

import cv2

from fallguard.draw import NAMES

SEND_WIDTH = 960
JPEG_QUALITY = 80


def to_send_size(frame):
    s = SEND_WIDTH / frame.shape[1]
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(frame, (SEND_WIDTH, round(frame.shape[0] * s)), interpolation=interp), s


def encode_jpeg(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return base64.b64encode(buf).decode()


def person_info(p, box, xy, mask, lifted=None):
    state = p["shown"][-1]
    info = {"id": p["label"], "state": NAMES[state] if state is not None else "WAIT", "event": p["event"],
            "box": [round(float(v), 1) for v in box],
            "kpts": [[round(float(x), 1), round(float(y), 1), bool(m)] for (x, y), m in zip(xy, mask)]}
    if lifted is not None:
        joints, hip_h = lifted
        info["kpts3d"] = [[round(float(v), 3) for v in j] for j in joints]
        info["hip_h"] = round(hip_h, 3)
    return info


def frame_message(img, infos, fps, latency_ms, sr_name):
    return {"type": "frame", "jpg": encode_jpeg(img), "fps": round(fps, 1), "latency_ms": round(latency_ms),
            "sr": sr_name or "off", "people": infos}
