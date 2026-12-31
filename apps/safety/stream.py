"""화면 전송용 메시지: 프레임을 가로 960px로 맞춘 이미지(JPEG base64)와, 같은 좌표계의 사람별 상태."""
import base64

import cv2

from fallguard.draw import NAMES

SEND_WIDTH = 960
JPEG_QUALITY = 80


def shrink(frame):
    """폭이 SEND_WIDTH보다 크면 줄인다. YOLO가 안에서 줄이는 방법(INTER_LINEAR)과 같아 검출 입력이 그대로고, 검출과 화면이 한 번 줄인 것을 같이 쓴다."""
    h, w = frame.shape[:2]
    return frame if w <= SEND_WIDTH else cv2.resize(frame, (SEND_WIDTH, round(h * SEND_WIDTH / w)), interpolation=cv2.INTER_LINEAR)


def to_send_size(frame):
    s = SEND_WIDTH / frame.shape[1]
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(frame, (SEND_WIDTH, round(frame.shape[0] * s)), interpolation=interp), s


def encode_jpeg(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return base64.b64encode(buf).decode()


ENTER_FRAMES = 75   # 새로 나타난 사람: 이 프레임 수(약 3초) 동안은 DOWN을 WAIT로 표시


def entering_cut(p, mask):
    """[화면 전용] 서 있거나 넘어지는 모습을 아직 본 적 없는 새 사람이 등장 후 약 3초 안이면 True.
    카메라 바로 앞으로 들어오는 사람이 잠깐 쓰러짐으로 판정되는 표시를 막는다.
    3초가 지나도 DOWN이면 원래부터 쓰러져 있던 사람이므로 그대로 DOWN 표시. (판정·경보는 그대로)"""
    seen_up = any(s in (0, 1) for s in p["shown"] if s is not None)
    return not seen_up and len(p["shown"]) < ENTER_FRAMES


def person_info(p, box, xy, mask, lifted=None):
    state = p["shown"][-1]
    if entering_cut(p, mask):
        state = None          # [화면 전용] 등장 직후 하체가 안 보이면 DOWN 대신 WAIT (판정·경보는 그대로)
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
