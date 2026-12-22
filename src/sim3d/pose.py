"""관절 검출: YOLO pose 결과에서 사람(박스, 관절 17점, 관절 신뢰도)을 꺼낸다. (공통 엔진)"""
import os

POSE = os.environ.get("POSE", "yolo11s-pose.pt")   # 검출기 교체용
KPT_CONF = 0.3   # 관절 신뢰도가 이보다 낮으면 안 보이는 관절로 본다


def best_person(result):
    if len(result.boxes) == 0:
        return None
    i = int(result.boxes.conf.argmax())
    return (result.boxes.xyxy[i].cpu().numpy(), result.keypoints.xy[i].cpu().numpy(),
            result.keypoints.conf[i].cpu().numpy())


def tracked_people(result):
    if result.boxes.id is None:
        return []
    ids = result.boxes.id.int().cpu().tolist()
    return [(pid, result.boxes.xyxy[i].cpu().numpy(), result.keypoints.xy[i].cpu().numpy(),
             result.keypoints.conf[i].cpu().numpy()) for i, pid in enumerate(ids)]


# --- 회전 재검출 (실험, ROTATE=1일 때만): 놓친 사람을 영상을 돌려 다시 찾는다. 거꾸로·옆으로 누운 사람에 강함 ---
import os as _os  # noqa: E402
import cv2 as _cv2  # noqa: E402
import numpy as _np  # noqa: E402

ROTATE = _os.environ.get("ROTATE", "auto")   # 0 끔 / 1 항상 / auto 고해상도 변환이 켜질 때만 (RESULTS 20)


def rotate_on(sr_name):
    """회전 재검출을 쓸지: ROTATE=1이면 항상, auto면 저해상도 입력(변환이 켜진 영상)에서만."""
    return ROTATE == "1" or (ROTATE == "auto" and bool(sr_name))
ROTATIONS = (_cv2.ROTATE_180, _cv2.ROTATE_90_CLOCKWISE, _cv2.ROTATE_90_COUNTERCLOCKWISE)
ROT_MIN_KPTS = 5   # 회전 검출로 인정할 최소 관절 수


def unrotate(pts, code, h, w):
    """돌린 영상의 좌표(N,2)를 원래 영상 좌표로 되돌린다. h, w는 원래 영상 크기."""
    x, y = pts[:, 0], pts[:, 1]
    if code == _cv2.ROTATE_180:
        return _np.stack([w - 1 - x, h - 1 - y], 1)
    if code == _cv2.ROTATE_90_CLOCKWISE:
        return _np.stack([y, h - 1 - x], 1)
    return _np.stack([w - 1 - y, x], 1)


def rotated_person(model, img, imgsz=960, conf=0.25):
    """세 방향으로 돌린 영상을 한 번에 검출해, 관절이 가장 많이 보이는 사람 1명을 (box, xy, conf)로 돌려준다. 없으면 None."""
    h, w = img.shape[:2]
    results = model.predict([_cv2.rotate(img, c) for c in ROTATIONS], imgsz=imgsz, conf=conf, verbose=False)
    best = None
    for code, r in zip(ROTATIONS, results):
        if r.keypoints is None or r.keypoints.conf is None or len(r.boxes) == 0:
            continue
        kc = r.keypoints.conf.cpu().numpy()
        n = (kc >= KPT_CONF).sum(1)
        i = int(n.argmax())
        if n[i] < ROT_MIN_KPTS or (best is not None and n[i] <= best[0]):
            continue
        xy = unrotate(r.keypoints.xy[i].cpu().numpy(), code, h, w)
        b = r.boxes.xyxy[i].cpu().numpy()
        corners = unrotate(_np.array([[b[0], b[1]], [b[2], b[3]]]), code, h, w)
        best = (n[i], _np.concatenate([corners.min(0), corners.max(0)]), xy, kc[i])
    return None if best is None else best[1:]


ROT_DIST = float(_os.environ.get("ROT_DIST", "0"))   # [A 위치 제한] 대각선의 몇 배 안에서만 인정. 0이면 끔(기본, RESULTS 19: 효과 없음)


def near_box(box, ref, k=ROT_DIST):
    """box 중심이 ref 중심에서 ref 대각선 × k 안에 있는지."""
    c, rc = (box[:2] + box[2:]) / 2, (ref[:2] + ref[2:]) / 2
    return _np.linalg.norm(c - rc) <= k * _np.linalg.norm(ref[2:] - ref[:2])


def rescue_lost(model, img, pid, ref=None):
    """놓친 사람(pid)을 회전 검출로 다시 찾는다. ref(놓친 위치의 박스, img 좌표)가 있으면 그 근처만 인정.
    찾으면 tracked_people과 같은 형식 [(pid, box, xy, conf)], 아니면 []."""
    hit = rotated_person(model, img)
    if hit is None or (ref is not None and ROT_DIST > 0 and not near_box(hit[0], _np.asarray(ref, float))):
        return []
    return [(pid, *hit)]
