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
