"""끊긴 구간 채우기 (모션 매칭): 끊기기 직전 3D 자세 흐름과 가장 비슷한 합성데이터 장면을 찾아 그 뒤 동작을 이어 붙인다.
화면·모캡 전용 (경보 판단에는 쓰지 않음). 좌표는 변환기와 같음: 골반 기준, x 오른쪽, y 위, z 카메라 쪽."""
from functools import lru_cache

import numpy as np

from sim3d import paths

K = 6            # 비교할 직전 프레임 수 (30fps 기준 0.2초)
MAX_SEC = 3.0    # 이 시간까지만 이어 붙임 (그 뒤는 마지막 자세 유지)
HIP_W = 2.0      # 특징에서 골반 높이 비중
DELTA = True     # True: 찾은 장면의 "움직임(변화량)"만 관측된 마지막 자세에 더함 / False: 자세를 통째로 붙임
TO_YUP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)   # 합성 z-up → 변환기 좌표


def yaw(p):
    """몸 좌우 방향(왼쪽 골반·어깨 − 오른쪽)의 수평 각도."""
    v = p[11] + p[5] - p[12] - p[6]
    return np.arctan2(v[2], v[0])


def rot_y(p, a):
    """세로축(y) 기준 회전: 각도 a 방향 → +x 방향."""
    c, s = np.cos(a), np.sin(a)
    out = p.copy()
    out[..., 0] = c * p[..., 0] + s * p[..., 2]
    out[..., 2] = -s * p[..., 0] + c * p[..., 2]
    return out


def torso_len(p):
    return np.linalg.norm((p[5] + p[6]) / 2 - (p[11] + p[12]) / 2) + 1e-6


def window_feature(poses, hips):
    """직전 K개 자세 → 마지막 프레임 방향으로 돌리고 몸통 길이로 나눈 특징 + 골반 높이."""
    a, L = yaw(poses[-1]), torso_len(poses[-1])
    norm = np.stack([rot_y(p, a) / L for p in poses])
    return np.concatenate([norm.reshape(-1), np.asarray(hips) * HIP_W]).astype(np.float32)


def load_clip(path):
    """합성 kpts3d.npz → (골반 기준 자세, 골반 높이, fps)."""
    d = np.load(path)
    k = d["kpts"].astype(np.float64) @ TO_YUP.T
    return k - k[:, 11:13].mean(1, keepdims=True), k[:, 11:13, 1].mean(1), float(d["fps"]) if "fps" in d.files else 30.0


@lru_cache(maxsize=4)
def motion_db(only=None):
    """합성 클립의 장면 특징 (클립 목록, 특징 행렬, (클립 번호, 프레임) 목록). only="fall"이면 낙상 클립만."""
    clips, feats, index = [], [], []
    for path in sorted(paths.OUTPUT_DIR.glob("*/kpts3d.npz")):
        if only and only not in path.parent.name:
            continue
        rel, hip, fps = load_clip(path)
        c = len(clips)
        clips.append((rel, hip, fps, path.parent.name))
        for t in range(K - 1, len(rel) - 1):
            feats.append(window_feature(rel[t - K + 1:t + 1], hip[t - K + 1:t + 1]))
            index.append((c, t))
    return clips, np.stack(feats), index


def start_gap(hist, exclude=None, only=None):
    """직전 흐름 hist [(자세, 골반 높이), ...]와 가장 비슷한 장면 (클립 번호, 프레임). 부족하면 None."""
    if len(hist) < K:
        return None
    clips, feats, index = motion_db(only)
    poses, hips = zip(*list(hist)[-K:])
    d = ((feats - window_feature(np.stack(poses), hips)) ** 2).sum(1)
    if exclude is not None:
        d[[i for i, (c, _) in enumerate(index) if clips[c][3] == exclude]] = np.inf
    return index[int(d.argmin())]


def continue_gap(match, hist, elapsed, only=None):
    """찾은 장면에서 elapsed초 뒤 자세를 관측된 사람의 방향·크기에 맞춰 돌려준다. (자세 (17,3), 골반 높이)"""
    clips, _, _ = motion_db(only)
    (c, t), (last, last_hip) = match, list(hist)[-1]
    rel, hip, fps, _ = clips[c]
    j = min(t + int(round(min(elapsed, MAX_SEC) * fps)), len(rel) - 1)
    moved = rot_y(rot_y(rel[j] - rel[t], yaw(rel[t])), -yaw(last)) * (torso_len(last) / torso_len(rel[t]))
    pose = last + moved if DELTA else rot_y(rot_y(rel[j], yaw(rel[t])), -yaw(last)) * (torso_len(last) / torso_len(rel[t]))
    fade = max(0.0, 1 - elapsed / 0.5)   # 처음엔 관측 골반 높이에 맞추고 0.5초에 걸쳐 합성 쪽으로
    return pose, float(max(hip[j] + (last_hip - hip[t]) * fade, 0.05))
