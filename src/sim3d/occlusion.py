"""몸에 의한 가려짐(자기 가림) 계산: 몸을 캡슐로 근사하고 카메라 → 관절 시선이 다른 몸 부위에 막히는지 본다.
변환기 학습에서 실제 같은 가려짐 입력을 만들 때 쓴다 (COCO 17관절, 미터 단위)."""
import numpy as np

# (관절 a, 관절 b, 반지름 m): 팔다리와 몸통 옆선
LIMB_CAPS = [(5, 7, 0.045), (7, 9, 0.035), (6, 8, 0.045), (8, 10, 0.035),
             (11, 13, 0.07), (13, 15, 0.05), (12, 14, 0.07), (14, 16, 0.05),
             (5, 11, 0.07), (6, 12, 0.07)]
TORSO_R, NECK_R, HEAD_R = 0.11, 0.05, 0.10
FACE = [0, 1, 2, 3, 4]
FACE_DOT = np.array([-0.1, -0.1, -0.1, -0.35, -0.35])   # 머리 중심 기준 카메라 반대쪽 정도 (귀는 옆이라 더 너그럽게)
STOP = 0.06   # 관절 바로 앞까지만 검사 (관절 자체의 살 두께)


def owner_matrix():
    """관절 j가 캡슐 c에 붙어 있으면 True (자기 캡슐에는 가려지지 않음). (17, C)"""
    owners = [{a, b} for a, b, _ in LIMB_CAPS] + [{5, 6, 11, 12}, {5, 6, *FACE}, set(FACE)]
    return np.array([[j in o for o in owners] for j in range(17)])


OWNER = owner_matrix()
RADIUS = np.array([r for *_, r in LIMB_CAPS] + [TORSO_R, NECK_R, HEAD_R])


def head_center(p):
    return (p[..., 3, :] + p[..., 4, :]) / 2


def capsules(p):
    """관절 (..., 17, 3) → 캡슐 양 끝 A, B (..., C, 3)."""
    ms, mh, hc = (p[..., 5, :] + p[..., 6, :]) / 2, (p[..., 11, :] + p[..., 12, :]) / 2, head_center(p)
    A = [p[..., a, :] for a, _, _ in LIMB_CAPS] + [ms, ms, hc]
    B = [p[..., b, :] for _, b, _ in LIMB_CAPS] + [mh, hc, hc]
    return np.stack(A, -2), np.stack(B, -2)


def seg_seg_dist(p1, q1, p2, q2, eps=1e-9):
    """선분 p1q1과 p2q2 사이 최소 거리 (배열 브로드캐스트)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    c, b = (d1 * r).sum(-1), (d1 * d2).sum(-1)
    denom = a * e - b * b
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.maximum(denom, eps), 0, 1), 0.0)
    t = np.where(e > eps, (b * s + f) / np.maximum(e, eps), 0.0)
    s = np.where(t < 0, np.clip(-c / np.maximum(a, eps), 0, 1), np.where(t > 1, np.clip((b - c) / np.maximum(a, eps), 0, 1), s))
    s = np.where(e <= eps, np.clip(-c / np.maximum(a, eps), 0, 1), s)   # 상대가 점(구)일 때
    t = np.clip(t, 0, 1)
    return np.linalg.norm(p1 + d1 * s[..., None] - (p2 + d2 * t[..., None]), axis=-1)


def body_blocked(p, cam):
    """카메라 → 관절 시선이 다른 몸 부위 캡슐에 막히면 True. (..., 17)"""
    A, B = capsules(p)
    ray = p - cam
    L = np.linalg.norm(ray, axis=-1, keepdims=True)
    end = cam + ray * (np.maximum(L - STOP, 0) / np.maximum(L, 1e-9))
    d = seg_seg_dist(cam, end[..., :, None, :], A[..., None, :, :], B[..., None, :, :])
    return ((d < RADIUS) & ~OWNER).any(-1)


def face_hidden(p, cam):
    """얼굴 점이 머리 중심 기준 카메라 반대쪽이면 True. (..., 5)"""
    hc = head_center(p)[..., None, :]
    v, toc = p[..., FACE, :] - hc, cam - hc
    cos = (v * toc).sum(-1) / np.maximum(np.linalg.norm(v, axis=-1) * np.linalg.norm(toc, axis=-1), 1e-9)
    return cos < FACE_DOT


def visible(p, cam):
    """몸에 가려지지 않은 관절 True. p (..., 17, 3) 월드 좌표, cam (3,) 카메라 위치."""
    vis = ~body_blocked(p, cam)
    vis[..., FACE] &= ~face_hidden(p, cam)
    return vis
