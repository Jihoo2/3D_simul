"""관절 시퀀스 → 분류기 입력. 학습(합성)과 추론(실제)이 같은 함수를 쓴다."""
import numpy as np

T = 30
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def frame_centers(xy, mask):
    w = mask[..., None]
    return (xy * w).sum(-2) / np.maximum(w.sum(-2), 1)


def frame_diagonals(xy, mask):
    lo = np.where(mask[..., None], xy, np.inf).min(-2)
    hi = np.where(mask[..., None], xy, -np.inf).max(-2)
    return np.linalg.norm(hi - lo, axis=-1)


def window_scale(xy, mask):
    diag = frame_diagonals(xy, mask)
    valid = np.isfinite(diag) & (mask.sum(-1) >= 3)
    return float(np.median(diag[valid])) if valid.any() else 1.0


def window_center(xy, mask):
    seen = mask.any(-1)
    return frame_centers(xy, mask)[seen].mean(0) if seen.any() else np.zeros(2)


def normalize(xy, mask):
    out = (xy - window_center(xy, mask)) / max(window_scale(xy, mask), 1e-6)
    return np.where(mask[..., None], out, 0.0)


def features(xy, mask):
    """(T,17,2) 픽셀 좌표 + (T,17) 보임 → (T,51)"""
    return np.concatenate([normalize(xy, mask).reshape(len(xy), -1), mask], -1).astype(np.float32)
