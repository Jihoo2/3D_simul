"""카메라 자세 자동 계산 (공통 엔진): 서 있는 사람의 발목·골반·어깨·코 위치로 카메라 높이·각도·화각을 구한다.
가정: 사람 키 1.70m, 카메라 좌우 기울기 없음. 자료가 모자라거나 오차가 크면 기본값을 그대로 쓴다.
흐름: add() 서 있는 관절 모으기 → 60·150·300개가 되면 뒤에서 계산 → values()가 새 값을 돌려줌 → 파일에 저장(다음 실행 때 바로 사용)"""
import json
import threading

import numpy as np
from scipy.optimize import least_squares

DEFAULT = (2.5, 25.0, 60.0)                          # 높이(m), 내려다보는 각도(도), 가로 화각(도)
BODY = {(0,): 1.58, (5, 6): 1.39, (11, 12): 0.90}    # 키 1.70m일 때 코·어깨·골반 높이(m)
ANKLE, NEED = 0.08, [0, 5, 6, 11, 12, 15, 16]
FIT_AT, EVERY = (60, 150, 300), 5                    # 이만큼 모이면 계산 / 같은 사람은 5프레임마다 하나만
MIN_SPREAD, MAX_ERROR = 0.10, 0.12                   # 발 위치가 화면 세로의 10% 이상 퍼져야 계산 / 몸 높이 오차 12cm 넘으면 버림
PRIOR = ((2.7, 1.0), (75.0, 25.0))                   # 높이·화각이 엉뚱한 값으로 가지 않게 약하게 잡아 주는 (중심, 폭)


def is_standing(xy, conf, h):
    """전신이 보이고 코 → 어깨 → 골반 → 무릎 → 발목 순서로 내려가면 서 있는 것으로 본다."""
    ys = [xy[k, 1].mean() for k in ([0], [5, 6], [11, 12], [13, 14], [15, 16])]
    inside = xy[0, 1] > 0.01 * h and xy[15:17, 1].max() < 0.99 * h
    return bool(inside and (conf[NEED] > 0.5).all() and (np.diff(ys) > 0).all())


def to_unit(xy, w, h):
    """화면 좌표 → 화면 가운데가 0, 가로 폭이 1인 좌표."""
    return (np.asarray(xy, float) - [w / 2, h / 2]) / w


def view(uv, cam):
    """(앞쪽 성분, 위쪽 성분). cam = (높이 m, 각도 도, 화각 도)."""
    focal, th = 0.5 / np.tan(np.radians(cam[2]) / 2), np.radians(cam[1])
    y = uv[..., 1] / focal
    return np.cos(th) - y * np.sin(th), -np.sin(th) - y * np.cos(th)


def ground_dist(uv, cam, z=0.0):
    """높이 z인 수평면과 만나는 앞쪽 거리(m). 만나지 않으면 50."""
    fwd, up = view(uv, cam)
    return np.where(up < -0.02, (cam[0] - z) * fwd / np.maximum(-up, 0.02), 50.0)


def body_errors(xy, cam):
    """발목 위에 서 있다고 볼 때 코·어깨·골반 높이가 기준과 다른 정도(m)."""
    dist = ground_dist(xy[:, 15:17].mean(1), cam, ANKLE)
    out = []
    for joints, z in BODY.items():
        fwd, up = view(xy[:, list(joints)].mean(1), cam)
        out.append(cam[0] + dist * up / np.maximum(fwd, 0.05) - z)
    return np.concatenate(out)


def fit(xy):
    """(N,17,2) 단위 좌표 → (카메라, 몸 높이 오차 중앙값 m)."""
    def cost(cam):
        soft = [(cam[0] - PRIOR[0][0]) / PRIOR[0][1], (cam[2] - PRIOR[1][0]) / PRIOR[1][1]]
        return np.concatenate([body_errors(xy, cam), 0.1 * np.array(soft) * np.sqrt(len(xy)) * 0.3])
    runs = [least_squares(cost, (2.6, pitch, 70.0), loss="soft_l1", f_scale=0.1, x_scale=(0.5, 5, 15),
                          bounds=((1.0, -10, 35), (5.0, 75, 115))) for pitch in (12, 38)]
    cam = tuple(float(v) for v in min(runs, key=lambda r: r.cost).x)
    return cam, float(np.median(np.abs(body_errors(xy, cam))))


class AutoCamera:
    def __init__(self, key=None, path=None):
        self.key, self.path, self.cam, self.source = key, path, DEFAULT, "기본값"
        self.points, self.last, self.busy = [], {}, False
        self.load()

    def values(self):
        return self.cam

    def load(self):
        saved = json.loads(self.path.read_text()) if self.path and self.path.exists() else {}
        if self.key in saved:
            self.cam, self.source = tuple(saved[self.key]), "저장된 값"

    def save(self):
        if self.path:
            saved = json.loads(self.path.read_text()) if self.path.exists() else {}
            self.path.write_text(json.dumps({**saved, self.key: self.cam}, ensure_ascii=False, indent=1))

    def add(self, pid, xy, conf, w, h, frame_no):
        """서 있는 사람을 모은다. 정해진 개수가 되면 화면을 멈추지 않고 뒤에서 계산한다."""
        if len(self.points) >= FIT_AT[-1] or frame_no - self.last.get(pid, -EVERY) < EVERY or not is_standing(xy, conf, h):
            return
        self.last[pid] = frame_no
        self.points.append(to_unit(xy, w, h))
        if len(self.points) in FIT_AT and not self.busy:
            self.busy = True
            threading.Thread(target=self.update, args=(np.array(self.points), h / w), daemon=True).start()

    def update(self, xy, ratio):
        """계산 결과가 믿을 만할 때만 바꾸고 저장한다."""
        try:
            feet = xy[:, 15:17, 1].mean(1)
            if np.percentile(feet, 95) - np.percentile(feet, 5) < MIN_SPREAD * ratio:
                return
            cam, error = fit(xy)
            if error <= MAX_ERROR:
                self.cam, self.source = cam, f"자동 계산 ({len(xy)}개, 몸 높이 오차 {100 * error:.0f}cm)"
                self.save()
                print(f"[camera] 높이 {cam[0]:.2f}m, 각도 {cam[1]:.1f}도, 화각 {cam[2]:.1f}도 — {self.source}", flush=True)
        finally:
            self.busy = False
