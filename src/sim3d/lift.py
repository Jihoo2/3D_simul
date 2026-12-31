"""2D→3D 관절 변환기 (공통 엔진).
입력: 최근 T_LIFT 프레임의 2D 관절(+보임 여부) / 출력: 마지막 프레임의 3D 관절(골반 기준, m) + 골반 높이(m).
좌표계: x = 카메라 오른쪽(수평), y = 위, z = 카메라 쪽 (Three.js 기본 좌표계와 같음).
학습: scripts/train_lift.py (합성 kpts3d를 가상 카메라로 투영)."""
import numpy as np
import torch
import torch.nn as nn

T_LIFT = 9   # 0.3초 (30fps)


def normalize_2d(xy, mask):
    """마지막 프레임 골반 중심을 원점으로, 창 안 관절 범위의 대각선을 1로 맞춘다."""
    pts = xy[mask]
    if len(pts) == 0:
        return np.zeros_like(xy)
    hips = xy[-1, 11:13][mask[-1, 11:13]]
    center = hips.mean(0) if len(hips) else pts.mean(0)
    scale = np.linalg.norm(pts.max(0) - pts.min(0)) or 1.0
    return np.where(mask[..., None], (xy - center) / scale, 0.0)


def lift_features(xy, mask):
    feats = np.concatenate([normalize_2d(xy, mask), mask[..., None]], -1)
    return feats.reshape(-1).astype(np.float32)


class Lifter(nn.Module):
    def __init__(self, t=T_LIFT, hidden=1024, drop=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(t * 17 * 3, hidden), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(hidden, 17 * 3 + 1))

    def forward(self, x):
        return self.net(x)


def split_output(y):
    return y[..., :51].reshape(*y.shape[:-1], 17, 3), y[..., 51]


def load_lifter(path, device):
    model = Lifter()
    model.load_state_dict(torch.load(path, map_location=device)["model"])
    return model.to(device).eval()


def lift(model, xy, mask, device):
    x = torch.from_numpy(lift_features(xy, mask))[None].to(device)
    with torch.no_grad():
        joints, height = split_output(model(x)[0].cpu())   # GPU에서 한 번에 가져옴
    return joints.numpy(), float(height)


from sim3d import paths  # noqa: E402

import os  # noqa: E402
LIFT_NAME = os.environ.get("LIFT", "lift_walk")   # lift_v1 / lift_occ(가려짐, RESULTS 22) / lift_walk(가려짐 + CMU 걷기 120, RESULTS 23)
LIFT_WEIGHTS = paths.ROOT / "runs" / "lift" / LIFT_NAME / "best.pt"


def lift_person(model, buffer, device):
    """사람 버퍼(최근 (xy, mask))의 마지막 T_LIFT 프레임으로 3D를 계산한다. 프레임이 모자라면 None."""
    if len(buffer) < T_LIFT:
        return None
    items = list(buffer)[-T_LIFT:]
    return lift(model, np.stack([b[0] for b in items]), np.stack([b[1] for b in items]), device)
