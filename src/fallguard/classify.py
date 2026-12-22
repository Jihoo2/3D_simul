"""관절 1초 버퍼 → 상태 확률(normal / falling / fallen / floor)."""
import os

import numpy as np
import torch

from fallguard.model import Ensemble
from sim3d import paths
from sim3d.kpt_seq import features, resample

SEQ = os.environ.get("SEQ", "cmu")   # GRU 앙상블 이름: floor(기본, GMDCSA) / cmu(CMU 낮은 자세 보강)
WEIGHTS = ",".join(str(paths.ROOT / "runs" / "seq" / f"{SEQ}_s{s}" / "best.pt") for s in (1, 2, 3))
MIN_VISIBLE = 9   # 이번 프레임에 보이는 관절이 이보다 적으면 판단 보류


def ready(buffer):
    return len(buffer) == buffer.maxlen and int(buffer[-1][1].sum()) >= MIN_VISIBLE


def class_probs(model, buffer, fps, device):
    if not ready(buffer):
        return None
    items = list(buffer)
    xy, mask = resample(np.stack([b[0] for b in items]), np.stack([b[1] for b in items]), fps)
    with torch.no_grad():
        out = model(torch.from_numpy(features(xy, mask))[None].to(device))
        return (out if isinstance(model, Ensemble) else out.softmax(1))[0].cpu().numpy()
