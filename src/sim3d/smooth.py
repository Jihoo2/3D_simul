"""One Euro 필터 (Casiez 2012): 느릴 땐 떨림을 강하게 잡고, 빠를 땐 지연 없이 따라간다.
화면·리타게팅용. 판단(GRU) 입력에는 쓰지 않는다."""
import math
import os

import numpy as np

MIN_CUTOFF = float(os.environ.get("EURO_MIN_CUTOFF", "1.5"))  # 낮을수록 정지 시 더 부드러움
BETA = float(os.environ.get("EURO_BETA", "1.5"))              # 높을수록 빠른 동작에 덜 늦음
D_CUTOFF = 1.0


def new_filter():
    return {"x": None, "dx": None}


def smoothing(cutoff, dt):
    """차단 주파수와 시간 간격으로 섞는 비율을 구한다."""
    return 1.0 / (1.0 + 1.0 / (2 * math.pi * cutoff * dt))


def one_euro(f, x, dt, min_cutoff=MIN_CUTOFF, beta=BETA):
    """값 배열 x를 걸러서 돌려준다. f는 new_filter()로 만든 상태."""
    if f["x"] is None:
        f["x"], f["dx"] = x.copy(), np.zeros_like(x)
        return f["x"]
    dx = (x - f["x"]) / dt
    f["dx"] += smoothing(D_CUTOFF, dt) * (dx - f["dx"])
    cutoff = min_cutoff + beta * np.abs(f["dx"])
    f["x"] += smoothing(cutoff, dt) * (x - f["x"])
    return f["x"]
