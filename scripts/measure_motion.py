"""경보 3D 기록(json)으로 화면 움직임 품질을 숫자로 잰다 (눈 대신 측정, 서버 출력 기준).
사용: python scripts/measure_motion.py data/app/clips/52.json
- 발 미끄러짐: 바닥에 닿은 발(더 낮은 발목, 높이 12cm 미만)의 수평 이동 속도 cm/s (작을수록 좋음)
- 관절 떨림: 관절 가속도 m/s² 중앙값 (작을수록 부드러움)
- 위치 떨림: 사람 위치(root) 가속도 m/s² 중앙값
- 가장 낮은 관절 높이 cm 중앙값 (뜸 확인)"""
import json
import sys
from collections import Counter

import numpy as np

REF_DIST, CONTACT = 4.0, 0.12
ANKLES = (15, 16)
STATES = ("NORMAL", "FALLING", "DOWN")


def main_person(frames):
    ids = Counter(p["id"] for fr in frames for p in fr if "kpts3d" in p)
    return ids.most_common(1)[0][0] if ids else None


def world_track(frames, pid):
    """프레임별 (상태, 세계 좌표 관절 17×3, 위치 [x, z]) — 화면 viewer.js from3d와 같은 좌표."""
    out = []
    for fr in frames:
        p = next((q for q in fr if q.get("id") == pid and "kpts3d" in q), None)
        if p is None:
            out.append(None)
            continue
        rx, rz = p.get("root") or (0.0, REF_DIST)
        j = np.array(p["kpts3d"], float) + [rx, p["hip_h"], REF_DIST - rz]
        out.append((p["state"], j, np.array([rx, rz], float)))
    return out


def foot_slide(track, dt):
    res = {s: [] for s in STATES}
    for a, b in zip(track, track[1:]):
        if a is None or b is None or b[0] not in res:
            continue
        k = ANKLES[int(b[1][16, 1] < b[1][15, 1])]
        k_prev = ANKLES[int(a[1][16, 1] < a[1][15, 1])]
        if k == k_prev and b[1][k, 1] < CONTACT:
            res[b[0]].append(np.linalg.norm(b[1][k, [0, 2]] - a[1][k, [0, 2]]) / dt * 100)
    return res


def accel(track, dt, part):
    res = {s: [] for s in STATES}
    for a, b, c in zip(track, track[1:], track[2:]):
        if a is None or b is None or c is None or b[0] not in res:
            continue
        acc = (c[part] - 2 * b[part] + a[part]) / dt ** 2
        res[b[0]].append(float(np.linalg.norm(acc, axis=-1).mean()))
    return res


def lowest(track):
    res = {s: [] for s in STATES}
    for t in track:
        if t is not None and t[0] in res:
            res[t[0]].append(t[1][:, 1].min() * 100)
    return res


def show(name, res, unit):
    cells = [f"{s} {np.median(v):6.1f}{unit} ({len(v)})" if v else f"{s}      -" for s, v in res.items()]
    print(f"{name:12s} | " + " | ".join(cells))


def main(path):
    d = json.load(open(path, encoding="utf-8"))
    dt = 1.0 / d["fps"]
    track = world_track(d["frames"], main_person(d["frames"]))
    print(f"{path}: {len(track)}프레임, fps {d['fps']:.1f}  (괄호 = 프레임 수)")
    show("발 미끄러짐", foot_slide(track, dt), "cm/s")
    show("관절 떨림", accel(track, dt, 1), "m/s²")
    show("위치 떨림", accel(track, dt, 2), "m/s²")
    show("최저 높이", lowest(track), "cm")


def detail(path):
    """넘어지는 구간 앞뒤 프레임별: 상태·관측/예측·골반 높이·최저 높이·관절 가속도 (어디서 튀는지 찾기)."""
    d = json.load(open(path, encoding="utf-8"))
    dt = 1.0 / d["fps"]
    pid = main_person(d["frames"])
    track = world_track(d["frames"], pid)
    idx = [i for i, t in enumerate(track) if t is not None and t[0] == "FALLING"]
    if not idx:
        print("FALLING 프레임 없음")
        return
    print(" 프레임 상태     관측 예측 골반높이 최저cm  가속도m/s²")
    for i in range(max(1, idx[0] - 8), min(len(track) - 1, idx[-1] + 12)):
        p = next((q for q in d["frames"][i] if q.get("id") == pid), {})
        t, a, c = track[i], track[i - 1], track[i + 1]
        acc = "-" if None in (a, t, c) else f"{np.linalg.norm((c[1] - 2 * t[1] + a[1]) / dt ** 2, axis=-1).mean():6.1f}"
        low = "-" if t is None else f"{t[1][:, 1].min() * 100:5.1f}"
        print(f"{i:5d} {p.get('state', '-'):8s} {str(p.get('live', '-')):5s} {str(p.get('pred', '-')):5s}"
              f" {p.get('hip_h', float('nan')):6.2f}  {low:>6s}  {acc:>8s}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--detail"]
    for f in args:
        main(f)
        if "--detail" in sys.argv:
            detail(f)
