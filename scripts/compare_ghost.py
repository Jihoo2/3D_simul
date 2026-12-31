"""또렷이 안 보이는 사람에게 못 일어남이 울리는 문제 (RESULTS 56): S(지금) / U / V 비교. 모두 개발용.
사용: python scripts/compare_ghost.py          저장된 낙상·일상 관절
      python scripts/compare_ghost.py --empty 영상...   아무도 쓰러지지 않는 영상에서 울리는 횟수와 그 순간 (앱의 검출·추적 그대로)
      ZONE=0,0,0.95,0.47 python scripts/compare_ghost.py --empty 영상   제외 구역을 넣었을 때 (화면 비율: 왼쪽,위,오른쪽,아래)
검출 결과는 영상 옆 .pkl에 저장해 두 번째부터는 금방 끝난다."""
import contextlib
import io
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

from apps.safety import zones
from apps.safety.floor_watch import FloorWatch
from fallguard import down
from fallguard.down import new_down, posture, step_down
from sim3d.pose import KPT_CONF, POSE, tracked_people
from sim3d.track import TRACKER, base_person, forget_old, get_person

MODES = ("S", "U", "V")
ZONE = [float(v) for v in os.environ["ZONE"].split(",")] if os.environ.get("ZONE") else None


def level(frames, fps, mode):
    """앱과 같은 순서로 흘려 나온 가장 높은 알림"""
    d, sent = new_down(), set()
    for k, f in enumerate(frames):
        sent.add(step_down(d, posture(d, *f, k / fps) if f else None, 1 / fps, mode))
    return "🚨" if "urgent" in sent else "🟠" if "check" in sent else "없음"


def saved():
    import torch
    import classify_misses as cm
    import count_silent as cs
    import replay_down as rd
    with contextlib.redirect_stdout(io.StringIO()):
        items = cs.rows("cuda" if torch.cuda.is_available() else "cpu")
    lying, silent, daily, total, minutes = Counter(), Counter(), Counter(), 0, 0.0
    for _, item, path, result in items:
        if cm.describe(item, path)["end"] != "누운 채 끝남":
            continue
        total += 1
        log, fps, n = cm.track(path)
        real, extra = rd.extended(log, n, fps)
        for m in MODES:
            lv = level(real + extra, fps, m)
            lying[m, lv] += 1
            silent[m] += lv == "없음" and result in ("none", "early")
    for _, p in rd.daily_items() + [("일상 | GMDCSA", p) for p in sorted((rd.DAILY_DIR / "gmdcsa").glob("*.npz"))]:
        log, fps, n = cm.track(p)
        if n / fps < 12:
            continue
        minutes += n / fps / 60
        for m in MODES:
            daily[m, level([log.get(k) for k in range(n)], fps, m)] += 1
    for m in MODES:
        print(f"{m} 누운 낙상 {total}: 🚨 {lying[m, '🚨']} 🟠 {lying[m, '🟠']} 없음 {lying[m, '없음']} | 앱 전체로 조용함 {silent[m]} | 일상 {minutes:.0f}분: 🚨 {daily[m, '🚨']} 🟠 {daily[m, '🟠']}")
    ok = [m for m in MODES if silent[m] <= silent["S"] and lying[m, "🚨"] >= 0.9 * total]
    print("[통과]", ok)


def detections(path):
    """(fps, 화면 크기, 프레임마다 [(번호, 박스, 관절, 신뢰도)])"""
    saved_path = Path(path).with_suffix(".pkl")
    if saved_path.exists():
        return pickle.loads(saved_path.read_bytes())
    import cv2
    from apps.safety.stream import shrink
    from ultralytics import YOLO
    cap, pose, out = cv2.VideoCapture(path), YOLO(POSE), []
    while True:
        ok, frame = cap.read()
        if not ok:
            saved_path.write_bytes(pickle.dumps((cap.get(cv2.CAP_PROP_FPS) or 30, size, out)))
            return pickle.loads(saved_path.read_bytes())
        small = shrink(frame)
        size = small.shape[1], small.shape[0]
        result = pose.track(small, imgsz=960, conf=0.25, persist=True, tracker=TRACKER, verbose=False)[0]
        out.append(tracked_people(result.cpu()))


def replay(fps, frames, mode):
    """FloorWatch(앱의 지켜보기)를 규칙만 바꿔 돌려 [(알림, 초, 그 사람의 기록)]을 모은다."""
    down.step_down.__defaults__ = (mode,)
    watch, people, sent = FloorWatch(), {}, []
    for i, found in enumerate(frames):
        seen, active = {}, {f[0] for f in found}
        for pid, box, xy, conf in found:
            p = get_person(people, pid, box, i, fps, active, base_person)
            p["box"], p["last"] = box, i
            seen[pid] = (xy, conf >= KPT_CONF)
        sent += [(ev, i / fps, {**p["down"], "box": p["box"], "gone": i - p["last"]}) for ev, p in watch.step(people, seen, i / fps)]
        watch.keep_lost(people, i, fps)
        forget_old(people, i, fps)
    return sent


def keep(found, size):
    """제외 구역(ZONE)이 있으면 그 안의 검출을 뺀다 (앱과 같은 함수)."""
    return [f for f in found if not ZONE or zones.share_inside(f[1], ZONE, *size) < zones.INSIDE]


def describe(ev, sec, d, size, fps):
    """울린 순간: 시각, 또렷이 본 시간, 누운 근거, 마지막 위치(화면 비율), 안 보인 시간"""
    box = [round(float(v) / size[k % 2], 2) for k, v in enumerate(d["box"])]
    tag = {"urgent": "🚨", "check": "🟠"}[ev]
    return (f"      {tag} {int(sec // 60)}:{sec % 60:04.1f} 또렷이 본 {d['sure']:.1f}초, 기울음 {d['tilt']}·아주 낮음 {d['flat']} / {d['seen']}프레임,"
            f" 마지막 위치 {box}, 안 보인 지 {d['gone'] / fps:.1f}초")


def empty(paths):
    for path in paths:
        fps, size, frames = detections(path)
        frames = [keep(x, size) for x in frames]
        found = [f for x in frames for f in x]
        clear = sum(int((f[3] >= KPT_CONF).sum()) >= down.CLEAR for f in found)
        print(f"{path}: {len(frames) / fps / 60:.1f}분, 제외 구역 {ZONE}, 사람으로 잡힌 프레임 {sum(bool(x) for x in frames)}, 그중 관절 {down.CLEAR}개 이상 {clear}")
        for m in MODES:
            with contextlib.redirect_stdout(io.StringIO()):
                sent = [x for x in replay(fps, frames, m) if x[0] != "up"]
            count = Counter(ev for ev, _, _ in sent)
            print(f"  {m}: 🚨 {count['urgent']}번  🟠 {count['check']}번")
            for x in sent:
                print(describe(*x, size, fps))


if __name__ == "__main__":
    empty(sys.argv[2:]) if sys.argv[1:2] == ["--empty"] else saved()
