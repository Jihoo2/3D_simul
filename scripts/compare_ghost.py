"""또렷이 안 보이는 사람에게 못 일어남이 울리는 문제 (RESULTS 56): S(지금) / U / V 비교. 모두 개발용.
사용: python scripts/compare_ghost.py          저장된 낙상·일상 관절
      python scripts/compare_ghost.py --empty 영상...   아무도 쓰러지지 않는 영상에서 울리는 횟수 (앱의 검출·추적 그대로)"""
import contextlib
import io
import sys
from collections import Counter

from apps.safety.floor_watch import FloorWatch
from fallguard import down
from fallguard.down import new_down, posture, step_down
from sim3d.pose import KPT_CONF, POSE, tracked_people
from sim3d.track import TRACKER, base_person, forget_old, get_person

MODES = ("S", "U", "V")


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
    """(fps, 프레임마다 [(번호, 박스, 관절, 신뢰도)])"""
    import cv2
    from apps.safety.stream import shrink
    from ultralytics import YOLO
    cap, pose, out = cv2.VideoCapture(path), YOLO(POSE), []
    while True:
        ok, frame = cap.read()
        if not ok:
            return cap.get(cv2.CAP_PROP_FPS) or 30, out
        result = pose.track(shrink(frame), imgsz=960, conf=0.25, persist=True, tracker=TRACKER, verbose=False)[0]
        out.append(tracked_people(result.cpu()))


def replay(fps, frames, mode):
    """FloorWatch(앱의 지켜보기)를 규칙만 바꿔 돌려 알림 수를 센다."""
    down.step_down.__defaults__ = (mode,)
    watch, people, sent = FloorWatch(), {}, Counter()
    for i, found in enumerate(frames):
        seen, active = {}, {f[0] for f in found}
        for pid, box, xy, conf in found:
            p = get_person(people, pid, box, i, fps, active, base_person)
            p["box"], p["last"] = box, i
            seen[pid] = (xy, conf >= KPT_CONF)
        sent.update(ev for ev, _ in watch.step(people, seen, i / fps))
        watch.keep_lost(people, i, fps)
        forget_old(people, i, fps)
    return sent


def empty(paths):
    for path in paths:
        fps, frames = detections(path)
        found = [f for x in frames for f in x]
        clear = sum(int((f[3] >= KPT_CONF).sum()) >= down.CLEAR for f in found)
        print(f"{path}: {len(frames) / fps / 60:.1f}분, 사람으로 잡힌 프레임 {sum(bool(x) for x in frames)}, 그중 관절 {down.CLEAR}개 이상 {clear}")
        with contextlib.redirect_stdout(io.StringIO()):
            sent = {m: replay(fps, frames, m) for m in MODES}
        for m in MODES:
            print(f"  {m}: 🚨 {sent[m]['urgent']}번  🟠 {sent[m]['check']}번")


if __name__ == "__main__":
    empty(sys.argv[2:]) if sys.argv[1:2] == ["--empty"] else saved()
