"""최종 시험 뒤 원인 분석 (모델·규칙은 바꾸지 않음). URFD 낙상 30개와 비교용 Le2i 낙상을 다시 돌려 어느 단계에서 놓쳤는지 센다.
단계: 넘어진 뒤 남은 시간 → 사람 검출 → 관절 9개 이상 → GRU 판단 → 바닥 0.75초 연속
사용: python scripts/diagnose_final.py     그림: runs/diag/final_urfd.jpg (영상마다 마지막 프레임)"""
import cv2
import numpy as np
import torch

import eval_app as app
import eval_final as ef
from fallguard.alarm import ALARM_SEC
from fallguard.classify import MIN_VISIBLE, WEIGHTS
from sim3d import paths
from sim3d.pose import KPT_CONF

OUT = paths.ROOT / "runs" / "diag"
NAMES = ["정상", "넘어짐", "쓰러짐", "바닥"]
LE2I_N = 12                      # 비교용으로 볼 Le2i 낙상 수 (장소마다 고르게)


def lying_seconds(name, fps):
    """URFD 표에서 '누움(1)'으로 적힌 마지막 프레임 - 첫 프레임 (초)."""
    rows = [ln.split(",")[:3] for ln in (ef.FINAL / "urfd" / "urfall-cam0-falls.csv").read_text().splitlines()]
    f = [int(float(r[1])) for r in rows if r[0].strip() == name and int(float(r[2])) == 1]
    return (max(f) - min(f) + 1) / fps if f else 0.0


def longest(flags):
    best = n = 0
    for f in flags:
        n = n + 1 if f else 0
        best = max(best, n)
    return best


def trace(item, model, device):
    """프레임마다 (검출한 사람 수, 가장 많이 보인 관절 수, 판단 종류 또는 None)와 마지막 그림."""
    fps, people, log, last, sr, name = ef.fps_of(item), {}, [], None, None, None
    pose = app.YOLO(app.POSE)
    for i, frame in enumerate(ef.frames_of(item)):
        if i == 0:
            name = app.resolve_sr("auto", frame.shape[0])
            sr = app.cached_sr(name, device) if name else None
        big = app.upscale_frame(sr, frame, i) if sr else frame
        found = app.tracked_people(pose.track(big, imgsz=960, conf=0.25, persist=True, tracker=app.TRACKER, verbose=False)[0])
        lost = app.lost_pid(people, i, fps) if app.rotate_on(name) and not found else None
        if lost is not None and (not app.ROT_STATE or app.is_falling(people[lost])):
            found = app.rescue_lost(pose, big, lost, people[lost]["box"])
        active, seen, cls = {f[0] for f in found}, 0, None
        last = big.copy()
        for pid, box, xy, conf in found:
            p = app.get_person(people, pid, box, i, fps, active, lambda: app.new_person(fps))
            p["box"], before = box, len(p["probs"])
            app.update_person(p, xy, conf, model, fps, device, None, i)
            if (conf >= KPT_CONF).sum() >= seen:
                seen = int((conf >= KPT_CONF).sum())
                cls = int(p["probs"][-1].argmax()) if len(p["probs"]) > before else None
            cv2.rectangle(last, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 2)
            for (x, y), c in zip(xy, conf):
                if c >= KPT_CONF:
                    cv2.circle(last, (int(x), int(y)), 4, (0, 255, 255), -1)
        app.forget_old(people, i, fps)
        log.append((len(found), seen, cls))
    return fps, log, last


def reason(after, down, found, vis, normal, fps):
    """처음 막힌 단계 하나."""
    if down >= ALARM_SEC:
        return "바닥 0.75초 충족"
    if after < ALARM_SEC + 0.5:
        return "남은 영상이 짧음"
    if found < 0.5:
        return "사람을 못 찾음"
    if vis < 0.5:
        return "관절 부족"
    return "정상으로 판단" if normal > 0.5 else "판단이 끊김·섞임"


def row(item, model, device):
    fps, log, last = trace(item, model, device)
    part = log[max(item["start"] - 1, 0):]
    end = part[-max(1, round(fps)):]                                       # 마지막 1초 = 넘어진 뒤의 모습
    cls = [c for _, _, c in end if c is not None]
    share = [round(100 * cls.count(k) / len(end)) for k in range(4)]
    after, down = len(part) / fps, longest(c in (2, 3) for _, _, c in part) / fps
    found, vis = np.mean([n > 0 for n, _, _ in end]), np.mean([v >= MIN_VISIBLE for _, v, _ in end])
    why = reason(after, down, found, vis, share[0] / 100, fps)
    lie = f" 누움표시 {lying_seconds(item['name'], fps):.1f}초" if item["set"] == "urfd" else ""
    print(f"[diag] {item['group'][:14]}/{item['name']:10s} 시작 뒤 {after:.1f}초{lie} | 마지막 1초: 검출 {100 * found:3.0f}% 관절충분 {100 * vis:3.0f}% "
          f"{' '.join(f'{n} {v}%' for n, v in zip(NAMES, share))} 보류 {100 - sum(share)}% | 바닥 최장 {down:.2f}초 → {why}", flush=True)
    return item["set"], why, last


def sheet(images, cols=6):
    cells = [cv2.resize(im, (320, 240)) for im in images]
    cells += [cells[0] * 0] * (-len(cells) % cols)
    return np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = app.load_model(WEIGHTS, device)
    le2i = [i for i in ef.le2i_items() if i["fall"]]
    items = [i for i in ef.urfd_items() if i["fall"]] + le2i[::max(1, len(le2i) // LE2I_N)][:LE2I_N]
    rows = [row(i, model, device) for i in items]
    for s in ("urfd", "le2i"):
        why = [w for t, w, _ in rows if t == s]
        print(f"[diag] {s} 낙상 {len(why)}개 요약:", {w: why.count(w) for w in sorted(set(why), key=why.count, reverse=True)})
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "final_urfd.jpg"), sheet([im for t, _, im in rows if t == "urfd"]))


if __name__ == "__main__":
    main()
