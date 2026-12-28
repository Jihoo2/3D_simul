"""최종 시험 (URFD·Le2i, 개발에 쓰지 않은 데이터, 딱 한 번). 판단 과정은 eval_app.py·앱과 같은 함수를 쓴다.
  python scripts/eval_final.py --check       목록·정답만 확인 (모델을 돌리지 않음)
  python scripts/eval_final.py --set dev     CAUCAFall로 스크립트 검사 (이미 아는 49/2/5가 나와야 함)
  python scripts/eval_final.py --set final   최종 시험. 영상마다 저장해 끊기면 이어서 하고, 끝난 뒤에는 저장된 결과만 다시 보여 준다"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

import eval_caucafall as base
from sim3d import paths

FINAL = paths.DATASET_DIR / "final_test"
OUT = paths.ROOT / "runs" / "eval" / "final"
LE2I = ("Coffee_room_01", "Coffee_room_02", "Home_01", "Home_02")   # 정답 파일이 있는 장소만 (강의실·사무실은 정답이 없어 제외)
UNLABELED = {("Coffee_room_01", 26), ("Coffee_room_02", 50), ("Coffee_room_02", 52)}   # 정답 파일에 낙상 여부가 없어 실행 전에 제외
SETTINGS = ("SEQ", "POSE", "ROTATE", "ROT_STATE", "ROT_DIST", "SR_EVERY", "FILL_GAPS", "KEEP_TIME", "DEGRADE", "SR", "TRACK", "TRACKER")


# ---------- 목록과 정답: {set, group, name, fall, start(넘어지기 시작한 프레임, 1부터), path} ----------
def le2i_label(txt):
    """첫 두 줄 = 넘어짐 시작·끝 프레임, 0이면 일상. 두 줄이 없는 파일은 (None, 0)으로 돌려 사람이 확인한다."""
    head = [ln.strip() for ln in txt.read_text(errors="replace").splitlines() if ln.strip()][:2]
    if len(head) < 2 or not all(h.isdigit() for h in head):
        return None, 0
    start, end = map(int, head)
    return end > 0, start


def le2i_items():
    out = []
    for scene in LE2I:
        for avi in sorted((FINAL / "le2i" / scene).rglob("*.avi"), key=base.frame_number):
            txt = next((FINAL / "le2i" / scene).rglob(f"Annotation*/{avi.stem}.txt"), None)
            if (scene, base.frame_number(avi)) in UNLABELED:
                continue
            fall, start = le2i_label(txt) if txt else (None, 0)
            out.append({"set": "le2i", "group": scene, "name": avi.stem, "fall": fall, "start": start, "path": str(avi)})
    return out


def urfd_starts():
    """특징 표의 라벨: -1 서 있음 / 0 넘어지는 중 / 1 누움 → 처음 0이 된 프레임."""
    out = {}
    for line in (FINAL / "urfd" / "urfall-cam0-falls.csv").read_text().splitlines():
        name, frame, label = line.split(",")[:3]
        if int(float(label)) == 0:
            out.setdefault(name.strip(), int(float(frame)))
    return out


def urfd_items():
    starts, out = urfd_starts(), []
    for z in sorted((FINAL / "urfd").glob("*-cam0-rgb.zip")):
        name = z.name.replace("-cam0-rgb.zip", "")
        fall = name.startswith("fall")
        out.append({"set": "urfd", "group": "낙상" if fall else "일상", "name": name, "fall": fall,
                    "start": starts.get(name, 0), "path": str(z)})
    return out


def dev_items():
    return [{"set": "dev", "group": f.name, "name": f"{f.parent.name}/{f.name}", "fall": f.name.startswith("Fall"),
             "start": 0, "path": str(next(f.glob("*.avi")))} for f in base.videos()]


# ---------- 프레임 읽기 ----------
def zip_frames(path):
    with zipfile.ZipFile(path) as z:
        for n in sorted(n for n in z.namelist() if n.lower().endswith(".png")):
            yield cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)


def avi_frames(path):
    cap = cv2.VideoCapture(path)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
    cap.release()


def ffmpeg_path():
    """ffmpeg 실행 파일: 설치된 것 → 파이썬 묶음(imageio-ffmpeg) 순서로 찾는다."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise SystemExit("[final] ffmpeg가 없음 → pip install imageio-ffmpeg 후 다시 실행")


def avi_header(path):
    """AVI 머리글에서 (가로, 세로, fps, 프레임 수, 영상 코덱)을 읽는다."""
    data = Path(path).read_bytes()[:100_000]
    if b"avih" not in data or b"vids" not in data:
        raise RuntimeError(f"AVI 머리글이 없음: {path}")
    k = data.index(b"avih") + 8
    usec, total = struct.unpack_from("<I", data, k)[0], struct.unpack_from("<I", data, k + 16)[0]
    w, h = struct.unpack_from("<II", data, k + 32)
    v = data.index(b"vids")
    scale, rate = struct.unpack_from("<II", data, v + 20)
    return w, h, rate / scale if scale else 1e6 / usec, total, data[v + 4:v + 8].decode("latin1")


def ffmpeg_frames(path):
    """Le2i 영상은 OpenCV가 읽다가 죽어서 ffmpeg로 푼다. 소리는 버리고, 프레임을 더하거나 빼지 않는다."""
    w, h, *_ = avi_header(path)
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(path), "-an", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    with tempfile.TemporaryFile() as err:
        run = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=w * h * 3)
        n = 0
        while len(raw := run.stdout.read(w * h * 3)) == w * h * 3:
            n += 1
            yield np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()
        run.stdout.close()
        code = run.wait()
        err.seek(0)
        why = err.read().decode(errors="replace").strip().splitlines()[-3:]
    if n == 0 or code != 0:
        raise RuntimeError(f"영상을 읽지 못함: {Path(path).parent.parent.name}/{Path(path).name} (종료 코드 {code}, {n}프레임) {' / '.join(why)}")


def frames_of(item):
    return {"urfd": zip_frames, "le2i": ffmpeg_frames, "dev": avi_frames}[item["set"]](item["path"])


def fps_of(item):
    if item["set"] == "urfd":                                         # 시간 표(ms)의 프레임 간격
        rows = (FINAL / "urfd" / f"{item['name']}-data.csv").read_text().splitlines()
        ms = np.array([float(r.split(",")[1]) for r in rows if r.strip()])
        return float(round(1000 / np.median(np.diff(ms))))
    if item["set"] == "dev":
        import eval_caucafall_seq as seq
        return seq.video_fps(Path(item["path"]).parent)
    return avi_header(item["path"])[2]


# ---------- 판단 (eval_app.video_events와 같은 순서, 경보가 울린 프레임도 기록) ----------
def run_video(item, model, device):
    import eval_app as app
    fps, people, alarms, n, sr, sr_name = fps_of(item), {}, [], 0, None, None
    pose = app.YOLO(app.POSE)
    for i, frame in enumerate(frames_of(item)):
        if i == 0:
            sr_name = app.resolve_sr("auto", frame.shape[0])
            sr = app.cached_sr(sr_name, device) if sr_name else None
        big = app.upscale_frame(sr, frame, i) if sr else frame
        found = app.tracked_people(pose.track(big, imgsz=960, conf=0.25, persist=True, tracker=app.TRACKER, verbose=False)[0])
        lost = app.lost_pid(people, i, fps) if app.rotate_on(sr_name) and not found else None
        if lost is not None and (not app.ROT_STATE or app.is_falling(people[lost])):
            found = app.rescue_lost(pose, big, lost, people[lost]["box"])
        active = {f[0] for f in found}
        for pid, box, xy, conf in found:
            p = app.get_person(people, pid, box, i, fps, active, lambda: app.new_person(fps))
            p["box"] = box
            ev = app.update_person(p, xy, conf, model, fps, device, None, i)
            if ev:
                alarms.append([ev, i + 1])
        alarms += [[ev, i + 1] for ev in app.tick_missing(people, active, fps)]
        app.forget_old(people, i, fps)
        n = i + 1
    for p in people.values():
        alarms += [[ev, n] for ev in app.flush_alarm(p["alarm"], p["probs"], fps)]
    return {"fps": fps, "frames": n, "sr": sr_name, "alarms": alarms}


# ---------- 집계 ----------
def outcome(r):
    """낙상 영상: 넘어지기 시작한 뒤의 🔴만 맞힘(red). 그 전에만 울렸으면 early. 일상 영상: 🔴면 red."""
    reds = [f for ev, f in r["alarms"] if ev == "fall"]
    if any(f >= r["start"] for f in reds):
        return "red"
    if reds:
        return "early"
    return "orange" if r["alarms"] else "none"


def wilson(k, n):
    """비율의 95% 신뢰구간 (%)."""
    if n == 0:
        return "-"
    p, z = k / n, 1.96
    mid, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return f"{100 * (mid - half) / (1 + z * z / n):.0f}~{100 * (mid + half) / (1 + z * z / n):.0f}%"


def line(tag, rows):
    f, a = [r for r in rows if r["fall"]], [r for r in rows if not r["fall"]]
    hit, fa = sum(outcome(r) == "red" for r in f), sum(outcome(r) == "red" for r in a)
    org = sum(outcome(r) == "orange" for r in a)
    pct = lambda k, n: f"{k}/{n} ({100 * k / n:.0f}%, {wilson(k, n)})" if n else "-"
    print(f"[{tag}] 낙상 🔴 {pct(hit, len(f))} | 일상 🔴 {pct(fa, len(a))} | 일상 🟠 {org}/{len(a)}")


def report(rows):
    for s in dict.fromkeys(r["set"] for r in rows):
        part = [r for r in rows if r["set"] == s]
        line(s, part)
        for g in dict.fromkeys(r["group"] for r in part):
            line(f"  {g}", [r for r in part if r["group"] == g])
        delay = [(next(f for ev, f in r["alarms"] if ev == "fall" and f >= r["start"]) - r["start"]) / r["fps"]
                 for r in part if r["fall"] and r["start"] and outcome(r) == "red"]
        if delay:
            print(f"[{s}] 넘어지기 시작 → 🔴 경보: 중앙값 {np.median(delay):.1f}초, 90% {np.percentile(delay, 90):.1f}초")
        print(f"[{s}] 놓친 낙상:", [f"{r['group']}/{r['name']}({outcome(r)})" for r in part if r["fall"] and outcome(r) != "red"])
        print(f"[{s}] 일상 🔴:", [f"{r['group']}/{r['name']}" for r in part if not r["fall"] and outcome(r) == "red"])


# ---------- 실행 ----------
def measure(item):
    """(프레임 수, 파일에 적힌 프레임 수, 세로, 가로, fps). 모델은 돌리지 않는다."""
    if item["set"] == "le2i":
        w, h, fps, total, _ = avi_header(item["path"])
        return sum(1 for _ in ffmpeg_frames(item["path"])), total, h, w, fps
    names = [n for n in zipfile.ZipFile(item["path"]).namelist() if n.lower().endswith(".png")]
    return len(names), len(names), *next(zip_frames(item["path"])).shape[:2], fps_of(item)


def try_measure(item):
    try:
        return measure(item)
    except RuntimeError as e:
        print("[check] 실패 —", e, flush=True)


def check():
    """정답·크기·길이를 확인한다. 끝까지 읽히는지도 본다."""
    le2i = le2i_items()
    print(f"[check] 읽는 도구 {ffmpeg_path()} | OpenCV {cv2.__version__} | Le2i 영상 코덱 {avi_header(le2i[0]['path'])[4]}", flush=True)
    for items in (urfd_items(), le2i):
        total = 0
        for g in dict.fromkeys(i["group"] for i in items):
            pairs = [(i, try_measure(i)) for i in items if i["group"] == g]
            bad = sum(x is None for _, x in pairs)
            part, m = [i for i, x in pairs if x], [x for _, x in pairs if x]
            total += sum(x[0] for x in m)
            print(f"[check] {items[0]['set']} {g}: 읽음 {len(part)}개, 실패 {bad}개, 낙상 {sum(i['fall'] is True for i in part)}, 일상 {sum(i['fall'] is False for i in part)}, "
                  f"크기 {sorted({f'{x[3]}x{x[2]}' for x in m})}, fps {sorted({round(x[4], 2) for x in m})}\n"
                  f"        정답 불명 {[i['name'] for i in part if i['fall'] is None]}, 시작 프레임이 없거나 영상보다 뒤인 낙상 "
                  f"{[(i['name'], i['start'], x[0]) for i, x in zip(part, m) if i['fall'] and not 0 < i['start'] <= x[0]]}, "
                  f"덜 읽힌 영상 {[(i['name'], x[0], x[1]) for i, x in zip(part, m) if x[0] < x[1] - 2]}", flush=True)
        print(f"[check] {items[0]['set']} 전체 {len(items)}개, {total}프레임", flush=True)


def git(*args):
    return subprocess.run(["git", "-c", "core.quotepath=false", *args], cwd=paths.ROOT, capture_output=True, text=True).stdout.strip()


def frozen():
    """지금 버전: 커밋 번호 + 가중치 지문. 커밋하지 않은 코드나 바꾼 설정이 있으면 멈춘다."""
    from fallguard.classify import WEIGHTS
    from sim3d.pose import POSE
    changed = [k for k in SETTINGS if k in os.environ]
    dirty = git("status", "--porcelain", "--", "src", "apps", "scripts")
    if changed or dirty:
        raise SystemExit(f"[final] 멈춤 — 바꾼 환경변수 {changed}, 커밋하지 않은 코드:\n{dirty}")
    files = [Path(w) for w in WEIGHTS.split(",")] + [paths.ROOT / POSE]
    code = "+".join(git("rev-parse", "--short", f"HEAD:{d}") for d in ("src", "scripts"))
    return code + " " + " ".join(hashlib.sha256(f.read_bytes()).hexdigest()[:8] for f in files)


def main(name):
    import torch
    from fallguard.classify import WEIGHTS
    from fallguard.model import load_model
    items = dev_items() if name == "dev" else urfd_items() + le2i_items()
    unknown = [f"{i['group']}/{i['name']}" for i in items if i["fall"] is None]
    if unknown:
        raise SystemExit(f"[final] 정답을 읽지 못한 영상이 있어 멈춤: {unknown}")
    version = frozen() if name == "final" else "dev"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.jsonl"
    if name == "dev":
        path.unlink(missing_ok=True)
    rows = [json.loads(ln) for ln in path.read_text().splitlines()] if path.exists() else []
    if rows and rows[0]["version"] != version:
        raise SystemExit(f"[final] 멈춤 — 앞서 돌린 버전({rows[0]['version']})과 지금({version})이 다름")
    done = {(r["set"], r["group"], r["name"]) for r in rows}
    todo = [i for i in items if (i["set"], i["group"], i["name"]) not in done]
    device, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    model = load_model(WEIGHTS, device) if todo else None
    print(f"[{name}] 버전 {version} | 저장된 결과 {len(rows)}개, 남은 영상 {len(todo)}개", flush=True)
    for k, it in enumerate(todo, 1):
        rows.append({**it, **run_video(it, model, device), "version": version})
        with path.open("a") as f:
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
        if k % 10 == 0 or k == len(todo):
            print(f"[{name}] {k}/{len(todo)}  {(time.time() - t0) / 60:.1f}분", flush=True)
    report(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--check", action="store_true")
    a.add_argument("--set", choices=("dev", "final"))
    a = a.parse_args()
    check() if a.check else main(a.set or "dev")
