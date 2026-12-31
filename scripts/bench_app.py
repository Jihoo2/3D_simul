"""앱 분석 과정을 화면 없이 그대로 돌려 속도와 경보를 잰다 (RESULTS 54). 경보 기록(DB)·클립은 남기지 않는다.
영상: data/videos/jetson/{fall,adl}_*.mp4. 검출기는 POSE 환경변수로 고른다.
사용: python scripts/bench_app.py 이름             → runs/eval/jetson/이름.json
      python scripts/bench_app.py 이름 --quick     영상 2개로 속도만 빨리 확인 (경보 비교에는 쓰지 않음)
      python scripts/bench_app.py --compare 기준 비교"""
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from apps.safety import worker as app
from sim3d import paths
from sim3d.pose import POSE

VIDEOS, OUT = paths.VIDEO_DIR / "jetson", paths.ROOT / "runs" / "eval" / "jetson"
WARMUP = 30          # 처음 30프레임은 모델 준비 시간이 섞이므로 속도에서 뺀다
STAGES = {"read": "영상 읽기", "sr": "고해상도 변환", "pose": "관절 검출", "judge": "낙상 판단", "view3d": "화면·3D", "send": "보내기"}
KOREAN = {"fall": "🔴낙상", "floor": "🟠바닥", "urgent": "🚨긴급"}


class TimedYOLO(app.YOLO):
    """검출 시간을 전처리 / 모델 / 후처리로 나눠 모은다 (Ultralytics가 재 둔 값)."""
    speeds = []

    def track(self, *args, **kwargs):
        out = super().track(*args, **kwargs)
        self.speeds.append([out[0].speed[k] for k in ("preprocess", "inference", "postprocess")])
        return out


class NoClips:
    def __init__(self, fps): pass
    def add_frame(self, img, infos): pass
    def finish(self): pass


class BenchWorker(app.Worker):
    """앱의 Worker와 같고, 경보는 저장하지 않고 몇 초에 울렸는지만 모은다."""

    def __init__(self):
        super().__init__()
        self.events, self.ticks, self.stages = [], [], {}

    def emit_alarm(self, level, p, source, watched=False):
        self.events.append([level, round(self.status["frames"] / self.fps, 1)])

    def mark_recovered(self, p):
        self.events.append(["up", round(self.status["frames"] / self.fps, 1)])

    def record_frame(self, elapsed, rate, fps):
        self.ticks.append(time.perf_counter())

    def note(self, stage, sec):
        self.stages.setdefault(stage, []).append(sec * 1000)


def full_speed():
    """파일 재생 속도에 맞춰 쉬는 부분을 없애고, 기록이 앱 폴더에 남지 않게 한다."""
    app.time = SimpleNamespace(time=time.time, perf_counter=time.perf_counter, monotonic=time.monotonic, sleep=lambda s: None)
    app.YOLO = TimedYOLO
    app.ClipRecorder, app.DATA_DIR = NoClips, Path(tempfile.mkdtemp())
    app.source_path = lambda kind, value: str(VIDEOS / value)


def run_video(path):
    w = BenchWorker()
    TimedYOLO.speeds.clear()
    w.run_safe({"kind": "file", "value": path.name})
    if w.status["error"]:
        raise SystemExit(f"[bench] {path.name}: {w.status['error']}")
    return {"events": w.events, "frames": len(w.ticks), "ms": [round(v * 1000, 2) for v in np.diff(w.ticks)[WARMUP:]],
            "parts": {k: round(float(np.mean(v[WARMUP:])), 1) for k, v in w.stages.items()},
            "pose": np.array(TimedYOLO.speeds)[WARMUP:].mean(0).round(1).tolist()}


def show_speed(rows):
    ms = np.concatenate([r["ms"] for r in rows.values()])
    part = {k: np.mean([r["parts"][k] for r in rows.values()]) for k in STAGES}
    pre, net, post = np.mean([r["pose"] for r in rows.values()], axis=0)
    print(f"\n속도: 평균 {1000 / ms.mean():.1f} FPS | 한 프레임 평균 {ms.mean():.1f} ms, 느린 5% {np.percentile(ms, 95):.1f} ms")
    print("구간(ms, 동시에 돌아감): " + " | ".join(f"{name} {part[k]:.1f}" for k, name in STAGES.items()))
    print(f"관절 검출 안(ms): 전처리 {pre:.1f} | 모델 {net:.1f} | 후처리 {post:.1f} | 추적·나머지 {part['pose'] - pre - net - post:.1f}")


def label(events):
    return " ".join(f"{KOREAN[e]}{t}s" for e, t in events if e != "up") or "-"


def bench(name, quick=False):
    full_speed()
    videos = sorted(VIDEOS.glob("*.mp4"))
    videos = [videos[0], videos[-1]] if quick and videos else videos
    if not videos:
        raise SystemExit(f"[bench] 영상이 없음: {VIDEOS}")
    print(f"[bench] {name}: 검출기 {POSE}, 영상 {len(videos)}개", flush=True)
    rows = {}
    for path in videos:
        rows[path.name] = run_video(path)
        print(f"  {path.name:16s} {rows[path.name]['frames']:4d}프레임  {label(rows[path.name]['events'])}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    show_speed(rows)


def kinds(row):
    return {e for e, _ in row["events"] if e != "up"}


def compare(base, other):
    a, b = (json.loads((OUT / f"{n}.json").read_text(encoding="utf-8")) for n in (base, other))
    if a.keys() != b.keys():
        raise SystemExit("[bench] 두 결과의 영상 목록이 다름")
    lost = [n for n in a if kinds(a[n]) and not kinds(b[n])]
    new = [n for n in a if kinds(b[n]) and not kinds(a[n])]
    changed = [n for n in a if kinds(a[n]) and kinds(b[n]) and kinds(a[n]) != kinds(b[n])]
    print(f"{base} → {other}: 영상 {len(a)}개 | 경보가 사라짐 {len(lost)} | 새로 생김 {len(new)} | 종류가 달라짐 {len(changed)}")
    for n in lost + new + changed:
        print(f"  {n}: {label(a[n]['events'])}  →  {label(b[n]['events'])}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compare"]:
        compare(*sys.argv[2:4])
    else:
        bench(sys.argv[1], "--quick" in sys.argv)
