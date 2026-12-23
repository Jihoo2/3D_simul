"""산업안전 앱 성능 측정 (docs/MONITORING.md 3단계). 실행 중인 앱에 API로 분석을 시키고 /metrics 전후 차이로 계산한다.
그래프 눈금을 읽는 대신 정확한 값: 구간별 평균·p95, 처리 FPS, 화면 지연(0.5초마다 표본).
실행: python scripts/measure_app.py --file lecture_4.mp4 --sr auto --repeat 2
결과: outputs/monitoring/<시각>_<파일>_<sr>.json (outputs/는 저장소에 올리지 않음)"""
import argparse
import json
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path

URL = "http://localhost:8100"
STAGES = ("sr", "pose", "judge", "view3d", "total")
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "monitoring"
LINE = re.compile(r'^(\w+)(?:\{(.*)\})? (\S+)$')
LABEL = re.compile(r'(\w+)="([^"]*)"')


def api(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(URL + path, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def read_metrics():
    """/metrics 텍스트 → {(이름, (라벨들)): 값}."""
    with urllib.request.urlopen(URL + "/metrics", timeout=10) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        m = LINE.match(line)
        if m and not line.startswith("#"):
            labels = tuple(sorted(LABEL.findall(m.group(2) or "")))
            out[(m.group(1), labels)] = float(m.group(3))
    return out


def diff(after, before, name, **labels):
    key = (name, tuple(sorted(labels.items())))
    return after.get(key, 0.0) - before.get(key, 0.0)


def buckets(after, before, stage):
    """해당 구간의 (상한, 누적 개수) 목록, 상한 오름차순."""
    rows = [(float(dict(k[1])["le"]), v - before.get(k, 0.0)) for k, v in after.items()
            if k[0] == "safety_stage_seconds_bucket" and dict(k[1]).get("stage") == stage]
    return sorted(rows)


def quantile(rows, q):
    """Prometheus histogram_quantile과 같은 방식: 해당 칸 안에서 선형 보간."""
    total = rows[-1][1] if rows else 0
    if total <= 0:
        return None
    rank, prev_le, prev_n = q * total, 0.0, 0.0
    for le, n in rows:
        if n >= rank:
            if le == float("inf"):
                return prev_le
            return prev_le + (le - prev_le) * (rank - prev_n) / max(n - prev_n, 1e-9)
        prev_le, prev_n = le, n
    return prev_le


def stage_stats(after, before):
    stats = {}
    for st in STAGES:
        n = diff(after, before, "safety_stage_seconds_count", stage=st)
        s = diff(after, before, "safety_stage_seconds_sum", stage=st)
        p95 = quantile(buckets(after, before, st), 0.95)
        stats[st] = {"avg_ms": round(s / n * 1000, 1) if n else None, "p95_ms": round(p95 * 1000, 1) if p95 else None}
    return stats


def setup(file, sr):
    api("PUT", "/api/settings", {"sr_mode": sr})
    info = api("POST", "/api/source", {"kind": "file", "value": file})
    if not info.get("ok"):
        raise SystemExit(f"입력 오류: {info}")
    return info


def wait_done(delays):
    """분석이 끝날 때까지 0.5초마다 화면 지연을 표본으로 모은다."""
    while api("GET", "/api/status")["running"]:
        m = read_metrics()
        delays.append(m.get(("safety_display_delay_seconds", ()), 0.0))
        time.sleep(0.5)


def run_once(file, sr):
    before, delays, t0 = read_metrics(), [], time.time()
    if not api("POST", "/api/start")["ok"]:
        raise SystemExit("이미 분석 중이에요. 앱에서 정지한 뒤 다시 실행하세요")
    time.sleep(1.0)
    wait_done(delays)
    after = read_metrics()
    frames = diff(after, before, "safety_frames_total")
    total = diff(after, before, "safety_stage_seconds_sum", stage="total")
    delays = [d for d in delays if d > 0]
    return {"file": file, "sr": sr, "frames": int(frames), "wall_sec": round(time.time() - t0, 1),
            "fps": round(frames / total, 1) if total else None,
            "delay_avg_s": round(sum(delays) / len(delays), 2) if delays else None,
            "delay_max_s": round(max(delays), 2) if delays else None,
            "alarms": int(sum(diff(after, before, "safety_alarms_total", level=lv) for lv in ("fall", "floor"))),
            "stages": stage_stats(after, before)}


def print_result(i, r, src):
    print(f"\n[{i}] {r['file']}  {src['width']}x{src['height']} {src['fps']}fps  sr={r['sr']}(실제 {src['sr']})")
    print(f"  프레임 {r['frames']}  처리 FPS {r['fps']}  화면 지연 평균 {r['delay_avg_s']}s / 최대 {r['delay_max_s']}s  경보 {r['alarms']}")
    for st, v in r["stages"].items():
        print(f"  {st:7s} 평균 {v['avg_ms']} ms   p95 {v['p95_ms']} ms")


def save(results, file, sr):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_{Path(file).stem}_{sr}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="lecture_4.mp4", help="data/app/uploads/ 안의 파일 이름")
    ap.add_argument("--sr", default="auto", choices=["auto", "x4v3", "off"])
    ap.add_argument("--repeat", type=int, default=2, help="같은 조건 반복 (첫 회는 모델 로딩이 섞일 수 있음)")
    a = ap.parse_args()
    src = setup(a.file, a.sr)
    results = []
    for i in range(1, a.repeat + 1):
        results.append(run_once(a.file, a.sr))
        print_result(i, results[-1], src)
    save(results, a.file, a.sr)


if __name__ == "__main__":
    main()
