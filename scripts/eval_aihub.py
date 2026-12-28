"""최종 시험 2: AI 허브 「낙상사고 위험동작 영상-센서 쌍 데이터」 Validation (RESULTS 43). 판단은 eval_final.py와 같은 함수.
같은 동작을 8방향에서 찍었으므로 동작마다 카메라 하나만 무작위로 뽑는다 (시드 고정). 압축은 풀지 않고 하나씩 꺼내 읽고 지운다.
원본·영상 이름은 외부로 내보낼 수 없어 화면에는 개수만 출력한다.
  python scripts/eval_aihub.py --zip <VS.zip 경로> --check   정답·영상 짝, 크기, 길이 확인 (모델을 돌리지 않음)
  python scripts/eval_aihub.py --zip <VS.zip 경로>           최종 시험 (끊기면 이어서 함)"""
import argparse
import json
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

import eval_final as ef

LABELS = ef.paths.DATASET_DIR / "aihub_fall" / "VL.zip"
OUT = ef.OUT / "aihub.jsonl"
SEED = 0


def real_name(info):
    """한글 이름이 깨지지 않게 (윈도우에서 만든 압축)."""
    try:
        return info.filename if info.flag_bits & 0x800 else info.filename.encode("cp437").decode("cp949")
    except UnicodeError:
        return info.filename


def load_labels():
    """영상 라벨 → {영상 이름: 장소·동작·카메라·넘어지기 시작한 프레임}"""
    out = {}
    with zipfile.ZipFile(LABELS) as z:
        for i in z.infolist():
            name = PurePosixPath(real_name(i))
            if name.parts[0] == "영상" and name.suffix == ".json":
                d = json.loads(z.read(i).decode("utf-8-sig"))
                s = d["scene_info"]
                out[name.stem] = {"fall": s["scene_IsFall"] == "낙상", "start": d["sensordata"]["fall_start_frame"], "cam": s["cam_num"],
                                  "kind": s["scene_cat_name"], "place": s["scene_loc"], "aid": s["scene_method"]}
    return out


def pick(labels):
    """동작마다 카메라 하나. 카메라 8대가 고르게 뽑히도록 섞은 순서대로 돌아가며 고른다."""
    events, rng = {}, np.random.default_rng(SEED)
    for name in sorted(labels):
        events.setdefault(name.rsplit("_C", 1)[0], {})[labels[name]["cam"]] = name
    order = rng.permutation(sorted(events))
    shift = int(rng.integers(8))
    return [events[e][sorted(events[e])[(k + shift) % len(events[e])]] for k, e in enumerate(order)]


def videos(path):
    with zipfile.ZipFile(path) as z:
        return {PurePosixPath(real_name(i)).stem: i.filename for i in z.infolist() if i.filename.lower().endswith(".mp4")}


class Clip:
    """압축에서 영상 하나를 임시로 꺼냈다가 끝나면 지운다."""
    def __init__(self, zip_path, member):
        self.zip_path, self.member = zip_path, member

    def __enter__(self):
        self.dir = tempfile.TemporaryDirectory()
        path = Path(self.dir.name) / "v.mp4"
        with zipfile.ZipFile(self.zip_path) as z, z.open(self.member) as src, path.open("wb") as dst:
            while block := src.read(1 << 22):
                dst.write(block)
        return str(path)

    def __exit__(self, *_):
        self.dir.cleanup()


def items(zip_path):
    labels, found = load_labels(), videos(zip_path)
    names = pick(labels)
    missing = sum(n not in found for n in names)
    if missing:
        raise SystemExit(f"[aihub] 멈춤 — 정답과 짝이 맞는 영상이 없는 것 {missing}개 / {len(names)}개")
    return [{"set": "aihub", "group": labels[n]["kind"], "name": n, "member": found[n], **labels[n]} for n in names]


def check(zip_path):
    todo, seen = items(zip_path), []
    for k, it in enumerate(todo, 1):
        with Clip(zip_path, it["member"]) as path:
            cap = cv2.VideoCapture(path)
            ok, _ = cap.read()
            seen.append((ok, int(cap.get(3)), int(cap.get(4)), round(cap.get(5), 2), int(cap.get(7))))
            cap.release()
        if k % 50 == 0:
            print(f"[check] {k}/{len(todo)}", flush=True)
    left = [(n - it["start"]) / fps for it, (_, _, _, fps, n) in zip(todo, seen) if it["fall"] and fps]
    print(f"[check] 동작 {len(todo)}개, 낙상 {sum(i['fall'] for i in todo)}, 비낙상 {sum(not i['fall'] for i in todo)}, 못 여는 영상 {sum(not s[0] for s in seen)}개")
    print("[check] 크기·fps·프레임 수", Counter(s[1:] for s in seen).most_common(6))
    print("[check] 카메라별", sorted(Counter(i["cam"] for i in todo).items()), "| 장소", Counter(i["place"] for i in todo).most_common())
    print(f"[check] 넘어지기 시작한 뒤 남은 시간: 최소 {min(left):.1f}초, 중앙값 {np.median(left):.1f}초 | 시작 프레임이 없는 낙상 {sum(i['fall'] and i['start'] <= 0 for i in todo)}개")


def report(rows):
    ef.line("aihub", rows)
    for title, key in (("동작", "kind"), ("장소", "place"), ("보조기구", "aid"), ("카메라", "cam")):
        for g in sorted({str(r[key]) for r in rows}):
            ef.line(f"  {title} {g}", [r for r in rows if str(r[key]) == g])
    print("[aihub] 놓친 낙상의 상태:", dict(Counter(ef.outcome(r) for r in rows if r["fall"] and ef.outcome(r) != "red")))
    delay = [(next(f for ev, f in r["alarms"] if ev == "fall" and f >= r["start"]) - r["start"]) / r["fps"] for r in rows if r["fall"] and ef.outcome(r) == "red"]
    if delay:
        print(f"[aihub] 넘어지기 시작 → 🔴 경보: 중앙값 {np.median(delay):.1f}초, 90% {np.percentile(delay, 90):.1f}초")


def main(zip_path):
    import torch
    from fallguard.classify import WEIGHTS
    from fallguard.model import load_model
    version, todo = ef.frozen(), items(zip_path)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in OUT.read_text().splitlines()] if OUT.exists() else []
    if rows and rows[0]["version"] != version:
        raise SystemExit(f"[aihub] 멈춤 — 앞서 돌린 버전({rows[0]['version']})과 지금({version})이 다름")
    done = {r["name"] for r in rows}
    todo = [i for i in todo if i["name"] not in done]
    device, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    model = load_model(WEIGHTS, device)
    ef.frames_of, ef.fps_of = lambda it: ef.avi_frames(it["path"]), lambda it: cv2.VideoCapture(it["path"]).get(cv2.CAP_PROP_FPS)
    print(f"[aihub] 버전 {version} | 저장된 결과 {len(rows)}개, 남은 영상 {len(todo)}개", flush=True)
    for k, it in enumerate(todo, 1):
        with Clip(zip_path, it["member"]) as path:
            rows.append({**it, **ef.run_video({**it, "path": path}, model, device), "version": version})
        with OUT.open("a") as f:
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
        if k % 10 == 0 or k == len(todo):
            spent = (time.time() - t0) / 60
            print(f"[aihub] {k}/{len(todo)}  {spent:.1f}분, 남은 시간 약 {spent / k * (len(todo) - k):.0f}분", flush=True)
    report(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--zip", required=True)
    a.add_argument("--check", action="store_true")
    a = a.parse_args()
    check(a.zip) if a.check else main(a.zip)
