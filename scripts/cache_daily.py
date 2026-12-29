"""일상 동작 데이터 세 개에서 관절을 뽑아 저장한다 (학습용, 로컬 전용). 형식은 cache_app.py와 같다.
  Ursul(figshare 28596332, CC BY 4.0) · Indoor Action(Zenodo 14551902, BSD 3-Clause) · GMDCSA-24(일상 영상만, CC BY 4.0)
압축은 풀지 않고 하나씩 꺼내 읽고 지운다. 끊기면 이어서 한다.
사용: python scripts/cache_daily.py   → runs/eval/app_cache/daily/{ursul,indoor,gmdcsa}"""
import contextlib
import re
import time
import zipfile
from collections import Counter

import cv2
import torch

import cache_app as ca
import cache_final as cf
import eval_aihub as ah
import eval_final as ef

DATA, OUT = ef.paths.DATASET_DIR, ca.CACHE / "daily"


# ---------- 영상 목록: (데이터 이름, 저장 이름, 압축 파일, 압축 안 경로) ----------
def members(folder):
    path = next((DATA / folder).glob("*.zip"), None)
    if path is None:
        raise SystemExit(f"[daily] 압축 파일이 없음: {DATA / folder}")
    with zipfile.ZipFile(path) as z:
        return path, [n for n in z.namelist() if n.endswith(".mp4") and "__MACOSX" not in n]


def ursul_items():
    """ADL_S10_A19_L_1_파일이름 (S 사람, A 동작)"""
    path, names = members("ursul")
    for n in names:
        m = re.search(r"/(ADL|Fall)/SBJ_(\d+)_LOC\d+/ACT(\d+)_(\w+)/([^/]+)\.mp4$", n)
        if m and "broken" not in n:
            yield "ursul", f"{m[1]}_S{m[2]}_A{int(m[3]):02d}_{m[4]}_{m[5].replace(' ', '')}", path, n


def indoor_items():
    """동작_S0_파일이름. 사람이 없는 no_action은 뺀다."""
    path, names = members("indoor")
    for n in names:
        kind, stem = n.split("/")[-2], n.split("/")[-1][:-4]
        if kind != "no_action":
            yield "indoor", f"{kind.replace(' ', '-')}_{re.search(r'(S[0-9]+)[)]$', stem)[1]}_{stem.replace(' ', '')}", path, n


def gmdcsa_items():
    """ADL_S1_번호. 이미 가지고 있는 파일이라 압축이 아니다."""
    for p in sorted((DATA / "gmdcsa24").rglob("*.mp4")):
        if p.parent.name.upper() == "ADL":
            yield "gmdcsa", f"ADL_S{p.parent.parent.name.split()[-1]}_{p.stem}", None, str(p)


# ---------- 관절 추출 ----------
def opened(path, member):
    return ah.Clip(path, member) if path else contextlib.nullcontext(member)


def extract(item, model, device):
    """영상 하나를 처리해 저장한다. 읽을 수 없는 영상이면 False."""
    data, name, path, member = item
    with opened(path, member) as video:
        if not cv2.VideoCapture(video).read()[0]:
            return False
        result = cf.detect_video({"set": data, "path": video}, model, device)
    part = OUT / data / "part.npz"
    ca.save(part, *result)
    part.rename(OUT / data / f"{name}.npz")
    return True


def main():
    items = [*gmdcsa_items(), *indoor_items(), *ursul_items()]
    print("[daily] 영상:", dict(Counter(i[0] for i in items)), flush=True)
    if len({i[:2] for i in items}) != len(items):
        raise SystemExit("[daily] 저장 이름이 겹치는 영상이 있음")
    for data in {i[0] for i in items}:
        (OUT / data).mkdir(parents=True, exist_ok=True)
    todo = [i for i in items if not (OUT / i[0] / f"{i[1]}.npz").exists()]
    device, t0, bad = "cuda" if torch.cuda.is_available() else "cpu", time.time(), Counter()
    model = ca.load_model(ca.WEIGHTS, device)
    ef.frames_of, ef.fps_of = lambda it: ef.avi_frames(it["path"]), lambda it: cv2.VideoCapture(it["path"]).get(cv2.CAP_PROP_FPS)
    for k, item in enumerate(todo, 1):
        bad[item[0]] += not extract(item, model, device)
        if k % 50 == 0 or k == len(todo):
            spent = (time.time() - t0) / 60
            print(f"[daily] {k}/{len(todo)}  {spent:.0f}분, 남은 시간 약 {spent / k * (len(todo) - k):.0f}분", flush=True)
    print("[daily] 끝. 저장:", {d.name: len(list(d.glob("*.npz"))) for d in sorted(OUT.iterdir())}, "| 읽지 못한 영상:", dict(bad))


if __name__ == "__main__":
    main()
