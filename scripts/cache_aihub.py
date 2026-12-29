"""AI 허브 Validation 영상 2,272개에서 관절을 뽑아 저장한다 (버전 2 학습·비교용, 로컬 전용). 형식은 cache_app.py와 같다.
압축은 풀지 않고 하나씩 꺼내 읽고 지운다. 끊기면 이어서 한다. 화면에는 개수만 출력한다.
사용: python scripts/cache_aihub.py --zip <VS.zip 경로>   → runs/eval/app_cache/aihub"""
import argparse
import time

import cv2
import torch

import cache_app as ca
import cache_final as cf
import eval_aihub as ah
import eval_final as ef

OUT = ca.CACHE / "aihub"


def shuffled(names):
    """중간에 멈춰도 장소·동작이 고르게 남도록 섞은 순서 (항상 같은 순서)."""
    order = torch.randperm(len(names), generator=torch.Generator().manual_seed(0)).tolist()
    return [names[i] for i in order]


def main(zip_path):
    found, labels = ah.videos(zip_path), ah.load_labels()
    names = shuffled(sorted(n for n in labels if n in found))
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (OUT / f"{n}.npz").exists()]
    print(f"[cache] 정답 {len(labels)}개, 짝이 맞는 영상 {len(names)}개, 남은 것 {len(todo)}개", flush=True)
    device, t0 = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    model = ca.load_model(ca.WEIGHTS, device)
    ef.frames_of, ef.fps_of = lambda it: ef.avi_frames(it["path"]), lambda it: cv2.VideoCapture(it["path"]).get(cv2.CAP_PROP_FPS)
    for k, name in enumerate(todo, 1):
        with ah.Clip(zip_path, found[name]) as path:
            result = cf.detect_video({"set": "aihub", "path": path}, model, device)
        ca.save(OUT / "part.npz", *result)
        (OUT / "part.npz").rename(OUT / f"{name}.npz")       # 저장하다 끊긴 파일이 남지 않게
        if k % 20 == 0 or k == len(todo):
            spent = (time.time() - t0) / 60
            print(f"[cache] {k}/{len(todo)}  {spent:.0f}분, 남은 시간 약 {spent / k * (len(todo) - k) / 60:.1f}시간", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--zip", required=True)
    main(a.parse_args().zip)
