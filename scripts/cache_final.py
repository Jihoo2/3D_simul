"""URFD·Le2i의 검출 결과(관절·박스)를 영상마다 저장한다. 최종 시험이 끝났으므로 이제 개발용으로만 쓴다 (RESULTS 39).
규칙을 바꾸는 실험을 영상을 다시 돌리지 않고 반복하기 위한 것. 저장 형식은 cache_app.py와 같다.
사용: python scripts/cache_final.py     → runs/eval/app_cache/final_urfd, final_le2i   (끊기면 이어서 함)"""
import time

import torch

import cache_app as ca
import eval_final as ef


def cache_path(item):
    return ca.CACHE / f"final_{item['set']}" / f"{item['group']}_{item['name'].replace(' ', '_')}.npz"


def detect_video(item, model, device):
    fps, people, rows, n, sr, name = ef.fps_of(item), {}, [], 0, None, None
    pose = ca.YOLO(ca.POSE)
    for i, frame in enumerate(ef.frames_of(item)):
        if i == 0:
            name = ca.resolve_sr("auto", frame.shape[0])
            sr = ca.ea.cached_sr(name, device) if name else None
        found, rescued = ca.detect(pose, ca.upscale_frame(sr, frame, i) if sr else frame, people, i, fps, name)
        rows += [(i, pid, rescued, box, xy, conf) for pid, box, xy, conf in found]
        if rescued:
            found = [f for f in found if ca.is_falling(people[f[0]])]
        active = {f[0] for f in found}
        for pid, box, xy, conf in found:
            p = ca.get_person(people, pid, box, i, fps, active, lambda: ca.new_person(fps))
            p["box"] = box
            ca.update_person(p, xy, conf, model, fps, device, None, i)
        ca.forget_old(people, i, fps)
        n = i + 1
    return rows, fps, n


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, items, t0 = ca.load_model(ca.WEIGHTS, device), ef.urfd_items() + ef.le2i_items(), time.time()
    for k, item in enumerate(items, 1):
        path = cache_path(item)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            ca.save(path, *detect_video(item, model, device))
        if k % 10 == 0 or k == len(items):
            print(f"[cache] {k}/{len(items)}  {(time.time() - t0) / 60:.1f}분", flush=True)


if __name__ == "__main__":
    main()
