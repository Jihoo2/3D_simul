"""검출기 재학습용 섞은 데이터셋: COCO 사람 관절(일부) + 합성(넘어짐·누움 위주) + 저해상도 열화 사본.
COCO 일부 다운로드(fetch_coco_subset.py)가 끝난 뒤 실행. 결과: data/datasets/mix_pose/data.yaml"""
import json
import random
import shutil

import cv2

from build_yolo import clip_of, view_dirs
from sim3d import paths

SYNTH = paths.DATASET_DIR / "synth_fall"
COCO = paths.DATASET_DIR / "coco-pose"
OUT = paths.DATASET_DIR / "mix_pose"
NORMAL_KEEP = 0.15         # 합성 normal은 15%만 (넘어짐·누움 위주)
SYNTH_DEGRADE_FRAC = 0.5   # 합성 중 열화 사본을 만들 비율
COCO_DEGRADE = 5000        # 열화 사본을 만들 COCO 이미지 수
DEGRADE_H = (200, 300)     # 열화 세로 크기 범위(px)
JPEG_Q = (40, 80)
SEED = 0
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def synth_states():
    states = {}
    for view_dir in view_dirs():
        stem = f"{clip_of(view_dir)}_{view_dir.name}"
        for label in json.loads((view_dir / "labels.json").read_text())["labels"]:
            states[f"{stem}_{label['frame']:05d}"] = label["state"]
    return states


def pick_synth(rng):
    states = synth_states()
    imgs = sorted((SYNTH / "images" / "train").glob("*.png"))
    return [p for p in imgs if states.get(p.stem, 0) != 0 or rng.random() < NORMAL_KEEP]


def synth_label(img):
    return SYNTH / "labels" / "train" / f"{img.stem}.txt"


def coco_label(img):
    return COCO / "labels" / "train2017" / f"{img.stem}.txt"


def coco_train():
    lines = (COCO / "train_sub.txt").read_text().split()
    imgs = [(COCO / ln).resolve() for ln in lines]
    return [p for p in imgs if coco_label(p).exists()]


def degrade(img, rng):
    h, w = img.shape[:2]
    small_h = rng.randint(*DEGRADE_H)
    small = cv2.resize(img, (max(1, round(w * small_h / h)), small_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(*JPEG_Q)])
    return cv2.resize(cv2.imdecode(buf, cv2.IMREAD_COLOR), (w, h), interpolation=cv2.INTER_LINEAR)


def write_degraded(img_path, label_path, name, rng):
    dst = OUT / "images" / "train" / f"{name}.jpg"
    cv2.imwrite(str(dst), degrade(cv2.imread(str(img_path)), rng), [cv2.IMWRITE_JPEG_QUALITY, 95])
    shutil.copy(label_path, OUT / "labels" / "train" / f"{name}.txt")
    return dst


def reset_out():
    shutil.rmtree(OUT, ignore_errors=True)
    for sub in ("images", "labels"):
        (OUT / sub / "train").mkdir(parents=True)


def write_list(name, items):
    (OUT / name).write_text("\n".join(str(p) for p in items) + "\n")


def write_yaml():
    lists = [COCO / "train_sub.txt", OUT / "synth.txt", OUT / "degraded.txt"]
    (OUT / "data.yaml").write_text(
        f"train: [{', '.join(str(p) for p in lists)}]\n"
        f"val: {COCO / 'val_sub.txt'}\n"
        f"kpt_shape: [17, 3]\nflip_idx: {FLIP_IDX}\nnames:\n  0: person\n")


def main():
    rng = random.Random(SEED)
    reset_out()
    synth = pick_synth(rng)
    coco = coco_train()
    picked = rng.sample(synth, int(len(synth) * SYNTH_DEGRADE_FRAC))
    degraded = [write_degraded(p, synth_label(p), f"d_{p.stem}", rng) for p in picked]
    degraded += [write_degraded(p, coco_label(p), f"dc_{p.stem}", rng) for p in rng.sample(coco, COCO_DEGRADE)]
    write_list("synth.txt", synth)
    write_list("degraded.txt", degraded)
    write_yaml()
    extra = len(synth) + len(picked)
    print(f"[mix] COCO {len(coco)}(+열화 {COCO_DEGRADE}) / 합성 {len(synth)}(+열화 {len(picked)}) "
          f"→ 합성 비율 {extra / (extra + len(coco) + COCO_DEGRADE) * 100:.0f}%  → {OUT}/data.yaml")


if __name__ == "__main__":
    main()
