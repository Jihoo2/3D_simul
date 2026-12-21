"""검출기 재학습: COCO YOLO11s-pose에서 시작해 섞은 데이터(mix_pose)로 짧게 미세조정.
망각 방지: 실제 사진 약 65% 유지, 낮은 학습률, 백본 고정. 결과: runs/pose/{name}/weights/best.pt"""
import argparse

from ultralytics import YOLO

import demo_video as dv
from sim3d import paths

DATA = paths.DATASET_DIR / "mix_pose" / "data.yaml"
PROJECT = paths.ROOT / "runs" / "pose"
EPOCHS = 15
LR0 = 0.0005      # 기본(0.01)의 1/20: 기존 지식을 크게 흔들지 않게
FREEZE = 10       # 앞 10층(백본) 고정
IMGSZ = 640
BATCH = 16


def train(name, epochs):
    YOLO(dv.POSE).train(
        data=str(DATA), epochs=epochs, imgsz=IMGSZ, batch=BATCH,
        optimizer="AdamW", lr0=LR0, lrf=0.1, warmup_epochs=1, freeze=FREEZE,
        close_mosaic=3, workers=8, seed=0, project=str(PROJECT), name=name, exist_ok=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="det_mix1")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    a = parser.parse_args()
    train(a.name, a.epochs)
