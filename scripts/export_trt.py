"""YOLO 관절 모델을 Jetson용 TensorRT(FP16)로 바꾼다 (RESULTS 54). Jetson에서 한 번만 실행한다.
입력 크기는 고정: 카메라 16:9를 폭 960으로 줄인 960×544.
사용: PYTHONPATH=src python scripts/export_trt.py   → yolo11s-pose.engine"""
import os

os.environ.setdefault("YOLO_AUTOINSTALL", "false")   # 변환 중에 torch·numpy를 마음대로 바꾸지 못하게

from ultralytics import YOLO  # noqa: E402

SIZE = (544, 960)   # 세로, 가로


def main():
    print("저장:", YOLO("yolo11s-pose.pt").export(format="engine", imgsz=SIZE, quantize=16, device=0))


if __name__ == "__main__":
    main()
