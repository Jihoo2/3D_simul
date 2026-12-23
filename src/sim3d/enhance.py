"""고해상도 변환 부품: 저해상도 프레임을 키워서 검출기에 넘긴다 (끄면 쓰지 않음).
속도 개선(RESULTS 28): 결과 이미지는 그대로, 계산 방법만 바꾼다. 환경변수로 끄고 비교 가능.
- SR_CUDNN_BENCH=1 (기본 끔): cuDNN이 가장 빠른 합성곱 방법을 골라 둠. sr −1 ms뿐이고 전역 설정이라 미채택
- SR_GPU_IO=1 (기본 켬, 채택): sr 33 → 20 ms, 결과 픽셀 동일. 0~255 변환·채널 순서를 GPU에서 하고 uint8만 주고받음 (CPU 실수 계산·전송량 1/4)"""
import os

import cv2
import numpy as np
import torch
from spandrel import ModelLoader

from sim3d import paths

MODELS = {"x4v3": "realesr-general-x4v3.pth"}
MODEL_DIR = paths.ROOT / "models" / "sr"
AUTO_MODEL = "x4v3"
AUTO_MAX_HEIGHT = 360   # 자동 모드: 입력 세로가 이보다 작으면 변환을 켠다
CUDNN_BENCH = os.environ.get("SR_CUDNN_BENCH", "0") == "1"   # 기본 끔: 이득 1 ms뿐, 전역이라 YOLO·GRU 결과도 바뀔 수 있음
GPU_IO = os.environ.get("SR_GPU_IO", "1") != "0"
SR_EVERY = int(os.environ.get("SR_EVERY", "1"))   # 실험(RESULTS 29): N프레임마다 변환, 사이 프레임은 같은 배율 bicubic. 1 = 매 프레임
SR_EVERY = int(os.environ.get("SR_EVERY", "1"))   # 실험(RESULTS 29): N프레임마다 변환, 사이 프레임은 같은 배율 bicubic. 1 = 매 프레임


def resolve_sr(mode, height):
    """버튼 값(auto / off / 모델 이름)과 입력 세로 크기로 실제로 쓸 변환 모델을 정한다 (None = 끔)."""
    if mode in (None, "off"):
        return None
    if mode == "auto":
        return AUTO_MODEL if height < AUTO_MAX_HEIGHT else None
    return mode


def load_sr(name, device):
    torch.backends.cudnn.benchmark = CUDNN_BENCH   # 전역 설정 (YOLO도 입력 크기가 고정이라 같이 이득)
    desc = ModelLoader().load_from_file(str(MODEL_DIR / MODELS[name])).to(device).eval()
    half = device == "cuda" and desc.supports_half
    return (desc.half() if half else desc), half, device


def to_tensor(img, half, device):
    if GPU_IO:
        return to_tensor_gpu(img, half, device)
    x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1)[None].float() / 255
    return x.to(device).half() if half else x.to(device)


def to_tensor_gpu(img, half, device):
    """uint8 그대로 GPU로 보낸 뒤 BGR→RGB·0~1 변환 (to_tensor와 같은 값)."""
    x = torch.from_numpy(np.ascontiguousarray(img)).to(device)[:, :, [2, 1, 0]].permute(2, 0, 1)[None].float() / 255
    return x.half() if half else x


def to_image(y):
    if GPU_IO:
        return to_image_gpu(y)
    out = y[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()[:, :, ::-1]
    return (out * 255).round().astype(np.uint8)


def to_image_gpu(y):
    """0~255 반올림·RGB→BGR을 GPU에서 하고 uint8만 CPU로 (to_image와 같은 값)."""
    out = (y[0].float().clamp(0, 1) * 255).round().to(torch.uint8)
    return out[[2, 1, 0]].permute(1, 2, 0).contiguous().cpu().numpy()


def upscale(sr, img):
    desc, half, device = sr
    with torch.no_grad():
        return to_image(desc(to_tensor(img, half, device)))


def cubic(sr, img):
    """변환 모델과 같은 배율로 bicubic 확대 (모델 없이, 거의 공짜)."""
    s = sr[0].scale
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


def upscale_frame(sr, img, frame_no):
    """앱·평가 공통: SR_EVERY 프레임마다 변환 모델, 나머지는 bicubic. 검출기는 항상 지금 프레임을 본다."""
    return upscale(sr, img) if frame_no % SR_EVERY == 0 else cubic(sr, img)


def cubic(sr, img):
    """변환 모델과 같은 배율로 bicubic 확대 (모델 없이, 거의 공짜)."""
    s = sr[0].scale
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)


def upscale_frame(sr, img, frame_no):
    """앱·평가 공통: SR_EVERY 프레임마다 변환 모델, 나머지는 bicubic. 검출기는 항상 지금 프레임을 본다."""
    return upscale(sr, img) if frame_no % SR_EVERY == 0 else cubic(sr, img)
