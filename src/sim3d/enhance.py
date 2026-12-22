"""고해상도 변환 부품: 저해상도 프레임을 키워서 검출기에 넘긴다 (끄면 쓰지 않음)."""
import cv2
import numpy as np
import torch
from spandrel import ModelLoader

from sim3d import paths

MODELS = {"x4v3": "realesr-general-x4v3.pth"}
MODEL_DIR = paths.ROOT / "models" / "sr"
AUTO_MODEL = "x4v3"
AUTO_MAX_HEIGHT = 360   # 자동 모드: 입력 세로가 이보다 작으면 변환을 켠다


def resolve_sr(mode, height):
    """버튼 값(auto / off / 모델 이름)과 입력 세로 크기로 실제로 쓸 변환 모델을 정한다 (None = 끔)."""
    if mode in (None, "off"):
        return None
    if mode == "auto":
        return AUTO_MODEL if height < AUTO_MAX_HEIGHT else None
    return mode


def load_sr(name, device):
    desc = ModelLoader().load_from_file(str(MODEL_DIR / MODELS[name])).to(device).eval()
    half = device == "cuda" and desc.supports_half
    return (desc.half() if half else desc), half, device


def to_tensor(img, half, device):
    x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1)[None].float() / 255
    return x.to(device).half() if half else x.to(device)


def to_image(y):
    out = y[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()[:, :, ::-1]
    return (out * 255).round().astype(np.uint8)


def upscale(sr, img):
    desc, half, device = sr
    with torch.no_grad():
        return to_image(desc(to_tensor(img, half, device)))
