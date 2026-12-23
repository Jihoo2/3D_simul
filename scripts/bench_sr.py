"""고해상도 변환(sr) 구간만 따로 재는 벤치마크 (RESULTS 28). 결과 이미지가 바뀌지 않았는지도 확인한다.
설정은 환경변수로 바꿔 한 번에 하나씩 비교: SR_CUDNN_BENCH=0/1, SR_GPU_IO=0/1 (sim3d.enhance)
사용:
  SR_CUDNN_BENCH=0 SR_GPU_IO=0 python scripts/bench_sr.py --tag before          # 기준 (예전 방식) + 결과 저장
  python scripts/bench_sr.py --tag after --ref before                             # 새 방식 + 기준과 픽셀 비교
결과 이미지: outputs/sr_bench/<tag>.npz (outputs/는 저장소에 올리지 않음)"""
import argparse
import time

import cv2
import numpy as np
import torch

from sim3d import paths
from sim3d.enhance import CUDNN_BENCH, GPU_IO, load_sr, upscale

VIDEO = paths.ROOT / "data" / "demo_src" / "lecture_4.mp4"
OUT_DIR = paths.ROOT / "outputs" / "sr_bench"
WARMUP, KEEP = 10, 10   # 처음 10프레임은 시간에서 빼고(cuDNN 방법 고르기·메모리 준비), 처음 10장 결과는 비교용으로 저장


def read_frames(n):
    cap, frames = cv2.VideoCapture(str(VIDEO)), []
    while len(frames) < n:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def run(sr, frames):
    """프레임마다 변환 시간(ms)과 처음 KEEP장 결과."""
    times, outs = [], []
    for i, f in enumerate(frames):
        t0 = time.perf_counter()
        big = upscale(sr, f)          # numpy로 돌려받으므로 GPU 작업이 끝난 시점까지 잰다
        if i >= WARMUP:
            times.append((time.perf_counter() - t0) * 1000)
        if i < KEEP:
            outs.append(big)
    return np.array(times), outs


def compare(outs, ref_tag):
    ref = np.load(OUT_DIR / f"{ref_tag}.npz")["outs"]
    diff = np.abs(np.stack(outs).astype(np.int16) - ref.astype(np.int16))
    print(f"  기준({ref_tag})과 픽셀 차이: 최대 {diff.max()}, 다른 픽셀 비율 {np.mean(diff > 0) * 100:.4f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ref", help="비교할 기준 tag (같은 이미지인지 확인)")
    ap.add_argument("--frames", type=int, default=210)
    a = ap.parse_args()
    sr = load_sr("x4v3", "cuda" if torch.cuda.is_available() else "cpu")
    times, outs = run(sr, read_frames(a.frames))
    print(f"[{a.tag}] cudnn_bench={CUDNN_BENCH} gpu_io={GPU_IO}  프레임 {len(times)}개(앞 {WARMUP}개 제외)")
    print(f"  sr 평균 {times.mean():.1f} ms   p95 {np.percentile(times, 95):.1f} ms   최대 {times.max():.1f} ms")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"{a.tag}.npz", outs=np.stack(outs))
    if a.ref:
        compare(outs, a.ref)


if __name__ == "__main__":
    main()
