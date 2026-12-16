import json
import sys

import cv2
import numpy as np
import torch

from sim3d import paths

COCO_BODY = list(range(5, 17))
MIN_CONF = 0.5
RANSAC_RATIO = 0.03


def load_char_joints(clip_id):
    return np.load(paths.char_joints_path(clip_id))["joints"]


def load_keypoints(clip_id):
    return torch.load(paths.vitpose_path(clip_id), map_location="cpu").numpy()[:, COCO_BODY]


def load_intrinsics(clip_id):
    K = torch.load(paths.gvhmr_result_path(clip_id), map_location="cpu")["K_fullimg"]
    return np.asarray(K).reshape(-1, 3, 3)[0].astype(np.float64)


def correspondences(joints3d, kps):
    n = min(len(joints3d), len(kps))
    keep = kps[:n, :, 2] > MIN_CONF
    return joints3d[:n][keep].astype(np.float64), kps[:n, :, :2][keep].astype(np.float64)


def solve_pose(obj, img, K, size):
    thresh = RANSAC_RATIO * float(np.hypot(*size))
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(obj, img, K, None, reprojectionError=thresh,
                                                 iterationsCount=500, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        raise RuntimeError("카메라 추정 실패: 대응점이 부족합니다.")
    idx = inliers[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(obj[idx], img[idx], K, None, rvec, tvec)
    return rvec, tvec, idx


def reprojection_error(obj, img, K, rvec, tvec):
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    return float(np.median(np.linalg.norm(proj[:, 0] - img, axis=1)))


def video_size(clip_id):
    return [int(v) for v in np.load(paths.motion_path(clip_id))["video_size"]]


def fit_camera(clip_id):
    K, size = load_intrinsics(clip_id), video_size(clip_id)
    obj, img = correspondences(load_char_joints(clip_id), load_keypoints(clip_id))
    rvec, tvec, idx = solve_pose(obj, img, K, size)
    return {
        "R": cv2.Rodrigues(rvec)[0].tolist(),
        "t": tvec[:, 0].tolist(),
        "K": K.tolist(),
        "size": size,
        "error_px": reprojection_error(obj[idx], img[idx], K, rvec, tvec),
        "inlier_ratio": len(idx) / len(obj),
    }


def save_camera(cam, clip_id):
    out = paths.camera_path(clip_id)
    out.write_text(json.dumps(cam, indent=1))
    return out


def run(clip_id):
    cam = fit_camera(clip_id)
    print(f"[camera] 재투영 오차 {cam['error_px']:.1f}px, 사용한 점 {cam['inlier_ratio']:.0%}")
    return save_camera(cam, clip_id)


if __name__ == "__main__":
    print(run(sys.argv[1]))
