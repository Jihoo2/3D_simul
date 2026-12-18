import json
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from sim3d import paths

COCO_BODY = list(range(5, 17))
MIN_CONF = 0.5
OUTLIER_STEPS = (0.20, 0.10, 0.05)
WORLD_UP = np.array([0.0, 0.0, 1.0])
SMPL_TO_BLENDER = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


def load_char_joints(clip_id):
    return np.load(paths.char_joints_path(clip_id))["joints"]


def load_keypoints(clip_id):
    return torch.load(paths.vitpose_path(clip_id), map_location="cpu").numpy()[:, COCO_BODY]


def load_results(clip_id):
    return torch.load(paths.gvhmr_result_path(clip_id), map_location="cpu")


def load_intrinsics(res):
    return np.asarray(res["K_fullimg"]).reshape(-1, 3, 3)[0].astype(np.float64)


def gvhmr_rotation(res):
    world = Rotation.from_rotvec(np.asarray(res["smpl_params_global"]["global_orient"]))
    cam = Rotation.from_rotvec(np.asarray(res["smpl_params_incam"]["global_orient"]))
    return (cam * world.inv()).mean().as_matrix() @ SMPL_TO_BLENDER.T


def level_rotation(R):
    forward = R[2]
    right = np.cross(forward, WORLD_UP)
    right /= np.linalg.norm(right)
    if right @ R[0] < 0:
        right = -right
    down = np.cross(forward, right)
    return np.stack([right, down, forward])


def roll_deg(R):
    return float(np.degrees(np.arcsin(np.clip(R[0] @ WORLD_UP, -1, 1))))


def correspondences(joints3d, kps):
    n = min(len(joints3d), len(kps))
    keep = kps[:n, :, 2] > MIN_CONF
    return joints3d[:n][keep].astype(np.float64), kps[:n, :, :2][keep].astype(np.float64)


def translation_rows(q, img, K):
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    du, dv = cx - img[:, 0], cy - img[:, 1]
    zeros = np.zeros(len(q))
    A = np.concatenate([np.stack([np.full(len(q), fx), zeros, du], 1),
                        np.stack([zeros, np.full(len(q), fy), dv], 1)])
    b = np.concatenate([-(fx * q[:, 0] + du * q[:, 2]), -(fy * q[:, 1] + dv * q[:, 2])])
    return A, b


def pixel_errors(q, t, img, K):
    p = (q + t) @ K.T
    return np.linalg.norm(p[:, :2] / p[:, 2:] - img, axis=1)


def solve_translation(R, obj, img, K, size):
    q = obj @ R.T
    keep = np.arange(len(obj))
    for ratio in OUTLIER_STEPS:
        A, b = translation_rows(q[keep], img[keep], K)
        t = np.linalg.lstsq(A, b, rcond=None)[0]
        keep = np.where(pixel_errors(q, t, img, K) < ratio * float(np.hypot(*size)))[0]
    A, b = translation_rows(q[keep], img[keep], K)
    return np.linalg.lstsq(A, b, rcond=None)[0], keep


def video_size(clip_id):
    return [int(v) for v in np.load(paths.motion_path(clip_id))["video_size"]]


def fit_camera(clip_id):
    res, size = load_results(clip_id), video_size(clip_id)
    K = load_intrinsics(res)
    obj, img = correspondences(load_char_joints(clip_id), load_keypoints(clip_id))
    R_gvhmr = gvhmr_rotation(res)
    R = level_rotation(R_gvhmr)
    t, idx = solve_translation(R, obj, img, K, size)
    return {
        "R": R.tolist(),
        "t": t.tolist(),
        "K": K.tolist(),
        "size": size,
        "error_px": float(np.median(pixel_errors(obj[idx] @ R.T, t, img[idx], K))),
        "inlier_ratio": len(idx) / len(obj),
        "removed_roll_deg": roll_deg(R_gvhmr),
    }


def save_camera(cam, clip_id):
    out = paths.camera_path(clip_id)
    out.write_text(json.dumps(cam, indent=1))
    return out


def run(clip_id):
    cam = fit_camera(clip_id)
    print(f"[camera] 재투영 오차 {cam['error_px']:.1f}px, 사용한 점 {cam['inlier_ratio']:.0%}, 없앤 기울기 {cam['removed_roll_deg']:.1f}°")
    return save_camera(cam, clip_id)


if __name__ == "__main__":
    print(run(sys.argv[1]))
