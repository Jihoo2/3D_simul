import json

import numpy as np
import torch

from sim3d import paths

LIMB_JUMP_LIMIT = 20.0
BODY_VISIBLE_MIN = 0.90
LEG_VISIBLE_MIN = 0.80
MIN_CONF = 0.5
BODY_KP = list(range(5, 17))
LEG_KP = list(range(11, 17))
LIMB_JOINTS = [4, 5, 8, 9, 10, 11]


def load_json(path):
    return json.loads(path.read_text())


def jitter_cm(clip_id):
    joints = np.load(paths.motion_path(clip_id))["joints"]
    accel = np.linalg.norm(np.diff(joints, 2, axis=0), axis=2).mean(axis=1)
    return float(np.percentile(accel, 95) * 100)


def limb_jump_cm(clip_id):
    joints = np.load(paths.char_joints_path(clip_id))["joints"][:, LIMB_JOINTS]
    return float(np.linalg.norm(np.diff(joints, 2, axis=0), axis=2).max() * 100)


def visible_ratio(clip_id, kp_ids, need):
    kp = torch.load(paths.vitpose_path(clip_id), map_location="cpu").numpy()[:, kp_ids]
    return float(((kp[:, :, 2] > MIN_CONF).sum(axis=1) >= need).mean())


def flags(row):
    out = []
    if row["limb_jump_cm"] > LIMB_JUMP_LIMIT:
        out.append("팔다리 튐")
    if row["body_visible"] < BODY_VISIBLE_MIN:
        out.append("몸 안 보임")
    if row["leg_visible"] < LEG_VISIBLE_MIN:
        out.append("다리 가려짐")
    return out


def clip_quality(clip_id, kind):
    stats = load_json(paths.retarget_stats_path(clip_id))
    cam = load_json(paths.camera_path(clip_id))
    row = {
        "clip_id": clip_id,
        "kind": kind,
        "frames": stats["frames"],
        "limb_jump_cm": round(limb_jump_cm(clip_id), 1),
        "body_visible": round(visible_ratio(clip_id, BODY_KP, 8), 2),
        "leg_visible": round(visible_ratio(clip_id, LEG_KP, 4), 2),
        "foot_fix_cm": round(stats["foot_fix_cm"], 1),
        "flat_deg": round(stats["flat_deg"], 1),
        "jitter_cm": round(jitter_cm(clip_id), 2),
        "cam_inlier": round(cam["inlier_ratio"], 2),
    }
    row["flags"] = "; ".join(flags(row))
    row["usable"] = not row["flags"]
    return row


def save_quality(row):
    out = paths.quality_path(row["clip_id"])
    out.write_text(json.dumps(row, ensure_ascii=False, indent=1))
    return out
