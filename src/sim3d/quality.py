import json

import numpy as np

from sim3d import paths

FOOT_FIX_LIMIT = 25.0
CAMERA_INLIER_MIN = 0.5


def load_json(path):
    return json.loads(path.read_text())


def jitter_cm(clip_id):
    joints = np.load(paths.motion_path(clip_id))["joints"]
    accel = np.linalg.norm(np.diff(joints, 2, axis=0), axis=2).mean(axis=1)
    return float(np.percentile(accel, 95) * 100)


def flags(row):
    out = []
    if row["foot_fix_cm"] > FOOT_FIX_LIMIT:
        out.append("발 오차 큼")
    if row["cam_inlier"] < CAMERA_INLIER_MIN:
        out.append("카메라 낮음")
    return out


def clip_quality(clip_id, kind):
    stats = load_json(paths.retarget_stats_path(clip_id))
    cam = load_json(paths.camera_path(clip_id))
    row = {
        "clip_id": clip_id,
        "kind": kind,
        "frames": stats["frames"],
        "scale_ratio": round(stats["scale_ratio"], 3),
        "foot_fix_cm": round(stats["foot_fix_cm"], 1),
        "flat_deg": round(stats["flat_deg"], 1),
        "jitter_cm": round(jitter_cm(clip_id), 2),
        "cam_inlier": round(cam["inlier_ratio"], 2),
        "cam_error_px": round(cam["error_px"], 1),
    }
    row["flags"] = "; ".join(flags(row))
    return row


def save_quality(row):
    out = paths.quality_path(row["clip_id"])
    out.write_text(json.dumps(row, ensure_ascii=False, indent=1))
    return out
