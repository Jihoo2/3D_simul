import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GVHMR_DIR = Path(os.getenv("GVHMR_DIR", ROOT / "third_party" / "GVHMR"))
VIDEO_DIR = ROOT / "data" / "videos"
DATASET_DIR = ROOT / "data" / "datasets"
META_DIR = ROOT / "data" / "meta"
OUTPUT_DIR = ROOT / "outputs"
BLENDER_DIR = ROOT / "blender"
BLENDER_SCRIPT_DIR = ROOT / "src" / "sim3d" / "blender"
CHARACTER_BLEND = BLENDER_DIR / "character_mpfb.blend"


def video_path(clip_id):
    return VIDEO_DIR / f"{clip_id}.mp4"


def gvhmr_result_path(clip_id):
    return GVHMR_DIR / "outputs" / "demo" / clip_id / "hmr4d_results.pt"


def clip_dir(clip_id):
    return OUTPUT_DIR / clip_id


def motion_path(clip_id):
    return clip_dir(clip_id) / "smpl_rot.npz"


def vitpose_path(clip_id):
    return GVHMR_DIR / "outputs" / "demo" / clip_id / "preprocess" / "vitpose.pt"


def character_frames_dir(clip_id):
    return clip_dir(clip_id) / "character_frames"


def compare_video_path(clip_id):
    return clip_dir(clip_id) / "compare.mp4"


def char_joints_path(clip_id):
    return clip_dir(clip_id) / "char_joints.npz"


def camera_path(clip_id):
    return clip_dir(clip_id) / "camera.json"


def retarget_stats_path(clip_id):
    return clip_dir(clip_id) / "retarget_stats.json"


def quality_path(clip_id):
    return clip_dir(clip_id) / "quality.json"


QUALITY_TABLE = META_DIR / "quality.csv"
