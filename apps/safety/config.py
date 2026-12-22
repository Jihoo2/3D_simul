"""산업안전 앱 설정·경로. 실행 중 바뀌는 설정은 SETTINGS 한 곳에만 둔다."""
from sim3d import paths

DATA_DIR = paths.ROOT / "data" / "app"
DB_PATH = DATA_DIR / "alarms.db"
UPLOAD_DIR = DATA_DIR / "uploads"
CLIP_DIR = DATA_DIR / "clips"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
SOURCE_KINDS = {"webcam", "ip", "file"}
SR_MODES = {"auto", "x4v3", "off"}
SETTINGS = {"sr_mode": "auto", "source": None}


def ensure_dirs():
    for d in (DATA_DIR, UPLOAD_DIR, CLIP_DIR):
        d.mkdir(parents=True, exist_ok=True)
FP_REASONS = ["작업 자세", "물건 줍기", "앉기·눕기", "운동", "기타"]   # 오탐 사유 선택지 (결정 7)
