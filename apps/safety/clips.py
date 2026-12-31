"""경보 클립: 최근 5초 프레임(영상 + 사람별 3D)을 보관하다가 경보가 나면 이후 5초를 더 모아,
브라우저에서 재생되는 mp4(H.264)와 같은 프레임 순서의 3D 기록(json)으로 저장한다.
저장은 별도 스레드. 30일 지난 클립은 지운다."""
import json
import subprocess
import threading
import time
from collections import deque

from apps.safety import metrics
from apps.safety.config import CLIP_DIR

PRE_SEC, POST_SEC = 5.0, 5.0
KEEP_DAYS = 30
POSE_KEYS = ("id", "state", "kpts3d", "hip_h", "root", "live", "pred")   # 다시 보기 3D에 필요한 값만


def write_mp4(frames, path, fps):
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", f"{fps:.3f}", "-i", "-", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
           "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for f in frames:
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        ok = proc.wait() == 0
    except OSError:   # ffmpeg 없음 · 파이프 끊김
        ok = False
    metrics.count_clip(ok)


def write_pose(poses, path, fps):
    """프레임별 사람 3D 기록. frames[i]는 mp4의 i번째 프레임과 같은 순간."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"fps": fps, "pre_sec": PRE_SEC, "frames": poses}, f, ensure_ascii=False, default=float)


def pose_meta(people):
    return [{k: p[k] for k in POSE_KEYS if k in p} for p in people or []]


def clean_old_clips():
    cutoff = time.time() - KEEP_DAYS * 86400
    for pattern in ("*.mp4", "*.json"):
        for f in CLIP_DIR.glob(pattern):
            if f.stat().st_mtime < cutoff:
                f.unlink()


class ClipRecorder:
    def __init__(self, fps):
        self.fps = fps
        self.buffer = deque(maxlen=round(PRE_SEC * fps))   # (영상, 3D) 쌍
        self.jobs = []
        self.lock = threading.Lock()                       # 경보(판단 스레드)와 프레임 추가(보내기 스레드)가 겹칠 수 있음

    def start(self, alarm_id):
        name = f"{alarm_id}.mp4"
        with self.lock:
            self.jobs.append({"path": CLIP_DIR / name, "pose_path": CLIP_DIR / f"{alarm_id}.json",
                              "frames": [img for img, _ in self.buffer], "poses": [m for _, m in self.buffer],
                              "left": round(POST_SEC * self.fps)})
        return name

    def add_frame(self, img, people=None):
        meta = pose_meta(people)
        with self.lock:
            self.buffer.append((img, meta))
            for job in self.jobs:
                job["frames"].append(img)
                job["poses"].append(meta)
                job["left"] -= 1
            done = [j for j in self.jobs if j["left"] <= 0]
            self.jobs = [j for j in self.jobs if j["left"] > 0]
        for job in done:
            self.save(job)

    def finish(self):
        for job in self.jobs:
            self.save(job)
        self.jobs = []

    def save(self, job):
        if job["frames"]:
            threading.Thread(target=write_mp4, args=(job["frames"], job["path"], self.fps), daemon=True).start()
            threading.Thread(target=write_pose, args=(job["poses"], job["pose_path"], self.fps), daemon=True).start()
