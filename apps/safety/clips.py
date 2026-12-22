"""경보 클립: 최근 5초 프레임을 보관하다가 경보가 나면 이후 5초를 더 모아,
브라우저에서 재생되는 mp4(H.264)로 저장한다. 저장은 별도 스레드. 30일 지난 클립은 지운다."""
import subprocess
import threading
import time
from collections import deque

from apps.safety.config import CLIP_DIR

PRE_SEC, POST_SEC = 5.0, 5.0
KEEP_DAYS = 30


def write_mp4(frames, path, fps):
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
           "-r", f"{fps:.3f}", "-i", "-", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264",
           "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    proc.wait()


def clean_old_clips():
    cutoff = time.time() - KEEP_DAYS * 86400
    for f in CLIP_DIR.glob("*.mp4"):
        if f.stat().st_mtime < cutoff:
            f.unlink()


class ClipRecorder:
    def __init__(self, fps):
        self.fps = fps
        self.buffer = deque(maxlen=round(PRE_SEC * fps))
        self.jobs = []

    def start(self, alarm_id):
        name = f"{alarm_id}.mp4"
        self.jobs.append({"path": CLIP_DIR / name, "frames": list(self.buffer), "left": round(POST_SEC * self.fps)})
        return name

    def add_frame(self, img):
        self.buffer.append(img)
        for job in self.jobs:
            job["frames"].append(img)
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
