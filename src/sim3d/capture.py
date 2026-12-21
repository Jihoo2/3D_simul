import threading
import time
from datetime import datetime

import cv2

from sim3d import paths

FPS = 30
PREVIEW_WIDTH = 960
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


class Stream:
    def __init__(self, url, rotate=0, flip=False):
        self.url = url
        self.rotate = rotate
        self.flip = flip
        self.frame = None
        self.running = True
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        cap = None
        while self.running:
            if cap is None:
                cap = cv2.VideoCapture(self.url)
            ok, frame = cap.read()
            if ok:
                self.frame = self.orient(frame)
            else:
                cap.release()
                cap = None
                time.sleep(1)
        if cap is not None:
            cap.release()

    def orient(self, frame):
        if self.rotate in ROTATIONS:
            frame = cv2.rotate(frame, ROTATIONS[self.rotate])
        return cv2.flip(frame, 1) if self.flip else frame

    def latest(self):
        return self.frame

    def close(self):
        self.running = False


class Recorder:
    def __init__(self, stream):
        self.stream = stream
        self.running = False

    def start(self):
        frame = self.stream.latest()
        if frame is None:
            raise RuntimeError("아직 영상이 들어오지 않았어요")
        self.path = output_path()
        self.writer = open_writer(self.path, frame)
        self.t0 = time.time()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return self.path

    def _loop(self):
        next_tick = time.time()
        while self.running:
            if time.time() >= next_tick:
                self.writer.write(self.stream.latest())
                next_tick += 1 / FPS
            else:
                time.sleep(0.002)

    def elapsed(self):
        return time.time() - self.t0 if self.running else 0.0

    def stop(self):
        self.running = False
        self.thread.join()
        self.writer.release()
        return self.path


def output_path():
    paths.VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    return paths.VIDEO_DIR / f"rec_{datetime.now():%Y%m%d_%H%M%S}.mp4"


def open_writer(path, frame):
    h, w = frame.shape[:2]
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))


def encode_jpeg(frame):
    scale = PREVIEW_WIDTH / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
