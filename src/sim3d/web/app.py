import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from sim3d import paths
from sim3d.capture import Recorder, Stream, encode_jpeg

STATIC = Path(__file__).parent / "static"
PREVIEW_FPS = 15

app = FastAPI(title="3D_simul recorder")
state = {"stream": None, "recorder": None}


class Camera(BaseModel):
    url: str
    rotate: int = 0
    flip: bool = False


class Orientation(BaseModel):
    rotate: int = 0
    flip: bool = False


class Facing(BaseModel):
    front: bool


def camera_base(url):
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def is_recording():
    return bool(state["recorder"] and state["recorder"].running)


def require_stream():
    if state["stream"] is None:
        raise HTTPException(400, "카메라를 먼저 연결하세요")
    return state["stream"]


def mjpeg(stream):
    while stream.running:
        frame = stream.latest()
        if frame is not None:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encode_jpeg(frame) + b"\r\n"
        time.sleep(1 / PREVIEW_FPS)


@app.get("/")
def index():
    return FileResponse(STATIC / "recorder.html")


@app.post("/api/camera")
def connect(camera: Camera):
    if state["stream"]:
        state["stream"].close()
    state["stream"] = Stream(camera.url, camera.rotate, camera.flip)
    return {"url": camera.url}


@app.post("/api/orientation")
def orientation(o: Orientation):
    if is_recording():
        raise HTTPException(400, "녹화 중에는 방향을 바꿀 수 없어요")
    stream = require_stream()
    stream.rotate, stream.flip = o.rotate, o.flip
    return {"rotate": o.rotate, "flip": o.flip}


@app.post("/api/facing")
def facing(f: Facing):
    if is_recording():
        raise HTTPException(400, "녹화 중에는 카메라를 바꿀 수 없어요")
    base = camera_base(require_stream().url)
    try:
        urlopen(f"{base}/settings/ffc?set={'on' if f.front else 'off'}", timeout=3).read()
    except OSError as e:
        raise HTTPException(502, f"IP Webcam 카메라 전환 실패: {e}")
    return {"front": f.front}


@app.get("/stream")
def stream():
    return StreamingResponse(mjpeg(require_stream()), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/status")
def status():
    stream, rec = state["stream"], state["recorder"]
    frame = stream.latest() if stream else None
    return {
        "connected": frame is not None,
        "size": f"{frame.shape[1]}x{frame.shape[0]}" if frame is not None else "",
        "recording": is_recording(),
        "elapsed": rec.elapsed() if rec else 0.0,
    }


@app.post("/api/record/start")
def record_start():
    recorder = Recorder(require_stream())
    try:
        path = recorder.start()
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    state["recorder"] = recorder
    return {"file": path.name}


@app.post("/api/record/stop")
def record_stop():
    recorder = state["recorder"]
    if not recorder or not recorder.running:
        raise HTTPException(400, "녹화 중이 아니에요")
    return {"file": recorder.stop().name}


@app.get("/api/videos")
def videos():
    files = sorted(paths.VIDEO_DIR.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [{"name": p.name, "mb": round(p.stat().st_size / 1e6, 1)} for p in files]
