"""산업안전 앱 서버. S1: 입력 선택(①)·설정(③)·경보 조회 API / S2: 분석 시작·정지(②), WebSocket /ws, 확인용 /live.
실행: PYTHONPATH=src:. uvicorn apps.safety.server:app --port 8100   → 브라우저에서 http://localhost:8100/docs (8000은 다른 프로젝트가 사용)"""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, RedirectResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from apps.safety import alert, db, zones
from datetime import datetime

from apps.safety.clips import clean_old_clips
from apps.safety.config import CLIP_DIR, FP_REASONS, SETTINGS, SOURCE_KINDS, SR_MODES, ensure_dirs
from apps.safety.sources import probe, save_upload, source_label
from apps.safety.worker import Worker

LIVE_HTML = Path(__file__).with_name("live.html")
WEB_DIR = Path(__file__).with_name("web")
SEND_INTERVAL = 0.02
worker = Worker()


class Source(BaseModel):
    kind: str
    value: str


class Settings(BaseModel):
    sr_mode: str


class Zones(BaseModel):
    zones: list[list[float]]


class Ack(BaseModel):
    by: str


class Verdict(BaseModel):
    verdict: str
    reason: str | None = None
    note: str | None = None


@asynccontextmanager
async def lifespan(app):
    ensure_dirs()
    db.init_db()
    clean_old_clips()
    yield


app = FastAPI(title="3D_simul 산업안전", lifespan=lifespan)


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/metrics", include_in_schema=False)
def metrics_view():
    """Prometheus 수집 주소 (M01~M06, docs/MONITORING.md)."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/api/source")
def set_source(src: Source):
    if src.kind not in SOURCE_KINDS:
        raise HTTPException(400, f"kind는 {sorted(SOURCE_KINDS)} 중 하나")
    info = probe(src.kind, src.value, SETTINGS["sr_mode"])
    if info["ok"]:
        SETTINGS["source"] = src.model_dump()
    return info


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    try:
        return {"ok": True, "name": save_upload(file.filename, file.file)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/settings")
def get_settings():
    return SETTINGS


@app.put("/api/settings")
def put_settings(s: Settings):
    if s.sr_mode not in SR_MODES:
        raise HTTPException(400, f"sr_mode는 {sorted(SR_MODES)} 중 하나")
    SETTINGS["sr_mode"] = s.sr_mode
    return SETTINGS


@app.get("/api/zones")
def get_zones():
    """지금 고른 입력의 제외 구역 (비율 0~1)."""
    return {"zones": zones.load(source_label(SETTINGS["source"])) if SETTINGS["source"] else []}


@app.put("/api/zones")
def put_zones(z: Zones):
    if not SETTINGS["source"]:
        raise HTTPException(400, "먼저 입력을 선택하세요")
    try:
        zones.check(z.zones)
    except ValueError as e:
        raise HTTPException(400, str(e))
    zones.save(source_label(SETTINGS["source"]), z.zones)
    return z


@app.get("/api/alarms")
def alarms(level: str | None = None, source: str | None = None, verdict: str | None = None):
    return db.list_alarms(level, source, verdict)


@app.get("/api/alert")
def get_alert():
    """지금 알릴 것 하나 (라즈베리 파이 경보 화면용): urgent / fall / floor / recovered / ok / trouble / off"""
    return alert.current(worker.status)


@app.get("/api/stats")
def get_stats():
    return db.stats()


@app.post("/api/start")
def start():
    if not SETTINGS["source"]:
        raise HTTPException(400, "먼저 입력을 선택하세요 (POST /api/source)")
    return {"ok": worker.start(SETTINGS["source"]), **worker.status}


@app.post("/api/stop")
def stop():
    worker.stop()
    return {"ok": True}


@app.get("/api/status")
def status():
    return worker.status


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    sent_seq, sent_alarms = -1, len(worker.alarms)
    try:
        while True:
            for msg in worker.alarms[sent_alarms:]:
                await websocket.send_json(msg)
                sent_alarms += 1
            if worker.latest and worker.seq != sent_seq:
                sent_seq = worker.seq
                await websocket.send_json(worker.latest)
            await asyncio.sleep(SEND_INTERVAL)
    except WebSocketDisconnect:
        pass
    except asyncio.CancelledError:   # 서버 종료(Ctrl+C) 때 열린 화면 연결: 정상 종료로 처리 (긴 오류 출력 방지)
        return


@app.get("/live")
def live():
    return FileResponse(LIVE_HTML)


def now_text():
    return datetime.now().isoformat(timespec="seconds")


def existing_alarm(alarm_id):
    alarm = db.get_alarm(alarm_id)
    if alarm is None:
        raise HTTPException(404, f"경보 #{alarm_id}가 없어요")
    return alarm


def check_verdict(v):
    if v.verdict not in ("tp", "fp"):
        raise HTTPException(400, "verdict는 tp(정탐) 또는 fp(오탐)")
    if v.verdict == "fp" and v.reason not in FP_REASONS:
        raise HTTPException(400, f"오탐은 사유가 필요해요: {FP_REASONS}")
    if v.reason == "기타" and not v.note:
        raise HTTPException(400, "사유가 '기타'면 내용(note)을 적어 주세요")


@app.get("/api/reasons")
def reasons():
    return FP_REASONS


@app.post("/api/alarms/{alarm_id}/ack")
def ack(alarm_id: int, a: Ack):
    existing_alarm(alarm_id)
    db.update(alarm_id, ack_at=now_text(), ack_by=a.by)
    return db.get_alarm(alarm_id)


@app.post("/api/alarms/{alarm_id}/verdict")
def verdict(alarm_id: int, v: Verdict):
    existing_alarm(alarm_id)
    check_verdict(v)
    db.update(alarm_id, verdict=v.verdict, reason=v.reason if v.verdict == "fp" else None,
              note=v.note, verdict_at=now_text())
    return db.get_alarm(alarm_id)


@app.get("/api/alarms/{alarm_id}/clip")
def clip(alarm_id: int):
    alarm = existing_alarm(alarm_id)
    path = CLIP_DIR / (alarm["clip"] or "")
    if not alarm["clip"] or not path.is_file():
        raise HTTPException(404, "클립이 없거나 아직 녹화 중이에요 (경보 후 약 5초)")
    return FileResponse(path, media_type="video/mp4")


@app.get("/api/alarms/{alarm_id}/pose")
def pose(alarm_id: int):
    """경보 클립과 같은 프레임 순서의 3D 기록 (다시 보기용). 옛 경보는 없음."""
    path = CLIP_DIR / f"{alarm_id}.json"
    if not path.is_file():
        raise HTTPException(404, "3D 기록 없음")
    return FileResponse(path, media_type="application/json")


@app.get("/api/alarms/{alarm_id}")
def alarm(alarm_id: int):
    return existing_alarm(alarm_id)


@app.get("/")
def home():
    return RedirectResponse("/app/")


app.mount("/app", StaticFiles(directory=WEB_DIR, html=True), name="web")   # 화면 (마지막에 등록)
