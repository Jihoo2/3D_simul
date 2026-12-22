"""산업안전 앱 서버. S1: 입력 선택(①)·설정(③)·경보 조회 API.
실행: PYTHONPATH=src:. uvicorn apps.safety.server:app --port 8100   → 브라우저에서 http://localhost:8100/docs (8000은 다른 프로젝트가 사용)"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from apps.safety import db
from apps.safety.config import SETTINGS, SOURCE_KINDS, SR_MODES, ensure_dirs
from apps.safety.sources import probe, save_upload


class Source(BaseModel):
    kind: str
    value: str


class Settings(BaseModel):
    sr_mode: str


@asynccontextmanager
async def lifespan(app):
    ensure_dirs()
    db.init_db()
    yield


app = FastAPI(title="3D_simul 산업안전", lifespan=lifespan)


@app.get("/api/health")
def health():
    return {"ok": True}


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


@app.get("/api/alarms")
def alarms(level: str | None = None, source: str | None = None, verdict: str | None = None):
    return db.list_alarms(level, source, verdict)


@app.get("/api/stats")
def get_stats():
    return db.stats()
