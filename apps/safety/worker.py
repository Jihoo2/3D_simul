"""백그라운드 분석: 입력을 열어 한 프레임씩 검출·추적·판단하고, 최신 화면과 경보를 내놓는다.
데모(scripts/demo_multi.py)·앱 평가(scripts/eval_app.py)와 같은 엔진·판단 함수를 쓴다."""
import threading
import time
from datetime import datetime
from functools import lru_cache

import cv2
import torch
from ultralytics import YOLO

from apps.safety import db
from apps.safety.clips import ClipRecorder
from apps.safety.config import SETTINGS
from apps.safety.sources import source_label, source_path
from apps.safety.stream import frame_message, person_info, to_send_size
from fallguard.alarm import flush_alarm
from fallguard.classify import WEIGHTS
from fallguard.draw import draw_banner, draw_label, draw_person
from fallguard.model import load_model
from fallguard.person import new_person, update_person, worst_event
from sim3d.enhance import load_sr, resolve_sr, upscale
from sim3d.lift import LIFT_WEIGHTS, lift_person, load_lifter
from sim3d.pose import KPT_CONF, POSE, tracked_people
from sim3d.track import TRACKER, forget_old, get_person
from sim3d.video_io import open_source

RECONNECT_SEC = 3.0


@lru_cache(maxsize=None)
def cached_sr(name, device):
    return load_sr(name, device)


import numpy as np
from sim3d.smooth import new_filter, one_euro
from sim3d.pose import rescue_lost, rotate_on
from sim3d.track import lost_pid
from fallguard.person import ROT_STATE, is_falling
from fallguard.classify import MIN_VISIBLE
MIN_3D = 5      # 3D 멈춤 기준: 보이는 관절이 이보다 적으면 마지막 자세 유지 (손만 보이는 경우 등)
HOLD_SEC = 0.5  # 화면 유지 시간: 검출이 잠깐 빠져도 깜빡이지 않게

class Worker:
    def __init__(self):
        self.thread, self.stop_flag = None, threading.Event()
        self.latest, self.seq, self.alarms = None, 0, []
        self.clips, self.open_alarms = None, {}
        self.status = {"running": False, "frames": 0, "error": None}

    def start(self, source):
        if self.status["running"]:
            return False
        self.stop_flag.clear()
        self.status = {"running": True, "frames": 0, "error": None, "source": source}
        self.thread = threading.Thread(target=self.run_safe, args=(source,), daemon=True)
        self.thread.start()
        return True

    def stop(self):
        self.stop_flag.set()

    def run_safe(self, source):
        try:
            self.run(source)
        except Exception as e:
            self.status["error"] = f"{type(e).__name__}: {e}"
        finally:
            self.status["running"] = False

    def publish(self, msg):
        self.latest = msg
        self.seq += 1

    def emit_alarm(self, level, p, source):
        now = datetime.now()
        aid = db.insert_alarm(now.isoformat(timespec="seconds"), source_label(source), p["label"], level)
        fall, floor = p["alarm"]["last"]["scores"]
        clip = self.clips.start(aid)
        db.update(aid, fall_score=round(fall, 2), floor_score=round(floor, 2), clip=clip)
        self.open_alarms[p["label"]] = aid
        self.alarms.append({"type": "alarm", "id": aid, "level": level, "person": p["label"],
                            "time": now.strftime("%H:%M:%S"), "fall_score": round(fall, 2),
                            "floor_score": round(floor, 2)})

    def track_floor(self, p, fps):
        aid = self.open_alarms.get(p["label"])
        if aid is None:
            return
        if p["event"] is None:
            self.open_alarms.pop(p["label"])
        elif p["run"] % max(1, round(fps)) == 0:
            db.update(aid, floor_sec=round(p["run"] / fps, 1))

    def reconnect(self, cap, source):
        self.status["error"] = "연결 끊김 — 다시 연결 중"
        cap.release()
        time.sleep(RECONNECT_SEC)
        return open_source(source_path(source["kind"], source["value"]))

    def process(self, frame, frame_no, fps, pose, model, lifter, device, people, source):
        sr_name = resolve_sr(SETTINGS["sr_mode"], frame.shape[0])
        sr = cached_sr(sr_name, device) if sr_name else None
        big = upscale(sr, frame) if sr else frame
        result = pose.track(big, imgsz=960, conf=0.25, persist=True, tracker=TRACKER, verbose=False)[0]
        k = frame.shape[1] / big.shape[1]
        found = [(pid, box * k, xy * k, conf) for pid, box, xy, conf in tracked_people(result)]
        lost = lost_pid(people, frame_no, fps) if rotate_on(sr_name) and not found else None   # 회전 재검출 (저해상도에서만)
        if lost is not None and (not ROT_STATE or is_falling(people[lost])):   # [B] 넘어지던 사람만
            found = [(q, b * k, x * k, c) for q, b, x, c in rescue_lost(pose, big, lost, people[lost]["box"] / k)]
        active = {f[0] for f in found}
        img, s = to_send_size(frame)
        infos = []
        for pid, box, xy, conf in found:
            p = get_person(people, pid, box, frame_no, fps, active, lambda: new_person(fps))
            p["box"] = box
            started = update_person(p, xy, conf, model, fps, device, None, frame_no)
            if started:
                self.emit_alarm(started, p, source)
            self.track_floor(p, fps)
            mask = conf >= KPT_CONF
            if p["shown"][-1] is not None:
                draw_person(img, box * s, xy * s, mask, p["shown"][-1])
            draw_label(img, box * s, p["label"], p)
            lifted = self.stable_3d(p, lift_person(lifter, p["buffer"], device), mask, frame_no, fps)
            p["seen"] = (xy, mask, lifted)
            info = person_info(p, box * s, xy * s, mask, lifted)
            info["live"] = p["live3d"]
            infos.append(info)
        infos += self.draw_held(img, s, people, active, frame_no, fps)
        forget_old(people, frame_no, fps)
        event = worst_event(people)
        if event:
            draw_banner(img, event)
        return img, infos, sr_name

    def stable_3d(self, p, lifted, mask, frame_no, fps):
        """화면용 3D: 관절이 충분히 보이면 One Euro로 거르고, 가려지면 마지막 자세에서 멈춘다."""
        if lifted is None or mask.sum() < MIN_3D:
            p["live3d"] = False
            return p.get("pose3d")
        p["live3d"] = True
        joints, hip_h = lifted
        f = p.setdefault("euro3d", new_filter())
        dt = max(frame_no - p.get("euro_at", frame_no - 1), 1) / fps
        p["euro_at"] = frame_no
        out = one_euro(f, np.append(joints.ravel(), hip_h), dt)
        p["pose3d"] = (out[:-1].reshape(17, 3), float(out[-1]))
        return p["pose3d"]

    def draw_held(self, img, s, people, active, frame_no, fps):
        """잠깐 안 잡힌 사람은 HOLD_SEC 동안 마지막 모습을 그린다 (화면 전용, 판단과 무관)."""
        infos = []
        for pid, p in people.items():
            if pid in active or "seen" not in p or frame_no - p["last"] > HOLD_SEC * fps:
                continue
            xy, mask, lifted = p["seen"]
            if p["shown"][-1] is not None:
                draw_person(img, p["box"] * s, xy * s, mask, p["shown"][-1])
            draw_label(img, p["box"] * s, p["label"], p)
            info = person_info(p, p["box"] * s, xy * s, mask, lifted)
            info["live"] = False   # 검출이 끊겨 마지막 모습을 유지하는 중
            infos.append(info)
        return infos

    def flush(self, people, fps, source):
        for p in people.values():
            for ev in flush_alarm(p["alarm"], p["probs"], fps):
                self.emit_alarm(ev, p, source)

    def run(self, source):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pose, model, lifter = YOLO(POSE), load_model(WEIGHTS, device), load_lifter(LIFT_WEIGHTS, device)
        cap = open_source(source_path(source["kind"], source["value"]))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        people, frame_no, rate = {}, 0, fps
        self.clips, self.open_alarms = ClipRecorder(fps), {}
        while not self.stop_flag.is_set():
            ok, frame = cap.read()
            if not ok:
                if source["kind"] == "file":
                    break
                cap = self.reconnect(cap, source)
                continue
            self.status["error"] = None
            t0 = time.time()
            img, infos, sr_name = self.process(frame, frame_no, fps, pose, model, lifter, device, people, source)
            elapsed = time.time() - t0
            rate = 0.9 * rate + 0.1 / max(elapsed, 1e-3)
            self.publish(frame_message(img, infos, rate, elapsed * 1000, sr_name))
            self.clips.add_frame(img)
            frame_no += 1
            self.status["frames"] = frame_no
            if source["kind"] == "file":
                time.sleep(max(0.0, 1 / fps - elapsed))
        self.flush(people, fps, source)
        self.clips.finish()
        cap.release()
