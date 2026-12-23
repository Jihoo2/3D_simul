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
from collections import deque
from sim3d.gapfill import K as GAP_K, continue_gap, motion_db, start_gap
from fallguard.classify import MIN_VISIBLE
MIN_3D = 5      # 3D 멈춤 기준: 보이는 관절이 이보다 적으면 마지막 자세 유지 (손만 보이는 경우 등)
ROOT_BODY = [5, 6, 11, 12, 13, 14, 15, 16]   # 거리 계산에 쓸 관절: 어깨·골반·무릎·발목 (팔·얼굴 제외)
ROOT_CUTOFF, ROOT_BETA = 0.5, 0.5          # 위치 전용 One Euro: 관절보다 부드럽게
CAM_HEIGHT, CAM_PITCH = 2.5, 25.0   # [화면 전용] 카메라 높이(m)·내려다보는 각도(도) 가정 — 발 위치 → 바닥 좌표
CAM_HFOV = 60.0   # [화면 전용] 카메라 가로 화각 가정(도) — 사람 위치(거리) 계산용
GAP_SEC = 3.0   # [화면 전용] 넘어지던 사람이 끊기면 합성데이터 움직임으로 3D를 이어 가는 최대 시간 (RESULTS 23)
HOLD_SEC = 0.5  # 화면 유지 시간: 검출이 잠깐 빠져도 깜빡이지 않게


LOW_HIP = 0.6        # [화면 전용] 골반이 이보다 낮을 때만 '실제로 넘어짐/누움'으로 보고 위치 고정
LYING_CUTOFF, LYING_BETA = 0.3, 0.3   # [화면 전용] 누운 동안 3D 필터: 강하게 (거의 안 움직이니까)
RECENT_FRAMES = 30   # [화면 전용] "최근" = 마지막 30프레임(약 1초)

GROUND_GAP = 0.08   # 가장 낮은 관절(발목 등)이 바닥 위에 있는 높이 (m)


def grounded(pose):
    """[화면 전용] 가장 낮은 관절이 바닥에 닿도록 골반 높이를 낮춘다 (올리지는 않음).
    웅크린 자세에서 변환기 골반 높이가 커서 몸이 공중에 뜨는 것을 막는다."""
    if pose is None:
        return None
    joints, hip_h = pose
    return joints, min(hip_h, float(-joints[:, 1].min()) + GROUND_GAP)


def falling_recently(p):
    """[화면 전용] 최근 1초 화면 상태에 FALLING/DOWN이 있었는지 — 넘어지는 도중 판단 보류(WAIT)가 잠깐 끼어도 이어 가려고."""
    return any(s not in (None, 0) for s in list(p["shown"])[-RECENT_FRAMES:])


def torso_dir(joints):
    """골반 중점 → 어깨 중점 방향의 수평 성분 (x, z)."""
    v = (joints[5] + joints[6]) / 2 - (joints[11] + joints[12]) / 2
    return np.array([v[0], v[2]])


def flipped(prev, new):
    """[화면 전용] 몸통 수평 방향이 직전과 90°넘게 바뀌었으면 True (누운 자세의 앞뒤 착시)."""
    a, b = torso_dir(prev), torso_dir(new)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return na > 0.1 and nb > 0.1 and a @ b / (na * nb) < 0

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
        img, s = to_send_size(big)    # 변환이 켜지면 고해상도 영상을 화면에 (박스·뼈대도 그 위에)
        s = s / k                      # 원본 좌표 → 화면 좌표 (k = 원본 폭 ÷ 변환 폭)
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
            info["pred"] = p.get("pred3d", False)
            info["root"] = self.root_position(p, xy, mask, lifted, frame.shape[1], frame_no, fps, frame.shape[0])
            infos.append(info)
        infos += self.draw_held(img, s, people, active, frame_no, fps)
        forget_old(people, frame_no, fps)
        event = worst_event(people)
        if event:
            draw_banner(img, event)
        return img, infos, sr_name

    def stable_3d(self, p, lifted, mask, frame_no, fps):
        """화면용 3D: 관절이 충분히 보이면 One Euro로 거르고, 가려지면 마지막 자세에서 멈춘다."""
        if lifted is None or mask.sum() < MIN_3D or self.upside_down(p, lifted):
            p["live3d"] = False
            pred = self.gap_pose(p, (frame_no - p.get("good_at", frame_no)) / fps)
            p["pred3d"] = pred is not None
            return grounded(pred or p.get("pose3d"))
        p["live3d"], p["pred3d"], p["gap_match"], p["good_at"] = True, False, None, frame_no
        joints, hip_h = lifted
        lying = hip_h < LOW_HIP and falling_recently(p)
        if lying and p.get("pose3d") is not None and flipped(p["pose3d"][0], joints):
            return grounded(p["pose3d"])                     # 누운 채 몸 방향이 갑자기 뒤집히면 이 프레임은 무시
        f = p.setdefault("euro3d", new_filter())
        dt = max(frame_no - p.get("euro_at", frame_no - 1), 1) / fps
        p["euro_at"] = frame_no
        params = (LYING_CUTOFF, LYING_BETA) if lying else ()
        out = one_euro(f, np.append(joints.ravel(), hip_h), dt, *params)
        p["pose3d"] = grounded((out[:-1].reshape(17, 3), float(out[-1])))   # 어디서 읽어도 바닥에 닿은 값
        p.setdefault("hist3d", deque(maxlen=GAP_K)).append(p["pose3d"])
        return grounded(p["pose3d"])

    def upside_down(self, p, lifted):
        """[화면 전용] 넘어지는 중인데 2D에서 머리가 골반보다 아래(높은 카메라 + 카메라 쪽으로 눕기)이고,
        변환기는 골반이 높다(서 있음·쪼그림)고 본 경우 → 변환기 결과를 믿지 않는다."""
        xy, mask = p.get("xy2d"), p.get("mask2d")
        if xy is None or lifted[1] < LOW_HIP or not falling_recently(p):
            return False
        head = [k for k in range(5) if mask[k]]
        if not head or not (mask[11] and mask[12]):
            return False
        return xy[head, 1].mean() > xy[[11, 12], 1].mean()

    def gap_pose(self, p, elapsed):
        """[화면 전용] 넘어지던 사람이 끊긴 동안의 3D: 직전 흐름과 비슷한 합성 장면의 움직임을 이어 붙인다."""
        hist = p.get("hist3d")
        if not hist or elapsed > GAP_SEC or not falling_recently(p):
            return None
        if p.get("gap_match") is None:
            p["gap_match"] = start_gap(hist, only="fall")
        return None if p["gap_match"] is None else continue_gap(p["gap_match"], hist, elapsed, "fall")

    def floor_point(self, u, v, width, height, plane_h=0.0):
        """화면 점 (u, v)가 바닥(높이 0)의 어디인지 [좌우 X, 앞쪽 거리 Z] (m). 카메라 높이·각도 가정. 바닥 위가 아니면 None."""
        focal = width / (2 * np.tan(np.radians(CAM_HFOV) / 2))
        dx, dy, th = (u - width / 2) / focal, (v - height / 2) / focal, np.radians(CAM_PITCH)
        down = dy * np.cos(th) + np.sin(th)          # 시선이 아래로 향하는 정도
        if down <= 0.02:
            return None
        t = (CAM_HEIGHT - plane_h) / down          # plane_h 높이의 수평면과 만나는 점
        return np.array([t * dx, t * (np.cos(th) - dy * np.sin(th))])

    def root_position(self, p, xy, mask, lifted, width, frame_no, fps, height=None):
        """[화면 전용] 사람의 바닥 위 위치 [좌우 X, 거리 Z] (m).
        골반이 보이면 골반 시선 ∩ 골반 높이 평면 (발이 가구에 가려도 안정), 아니면 발이 바닥에 닿는 점.
        실제로 넘어지거나 누운 동안(골반 낮음 + 최근 넘어짐)은 고정."""
        p["xy2d"], p["mask2d"] = np.array(xy), np.array(mask)   # upside_down 판단용 (화면 전용)
        if lifted is None or height is None or (lifted[1] < LOW_HIP and falling_recently(p)):
            return p.get("root")
        feet = [k for k in (15, 16) if mask[k]]
        if mask[11] and mask[12]:
            u, v = xy[[11, 12]].mean(0)
            point = self.floor_point(u, v, width, height, lifted[1])
        elif feet:
            point = self.floor_point(xy[feet, 0].mean(), xy[feet, 1].max(), width, height)
        else:
            point = None
        if point is None:
            return p.get("root")
        f = p.setdefault("euro_root", new_filter())
        dt = max(frame_no - p.get("root_at", frame_no - 1), 1) / fps
        p["root_at"] = frame_no
        out = one_euro(f, point, dt, ROOT_CUTOFF, ROOT_BETA)
        p["root"] = [round(float(out[0]), 3), round(float(np.clip(out[1], 0.5, 20.0)), 3)]
        return p["root"]

    def draw_held(self, img, s, people, active, frame_no, fps):
        """잠깐 안 잡힌 사람: HOLD_SEC 동안 마지막 2D를 그리고, 넘어지던 사람이면 GAP_SEC까지 3D를 예측으로 이어 간다 (화면 전용)."""
        infos = []
        for pid, p in people.items():
            gap = frame_no - p["last"]
            if pid in active or "seen" not in p or gap > max(HOLD_SEC, GAP_SEC) * fps:
                continue
            xy, mask, lifted = p["seen"]
            pred = self.gap_pose(p, (frame_no - p.get("good_at", p["last"])) / fps)
            if gap > HOLD_SEC * fps and pred is None:
                continue
            if gap <= HOLD_SEC * fps:
                if p["shown"][-1] is not None:
                    draw_person(img, p["box"] * s, xy * s, mask, p["shown"][-1])
                draw_label(img, p["box"] * s, p["label"], p)
            info = person_info(p, p["box"] * s, xy * s, mask, pred or lifted)
            info["live"], info["pred"] = False, pred is not None
            info["root"] = p.get("root")
            infos.append(info)
        return infos

    def flush(self, people, fps, source):
        for p in people.values():
            for ev in flush_alarm(p["alarm"], p["probs"], fps):
                self.emit_alarm(ev, p, source)

    def run(self, source):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pose, model, lifter = YOLO(POSE), load_model(WEIGHTS, device), load_lifter(LIFT_WEIGHTS, device)
        motion_db("fall")   # 끊김 채우기용 합성 장면 미리 준비 (약 1초)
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
