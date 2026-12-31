"""백그라운드 분석: 입력을 열어 한 프레임씩 검출·추적·판단하고, 최신 화면과 경보를 내놓는다.
데모(scripts/demo_multi.py)·앱 평가(scripts/eval_app.py)와 같은 엔진·판단 함수를 쓴다."""
import os
import threading
import time
from datetime import datetime
from functools import lru_cache

import cv2
import torch
from ultralytics import YOLO

from apps.safety import db, metrics, zones
from apps.safety.clips import ClipRecorder
from apps.safety.config import DATA_DIR, SETTINGS
from apps.safety.floor_watch import FloorWatch
from apps.safety.pipeline import ahead
from apps.safety.sources import source_label, source_path
from apps.safety.stream import entering_cut, frame_message, person_info, shrink, to_send_size
from fallguard.alarm import flush_alarm
from fallguard.classify import WEIGHTS
from fallguard.draw import draw_banner, draw_label, draw_person
from fallguard.model import load_model
from fallguard.person import new_person, update_person, worst_event
from sim3d.camera_auto import AutoCamera
from sim3d.enhance import load_sr, resolve_sr, upscale_frame
from sim3d.lift import LIFT_WEIGHTS, lift_person, load_lifter
from sim3d.pose import KPT_CONF, POSE, tracked_people
from sim3d.track import TRACKER, forget_old, get_person
from sim3d.video_io import open_source, real_fps

RECONNECT_SEC = 3.0
FPS_RANGE = (5.0, 60.0)   # 카메라 속도로 믿을 범위
SLOW, SLOW_SEC = 0.8, 5.0   # 실제 속도가 시작할 때의 80% 아래로 SLOW_SEC 동안 떨어지면 화면에 알린다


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
CAM_AUTO = os.environ.get("CAM_AUTO", "1") != "0"   # [화면 전용] 걷는 사람으로 카메라 자세 자동 계산 (0 = 가정값 2.5m·25도·60도, RESULTS 36)
GAP_SEC = 3.0   # [화면 전용] 넘어지던 사람이 끊기면 합성데이터 움직임으로 3D를 이어 가는 최대 시간 (RESULTS 23)
HOLD_SEC = 0.5  # 화면 유지 시간: 검출이 잠깐 빠져도 깜빡이지 않게


LOW_HIP = 0.6        # [화면 전용] 골반이 이보다 낮을 때만 '실제로 넘어짐/누움'으로 보고 위치 고정
LYING_CUTOFF, LYING_BETA = 0.3, 0.3   # [화면 전용] 누운 동안 3D 필터: 강하게 (거의 안 움직이니까)
RECENT_FRAMES = 30   # [화면 전용] "최근" = 마지막 30프레임(약 1초)

LOCK_ON = os.environ.get("FOOT_LOCK", "1") != "0"   # 딛는 발 고정 (화면 전용)
LOCK_SWITCH, LOCK_MAX, LOCK_FADE = 0.6, 0.5, 0.85
LOCK_KEEP = float(os.environ.get("LOCK_KEEP", "1.0"))     # 발을 바꿀 때 남기는 보정량 비율 (1 = 점프 없음)
LOCK_DECAY = float(os.environ.get("LOCK_DECAY", "0.995"))  # 매 프레임 보정량을 이만큼만 남김 (실제 위치로 서서히)
DELAY_SEC = float(os.environ.get("DELAY", "0.7"))   # [화면 전용] 화면을 이만큼 늦게 보내고 끊긴 3D를 앞뒤 실제 자세로 채움 (0 = 끔)
SMOOTH_K, SMOOTH_SIGMA = 3, 1.5                     # 앞뒤로 보는 프레임 수 / 가우시안 폭 (프레임)
FILL_ALPHA = 0.9                                    # 채운 프레임 캐릭터 불투명도
RECOVER, BLEND = (1, 0) if DELAY_SEC > 0 else (3, 5)   # 지연 없을 때만: 예측 → 관측 복귀 조건 / 섞어 넘어가는 프레임
GROUND_GAP = 0.08   # 가장 낮은 관절(발목 등)이 바닥 위에 있는 높이 (m)


def blend_info(a, b, w, cur):
    """[화면 전용] 끊긴 구간 채우기: 앞 실제 자세 a와 뒤 실제 자세 b를 w(0~1) 비율로 잇는다."""
    out = dict(cur if cur is not None else b)
    out["kpts3d"] = [[round(x * (1 - w) + y * w, 3) for x, y in zip(ja, jb)] for ja, jb in zip(a["kpts3d"], b["kpts3d"])]
    out["hip_h"] = round(a["hip_h"] * (1 - w) + b["hip_h"] * w, 3)
    if a.get("root") and b.get("root"):
        out["root"] = [round(x * (1 - w) + y * w, 3) for x, y in zip(a["root"], b["root"])]
    out["live"], out["pred"] = FILL_ALPHA, False
    return out


def view_p(p, mask):
    """[화면 전용] 그리기용 사람 정보: 등장 직후 하체가 안 보이면 상태를 WAIT(None)로 바꾼 복사본 (원래 p는 그대로)."""
    return {**p, "shown": [None]} if entering_cut(p, mask) else p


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

TURN_ON = os.environ.get("TURN_FIX", "1") != "0"   # [화면 전용] 서 있는 사람의 몸 방향을 자세와 따로 다듬기 (RESULTS 38)
TURN_SEC, TURN_SPEED = 0.5, 360.0                 # 앞뒤로 보는 시간(초) / 몸이 도는 최대 속도(도/초)


def body_yaw(joints):
    """몸이 향한 방향(도): 오른쪽 → 왼쪽 골반·어깨의 수평 방향."""
    v = joints[11] - joints[12] + joints[5] - joints[6]
    return float(np.degrees(np.arctan2(v[2], v[0])))


def turn(joints, deg):
    """골반(원점)을 지나는 세로 축으로 deg만큼 돌린다."""
    c, s, out = np.cos(np.radians(deg)), np.sin(np.radians(deg)), np.array(joints, float)
    x, z = out[..., 0].copy(), out[..., 2].copy()
    out[..., 0], out[..., 2] = x * c - z * s, x * s + z * c
    return out


def angle_diff(a, b):
    """a - b를 -180~180도로."""
    return (a - b + 180) % 360 - 180


def mean_yaw(yaws, offsets, sigma):
    """가까운 프레임일수록 크게 쳐서 몸 방향의 평균을 낸다 (몇 프레임만 뒤집힌 것은 묻힌다)."""
    r, w = np.radians(yaws), np.exp(-0.5 * (np.asarray(offsets) / sigma) ** 2)
    return float(np.degrees(np.arctan2((w * np.sin(r)).sum(), (w * np.cos(r)).sum())))


class Worker:
    def __init__(self):
        self.thread, self.stop_flag = None, threading.Event()
        self.latest, self.seq, self.alarms = None, 0, []
        self.clips, self.open_alarms = None, {}
        self.pose_lock = threading.Lock()   # 검출기는 한 번에 한 곳에서만 쓴다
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
            metrics.count_error()
        finally:
            self.status["running"] = False
            metrics.set_running(False)
            metrics.set_fps(0)

    def publish(self, msg):
        self.latest = msg
        self.seq += 1

    def emit_alarm(self, level, p, source, watched=False):
        now = datetime.now()
        aid = db.insert_alarm(now.isoformat(timespec="seconds"), source_label(source), p["label"], level)
        fall, floor = p["alarm"]["last"]["scores"] if p["alarm"]["last"] else (0.0, 0.0)   # 긴급은 GRU 판정 없이도 울림
        clip = self.clips.start(aid)
        db.update(aid, fall_score=round(fall, 2), floor_score=round(floor, 2), clip=clip)
        p.setdefault("alarm_ids", []).append(aid)
        if watched:                                  # 못 일어남(floor_watch)에서 온 경보: 지속 시간은 watch_floor가 적음
            p["urgent_id"] = aid
        else:
            self.open_alarms[p["label"]] = aid
        metrics.count_alarm(level)
        self.alarms.append({"type": "alarm", "id": aid, "level": level, "person": p["label"],
                            "time": now.strftime("%H:%M:%S"), "fall_score": round(fall, 2),
                            "floor_score": round(floor, 2)})

    def watch_floor(self, people, seen, frame_no, fps, source):
        """못 일어나는 사람: 10초면 긴급(누운 근거 있음) 또는 확인 필요, 일어나면 회복 시각을 기록한다. 카메라는 실제 시간, 파일은 영상 시간으로 잰다."""
        now = frame_no / fps if source["kind"] == "file" else time.monotonic()
        for ev, p in self.watch.step(people, seen, now):
            if ev == "up":
                self.mark_recovered(p)
            else:
                self.emit_alarm("urgent" if ev == "urgent" else "floor", p, source, watched=True)
        if frame_no % max(1, round(fps)) == 0:
            for p in [*people.values(), *self.watch.lost]:
                if p.get("urgent_id"):
                    db.update(p["urgent_id"], floor_sec=round(p["down"]["low"], 1))

    def mark_recovered(self, p):
        for aid in p.get("alarm_ids", []):
            db.update(aid, recovered_at=datetime.now().isoformat(timespec="seconds"))
        if p.get("alarm_ids"):
            self.alarms.append({"type": "recovered", "ids": p["alarm_ids"], "person": p["label"]})
        p["alarm_ids"], p["urgent_id"] = [], None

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
        metrics.set_source_up(False)
        metrics.count_reconnect()
        cap.release()
        time.sleep(RECONNECT_SEC)
        return open_source(source_path(source["kind"], source["value"]))

    def read_frames(self, cap, source):
        """[1단계] 영상 읽기 + 화면·검출용 크기로 줄이기. (원본, 줄인 것, 걸린 시간)을 낸다. 카메라가 끊기면 다시 연결한다."""
        marks = deque()                                 # 최근 SLOW_SEC 동안 프레임이 들어온 시각
        try:
            while not self.stop_flag.is_set():
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if ok:
                    self.status["error"] = self.slow_message(marks, t0) if source["kind"] != "file" else None
                    metrics.set_source_up(True)
                    small = shrink(frame)
                    yield frame, small, time.perf_counter() - t0
                elif source["kind"] == "file":
                    return
                else:
                    marks.clear()
                    cap = self.reconnect(cap, source)
        finally:
            cap.release()

    def slow_message(self, marks, now):
        """1초 창의 시간이 어긋날 만큼 느려졌으면 알림 문구를 준다 (어두워져 카메라가 느려졌거나 사람이 많아 처리가 밀릴 때)."""
        marks.append(now)
        while now - marks[0] > SLOW_SEC:
            marks.popleft()
        span = now - marks[0]
        if span < SLOW_SEC * 0.9:
            return None
        rate = (len(marks) - 1) / span
        return f"속도 저하: {self.fps:.0f} → {rate:.0f}fps (판단이 부정확할 수 있어요)" if rate < SLOW * self.fps else None

    def source_fps(self, cap, source):
        """파일은 적힌 값, 카메라는 직접 잰 값 (판단이 1초 동안의 움직임을 보므로 실제 속도와 맞아야 함)."""
        said = cap.get(cv2.CAP_PROP_FPS) or 30
        real = real_fps(cap) if source["kind"] != "file" else None
        return min(max(real, FPS_RANGE[0]), FPS_RANGE[1]) if real else said

    def detect(self, frame, small, frame_no, pose, device):
        """고해상도 변환(켜졌을 때) + 관절 검출·추적. 좌표는 원본 프레임 기준."""
        t0 = time.perf_counter()
        sr_name = resolve_sr(SETTINGS["sr_mode"], frame.shape[0])
        sr = cached_sr(sr_name, device) if sr_name else None
        big = upscale_frame(sr, frame, frame_no) if sr else small
        t1 = time.perf_counter()
        with self.pose_lock:
            result = pose.track(big, imgsz=960, conf=0.25, persist=True, tracker=TRACKER, verbose=False)[0]
        k = frame.shape[1] / big.shape[1]
        found = [(pid, box * k, xy * k, conf) for pid, box, xy, conf in tracked_people(result.cpu())]   # GPU에서 한 번에 가져옴
        found = zones.outside(found, self.label, frame.shape[1], frame.shape[0])
        return {"frame": frame, "no": frame_no, "big": big, "sr_name": sr_name, "found": found,
                "sr": t1 - t0, "pose": time.perf_counter() - t1}

    def detect_all(self, frames, pose, device):
        """[2단계] 프레임마다 관절 검출."""
        for frame_no, (frame, small, read) in enumerate(frames):
            yield {**self.detect(frame, small, frame_no, pose, device), "read": read}

    def rescue(self, shot, people, fps, pose):
        """회전 재검출 (저해상도에서만): 넘어지던 사람을 놓쳤으면 영상을 돌려 다시 찾는다."""
        lost = lost_pid(people, shot["no"], fps) if rotate_on(shot["sr_name"]) and not shot["found"] else None
        if lost is None or (ROT_STATE and not is_falling(people[lost])):   # [B] 넘어지던 사람만
            return shot["found"]
        k = shot["frame"].shape[1] / shot["big"].shape[1]
        with self.pose_lock:
            return [(q, b * k, x * k, c) for q, b, x, c in rescue_lost(pose, shot["big"], lost, people[lost]["box"] / k)]

    def process(self, shot, fps, pose, model, lifter, device, people, source):
        """검출 결과 한 장으로 판단·경보·그리기·3D."""
        frame, frame_no, big = shot["frame"], shot["no"], shot["big"]
        k = frame.shape[1] / big.shape[1]
        t2, judge = time.perf_counter(), 0.0
        found = self.rescue(shot, people, fps, pose)
        active = {f[0] for f in found}
        img, s = to_send_size(big)    # 변환이 켜지면 고해상도 영상을 화면에 (박스·뼈대도 그 위에)
        s = s / k                      # 원본 좌표 → 화면 좌표 (k = 원본 폭 ÷ 변환 폭)
        infos, seen = [], {}
        for pid, box, xy, conf in found:
            p = get_person(people, pid, box, frame_no, fps, active, lambda: new_person(fps))
            p["box"] = box
            tj = time.perf_counter()
            started = update_person(p, xy, conf, model, fps, device, None, frame_no)
            if started:
                self.emit_alarm(started, p, source)
            self.track_floor(p, fps)
            judge += time.perf_counter() - tj
            mask = conf >= KPT_CONF
            seen[pid] = (xy, mask)
            if CAM_AUTO:
                self.camera.add(p["label"], xy, conf, frame.shape[1], frame.shape[0], frame_no)
            if view_p(p, mask)["shown"][-1] is not None:
                draw_person(img, box * s, xy * s, mask, view_p(p, mask)["shown"][-1])
            draw_label(img, box * s, p["label"], view_p(p, mask))
            lifted = self.stable_3d(p, lift_person(lifter, p["buffer"], device), mask, frame_no, fps)
            p["seen"] = (xy, mask, lifted)
            info = person_info(p, box * s, xy * s, mask, lifted)
            info["live"] = p["live3d"]
            info["pred"] = p.get("pred3d", False)
            info["down_sec"] = round(p.get("down", {}).get("low", 0.0))
            info["urgent"] = p.get("down", {}).get("sent") == "urgent"
            info["root"] = self.root_position(p, xy, mask, lifted, frame.shape[1], frame_no, fps, frame.shape[0])
            infos.append(info)
        infos += self.draw_held(img, s, people, active, frame_no, fps)
        self.watch_floor(people, seen, frame_no, fps, source)
        self.watch.keep_lost(people, frame_no, fps)
        forget_old(people, frame_no, fps)
        event = "urgent" if self.watch.urgent_now(people) else worst_event(people)
        if event:
            draw_banner(img, event, bottom=True)     # 위쪽은 웹 배너가 덮음
        self.record_stages(shot, judge, time.perf_counter() - t2 - judge, len(found))
        return img, infos

    def record_stages(self, shot, judge, view, people):
        """M03·M05: 구간별 처리시간 (화면 = 검출 이후 전체 − 판정), 추적 인원, 변환 여부."""
        for name, sec in (("read", shot["read"]), ("sr", shot["sr"]), ("pose", shot["pose"]), ("judge", judge), ("view3d", view)):
            self.note(name, sec)
        metrics.set_people(people)
        metrics.set_sr(shot["sr_name"] is not None)

    def note(self, stage, sec):
        metrics.observe_stage(stage, sec)

    def judge_all(self, shots, fps, pose, model, lifter, device, source):
        """[3단계] 판단·경보·그리기. (화면, 사람 정보, 변환 이름, 검출 시간, 판단·그리기 시간)을 낸다."""
        people, stream = {}, torch.cuda.Stream() if device == "cuda" else None   # 작은 모델이 YOLO 뒤에 줄 서지 않게 GPU 줄을 따로 씀 (RESULTS 54)
        for shot in shots:
            t0 = time.perf_counter()
            with torch.cuda.stream(stream):              # None이면 아무 일도 하지 않음
                img, infos = self.process(shot, fps, pose, model, lifter, device, people, source)
            self.status["frames"] = shot["no"] + 1
            yield img, infos, shot["sr_name"], shot["sr"] + shot["pose"], time.perf_counter() - t0
        self.flush(people, fps, source)

    def stable_3d(self, p, lifted, mask, frame_no, fps):
        """[화면 전용] 3D 자세: 잘 잡히면 변환기 결과(필터), 아니면 낙상 모션 매칭 예측이나 마지막 자세.
        예측 중에는 RECOVER프레임 연속 잘 잡혀야 관측으로 돌아가고(번갈아 튀는 것 방지),
        돌아갈 때는 BLEND프레임 동안 마지막에 보인 자세에서 섞어 넘어간다."""
        good = lifted is not None and mask.sum() >= MIN_3D and not self.upside_down(p, lifted)
        p["good_run"] = p.get("good_run", 0) + 1 if good else 0
        live = self.live_pose(p, lifted, frame_no, fps) if good else None   # 필터는 잘 잡힌 프레임마다 갱신
        if live is not None and (not p.get("pred3d") or p["good_run"] >= RECOVER):
            if not p.get("live3d", True):
                p["blend_from"], p["blend_left"] = p.get("shown3d"), BLEND
            p["live3d"], p["pred3d"], p["gap_match"], p["good_at"] = True, False, None, frame_no
            p.setdefault("hist3d", deque(maxlen=GAP_K)).append(live)   # 예측 기준: 화면에 보여 준 관측 자세만
            out = self.blend(p, live)
        else:
            p["live3d"] = False
            pred = self.gap_pose(p, (frame_no - p.get("good_at", frame_no)) / fps)
            p["pred3d"] = pred is not None
            out = pred or p.get("shown3d") or p.get("pose3d")
        p["shown3d"] = grounded(out)
        return p["shown3d"]

    def live_pose(self, p, lifted, frame_no, fps):
        """변환기 결과를 One Euro로 거른다. 누운 채 몸 방향이 갑자기 뒤집히면 이 프레임은 무시."""
        joints, hip_h = lifted
        lying = hip_h < LOW_HIP and falling_recently(p)
        if lying and p.get("pose3d") is not None and flipped(p["pose3d"][0], joints):
            return p["pose3d"]
        f = p.setdefault("euro3d", new_filter())
        dt = max(frame_no - p.get("euro_at", frame_no - 1), 1) / fps
        p["euro_at"] = frame_no
        down = p["shown"][-1] == 2                       # 강한 필터는 DOWN이 된 뒤에만 (넘어지는 중에는 빨리 따라가게)
        params = (LYING_CUTOFF, LYING_BETA) if lying and down else ()
        if TURN_ON and p["shown"][-1] == 0 and f["x"] is not None:   # 몸이 뒤집혔으면 필터의 기억도 같이 돌려 몸이 찌그러지지 않게
            jump = angle_diff(body_yaw(joints), body_yaw(f["x"][:-1].reshape(17, 3)))
            if abs(jump) > 60:
                for k in ("x", "dx"):
                    f[k][:-1] = turn(f[k][:-1].reshape(17, 3), jump).ravel()
        out = one_euro(f, np.append(joints.ravel(), hip_h), dt, *params)
        p["pose3d"] = grounded((out[:-1].reshape(17, 3), float(out[-1])))
        return p["pose3d"]

    def blend(self, p, pose):
        """예측·멈춤 → 관측으로 돌아온 직후: 마지막에 보인 자세에서 새 자세로 몇 프레임에 걸쳐 섞는다."""
        left, src = p.get("blend_left", 0), p.get("blend_from")
        if not left or src is None:
            return pose
        p["blend_left"] = left - 1
        w = left / (BLEND + 1)
        return src[0] * w + pose[0] * (1 - w), src[1] * w + pose[1] * (1 - w)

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
        cam_h, pitch, hfov = self.camera.values()
        focal = width / (2 * np.tan(np.radians(hfov) / 2))
        dx, dy, th = (u - width / 2) / focal, (v - height / 2) / focal, np.radians(pitch)
        down = dy * np.cos(th) + np.sin(th)          # 시선이 아래로 향하는 정도
        if down <= 0.02:
            return None
        t = (cam_h - plane_h) / down          # plane_h 높이의 수평면과 만나는 점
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
        return self.lock_foot(p, lifted, xy, mask) if LOCK_ON else p["root"]

    def lock_foot(self, p, lifted, xy, mask):
        """[화면 전용] 걷는 동안 딛는 발이 미끄러지지 않게 위치(root)를 보정한다.
        딛는 발 = 2D 발목이 덜 움직이는 쪽 (반대쪽이 확실히 느려질 때만 바꿈).
        딛는 동안은 그 발의 바닥 위치가 그대로이도록 root를 맞추고,
        발을 바꿀 때마다 보정량을 줄여 실제 위치에서 멀어지지 않게 한다."""
        lk = p.setdefault("lock", {"foot": None, "anchor": None, "off": np.zeros(2), "prev": None})
        root = np.array(p["root"], float)
        if not (p["shown"][-1] == 0 and mask[15] and mask[16]):      # NORMAL이고 두 발목이 보일 때만
            lk.update(foot=None, prev=None)
            lk["off"] = lk["off"] * LOCK_FADE
            p["root"] = [round(float(v), 3) for v in root + lk["off"]]
            return p["root"]
        joints = lifted[0]
        ank = np.asarray(xy, float)[[15, 16]]
        speed = np.zeros(2) if lk["prev"] is None else np.linalg.norm(ank - lk["prev"], axis=1)
        lk["prev"] = ank
        foot = lk["foot"]
        if foot is None or speed[1 - foot] < LOCK_SWITCH * speed[foot]:
            foot = int(np.argmin(speed)) if foot is None else 1 - foot
            lk["off"] = lk["off"] * LOCK_KEEP
            cur = root + lk["off"]
            j = joints[15 + foot]
            lk["foot"], lk["anchor"] = foot, (j[0] + cur[0], j[2] - cur[1])   # 딛는 발의 바닥 위치
        j = joints[15 + foot]
        want = np.array([lk["anchor"][0] - j[0], j[2] - lk["anchor"][1]])
        lk["off"] = np.clip(want - root, -LOCK_MAX, LOCK_MAX) * LOCK_DECAY
        cur = root + lk["off"]
        lk["anchor"] = (j[0] + cur[0], j[2] - cur[1])          # 줄인 만큼 기준점도 같이 옮김
        p["root"] = [round(float(v), 3) for v in root + lk["off"]]
        return p["root"]

    def send_delayed(self):
        """[화면 전용] 지연 버퍼에서 가장 오래된 프레임을 끊긴 3D를 채워 보내고, 경보 클립에도 기록한다."""
        img, infos, rate, ms, sr_name = self.delayed.popleft()
        infos = self.smooth_centered(self.fill_gaps(infos))
        self.publish(frame_message(img, infos, rate, ms, sr_name))
        self.clips.add_frame(img, infos)
        self.sent += 1

    def smooth_centered(self, infos):
        """[화면 전용] 지연 버퍼 덕분에 앞뒤를 다 보고 고르게: 관절·골반 높이를 앞뒤 SMOOTH_K프레임 가우시안 평균.
        서 있으면 몸 방향을 맞춰 놓고 평균한 뒤(앞모습·뒷모습이 섞이지 않게) 방향은 steady_yaw로 따로 정한다."""
        out, span = [], max(SMOOTH_K, round(TURN_SEC * self.fps))
        for info in infos:
            pid = info["id"]
            past = self.sent_3d.setdefault(pid, deque(maxlen=span))
            if "kpts3d" not in info:
                out.append(info)
                continue
            future = [i for item in list(self.delayed)[:span] for i in item[1]
                      if i["id"] == pid and i.get("live") is True and "kpts3d" in i]
            frames = list(past) + [(np.asarray(i["kpts3d"], float), i["hip_h"]) for i in [info] + future]
            center, standing = len(past), TURN_ON and info.get("state") == "NORMAL"
            raw, yaws = frames[center][0], [body_yaw(k) for k, _ in frames]
            near = range(max(0, center - SMOOTH_K), min(len(frames), center + SMOOTH_K + 1))
            w = np.exp(-0.5 * ((np.array(near) - center) / SMOOTH_SIGMA) ** 2)
            w /= w.sum()
            joints = sum(wi * (turn(frames[n][0], yaws[center] - yaws[n]) if standing else frames[n][0]) for wi, n in zip(w, near))
            hip = float(sum(wi * frames[n][1] for wi, n in zip(w, near)))
            past.append(frames[center])          # 평균에는 원래 값을 씀 (두 번 흐려지지 않게)
            smooth = dict(info)
            smooth["hip_h"] = round(hip, 3)
            if info.get("state") == "NORMAL" and info.get("root"):   # 딛는 발(더 낮은 발목)의 바닥 위치는 평균 전 그대로
                k = 15 if raw[15, 1] <= raw[16, 1] else 16
                dx, dz = joints[k, 0] - raw[k, 0], joints[k, 2] - raw[k, 2]
                rx, rz = info["root"]
                smooth["root"] = [round(rx - dx, 3), round(rz + dz, 3)]
            if standing:
                self.yaw_off[pid] = angle_diff(self.steady_yaw(pid, yaws, center), yaws[center])
            else:                                                   # 넘어지기 시작하면 보정을 빠르게 줄여 실제 방향으로
                self.yaw.pop(pid, None)
                self.yaw_off[pid] = 0.8 * self.yaw_off.get(pid, 0.0)
            joints = turn(joints, self.yaw_off[pid])
            smooth["kpts3d"] = [[round(float(v), 3) for v in j] for j in joints]
            out.append(smooth)
        return out

    def steady_yaw(self, pid, yaws, center):
        """[화면 전용] 화면에 보일 몸 방향: 앞뒤 TURN_SEC의 평균 방향을 TURN_SPEED보다 빠르지 않게 따라간다."""
        goal = mean_yaw(yaws, np.arange(len(yaws)) - center, max(TURN_SEC * self.fps / 2, 1))
        last, sent = self.yaw.get(pid, (goal, self.sent))
        if self.sent - sent <= 0.3 * self.fps:                      # 잠깐이라도 이어져 보였으면 도는 속도를 제한
            step = TURN_SPEED * max(self.sent - sent, 1) / self.fps
            goal = last + float(np.clip(angle_diff(goal, last), -step, step))
        self.yaw[pid] = (goal, self.sent)
        return goal

    def fill_gaps(self, infos):
        """3D가 끊긴(예측·멈춤·안 보임) 사람: 직전에 보낸 실제 자세와 버퍼 안 다음 실제 자세 사이를 잇는다.
        끊김이 버퍼 길이의 2배보다 길면 그대로 둔다 (모션 매칭 예측)."""
        limit = 2 * self.delay_n
        self.last_live = {k: v for k, v in self.last_live.items() if self.sent - v[0] <= limit}
        out = []
        for pid in {i["id"] for i in infos} | set(self.last_live):
            info = next((i for i in infos if i["id"] == pid), None)
            if info is not None and info.get("live") is True and "kpts3d" in info:
                self.last_live[pid] = (self.sent, info)
                out.append(info)
                continue
            nxt = next(((k, i) for k, item in enumerate(self.delayed) for i in item[1]
                        if i["id"] == pid and i.get("live") is True and "kpts3d" in i), None)
            prev = self.last_live.get(pid)
            if prev is None or nxt is None:
                if info is not None:
                    out.append(info)
                continue
            k, b = nxt
            done = self.sent - prev[0]
            out.append(blend_info(prev[1], b, done / (done + k + 1), info))
        return out

    def draw_held(self, img, s, people, active, frame_no, fps):
        """잠깐 안 잡힌 사람: HOLD_SEC 동안 마지막 2D를 그리고, 넘어지던 사람이면 GAP_SEC까지 3D를 예측으로 이어 간다 (화면 전용)."""
        infos = []
        for pid, p in people.items():
            gap = frame_no - p["last"]
            if pid in active or "seen" not in p or gap > max(HOLD_SEC, GAP_SEC) * fps:
                continue
            xy, mask, lifted = p["seen"]
            shown = self.stable_3d(p, None, mask, frame_no, fps)   # 관절 부족과 같은 경로 (복귀 조건·이어 붙이기 공유)
            pred = shown if p.get("pred3d") else None
            if gap > HOLD_SEC * fps and pred is None:
                continue
            if gap <= HOLD_SEC * fps:
                if view_p(p, mask)["shown"][-1] is not None:
                    draw_person(img, p["box"] * s, xy * s, mask, view_p(p, mask)["shown"][-1])
                draw_label(img, p["box"] * s, p["label"], view_p(p, mask))
            info = person_info(p, p["box"] * s, xy * s, mask, shown or lifted)
            info["live"], info["pred"] = False, pred is not None
            info["root"] = p.get("root")
            infos.append(info)
        return infos

    def flush(self, people, fps, source):
        for p in people.values():
            for ev in flush_alarm(p["alarm"], p["probs"], fps):
                self.emit_alarm(ev, p, source)

    def run(self, source):
        """영상 읽기 → 관절 검출 → 판단·그리기 → 보내기. 앞 세 단계는 각자 스레드에서 미리 해 둔다."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pose, model, lifter = YOLO(POSE), load_model(WEIGHTS, device), load_lifter(LIFT_WEIGHTS, device)
        motion_db("fall")   # 끊김 채우기용 합성 장면 미리 준비 (약 1초)
        cap = open_source(source_path(source["kind"], source["value"]))
        fps, height = self.source_fps(cap, source), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self.label = source_label(source)            # 제외 구역을 찾는 이름
        self.clips, self.open_alarms, self.watch = ClipRecorder(fps), {}, FloorWatch()
        self.delayed, self.delay_n, self.last_live, self.sent = deque(), round(DELAY_SEC * fps), {}, 0
        self.sent_3d, self.yaw, self.yaw_off, self.fps = {}, {}, {}, fps
        self.camera = AutoCamera(source_label(source), DATA_DIR / "cameras.json") if CAM_AUTO else AutoCamera()
        metrics.set_running(True)
        shots = self.detect_all(ahead(self.read_frames(cap, source)), pose, device)
        if not rotate_on(resolve_sr(SETTINGS["sr_mode"], height)):   # 저해상도는 판단 결과를 보고 다시 검출하므로 미리 하지 않는다
            shots = ahead(shots)
        self.send_all(ahead(self.judge_all(shots, fps, pose, model, lifter, device, source)), fps, source["kind"] == "file")
        self.clips.finish()
        metrics.set_source_up(False)

    def send_all(self, judged, fps, paced):
        """[4단계] 화면 내보내기. 파일은 원래 재생 속도에 맞춘다. 처리 FPS는 가장 느린 단계로 정해진다."""
        rate, due = fps, time.perf_counter()
        for img, infos, sr_name, detect, judge in judged:
            t0 = time.perf_counter()
            elapsed = detect + judge
            self.delayed.append((img, infos, rate, elapsed * 1000, sr_name))   # 판단·경보는 이미 끝남, 화면만 늦게
            if len(self.delayed) > self.delay_n:
                self.send_delayed()
            send = time.perf_counter() - t0
            self.note("send", send)
            rate = 0.9 * rate + 0.1 / max(detect, judge, send, 1e-3)
            self.record_frame(elapsed, rate, fps)
            due = max(due + 1 / fps, time.perf_counter())
            if paced:
                time.sleep(max(0.0, due - time.perf_counter()))
        while self.delayed:
            self.send_delayed()

    def record_frame(self, elapsed, rate, fps):
        """M02·M03·M04: 프레임 수, 처리 FPS, 프레임 전체 시간, 화면 지연.
        지연 = 버퍼 프레임 수 ÷ 실제 프레임이 들어오는 속도(처리가 빨라도 원본 fps보다 빨리 들어오지 않음)."""
        metrics.count_frame()
        metrics.set_fps(rate)
        self.note("total", elapsed)
        metrics.set_delay(len(self.delayed) / max(min(rate, fps), 1e-3))
