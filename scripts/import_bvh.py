"""CMU 모캡(BVH) → COCO 17관절 3D (outputs/cmu_adl_<번호>/kpts3d.npz). 기존 GMDCSA-24 형식과 같게 맞춘다.
- y-up → z-up, 서 있을 때 골반 0.88m로 크기 맞춤, 120fps → 30fps, 발끝을 바닥(z=0)에, 첫 프레임 T포즈 제거
- 라벨: 골반 0.30m 미만 프레임은 바닥(2), 나머지 정상(0). 이름에 'adl'을 넣어 학습 코드가 일상 동작으로 인식
사용: PYTHONPATH=src python scripts/import_bvh.py 69_70 115_06 ..."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from sim3d import paths

SRC = paths.ROOT / "data" / "datasets" / "cmu_mocap" / "data"
HIP_REST, FPS, FLOOR_HIP = 0.88, 30, 0.30   # 서 있을 때 골반 높이(m)로 크기를 맞춘다 (GMDCSA 0.86m)
TO_ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # (x, y, z) y-up → (x, -z, y) z-up
COCO_BODY = {5: "LeftArm", 6: "RightArm", 7: "LeftForeArm", 8: "RightForeArm", 9: "LeftHand", 10: "RightHand",
             11: "LeftUpLeg", 12: "RightUpLeg", 13: "LeftLeg", 14: "RightLeg", 15: "LeftFoot", 16: "RightFoot"}


def parse_bvh(path):
    """BVH → (관절 목록, 모션 배열, 프레임 간격). 관절: name, parent, offset, channels."""
    toks, joints, stack, i = path.read_text().split(), [], [], 0
    while toks[i] != "MOTION":
        t = toks[i]
        if t in ("ROOT", "JOINT"):
            joints.append({"name": toks[i + 1], "parent": stack[-1] if stack else -1, "channels": []})
            i += 2
        elif t == "End":
            joints.append({"name": joints[stack[-1]]["name"] + "_end", "parent": stack[-1], "channels": []})
            i += 2
        elif t == "{":
            stack.append(len(joints) - 1)
            i += 1
        elif t == "}":
            stack.pop()
            i += 1
        elif t == "OFFSET":
            joints[stack[-1]]["offset"] = np.array(toks[i + 1:i + 4], float)
            i += 4
        elif t == "CHANNELS":
            n = int(toks[i + 1])
            joints[stack[-1]]["channels"] = toks[i + 2:i + 2 + n]
            i += 2 + n
        else:
            i += 1
    n_frames, frame_time = int(toks[i + 2]), float(toks[i + 5])
    return joints, np.array(toks[i + 6:], float).reshape(n_frames, -1), frame_time


def local_rotation(ch, vals):
    """채널 순서대로의 오일러 회전 (대문자 = 내재 회전, BVH 규칙)."""
    rch = [c for c in ch if c.endswith("rotation")]
    if not rch:
        return R.identity(len(vals))
    return R.from_euler("".join(c[0] for c in rch), vals[:, [ch.index(c) for c in rch]], degrees=True)


def forward_kinematics(joints, data):
    """모든 프레임의 관절 월드 위치(T, J, 3)와 월드 회전 목록."""
    pos, rot, col = np.zeros((len(data), len(joints), 3)), [None] * len(joints), 0
    for j, jt in enumerate(joints):
        ch = jt["channels"]
        vals = data[:, col:col + len(ch)]
        col += len(ch)
        local = local_rotation(ch, vals)
        if jt["parent"] < 0:
            pos[:, j] = jt["offset"] + vals[:, [ch.index(c) for c in ("Xposition", "Yposition", "Zposition")]]
            rot[j] = local
        else:
            p = jt["parent"]
            pos[:, j] = pos[:, p] + rot[p].apply(np.tile(jt["offset"], (len(data), 1)))
            rot[j] = rot[p] * local
    return pos, rot


def rest_hip(joints, n_cols, idx):
    """휴지 자세(회전 0)에서 골반(LeftUpLeg) 높이 = 골반 - 가장 낮은 점."""
    pos, _ = forward_kinematics(joints, np.zeros((1, n_cols)))
    return pos[0, idx["LeftUpLeg"], 1] - pos[0, :, 1].min()


def face_points(pos, rot, idx):
    """머리 뼈와 머리 방향으로 코·눈·귀(COCO 0~4)를 만든다 (미터 단위 pos 기준)."""
    h = idx["Head"]
    hc = (pos[:, h] + pos[:, idx["Head_end"]]) / 2
    f, u, l = (rot[h].apply(v) for v in ([0, 0, 1], [0, 1, 0], [1, 0, 0]))   # CMU 휴지 자세: 앞 +z, 왼쪽 +x
    return [hc + f * 0.10,
            hc + f * 0.08 + u * 0.03 + l * 0.035, hc + f * 0.08 + u * 0.03 - l * 0.035,
            hc + l * 0.075, hc - l * 0.075]


def to_coco(pos, rot, idx):
    """미터 단위 월드 위치 → COCO 17관절 (T, 17, 3), y-up."""
    out = np.zeros((len(pos), 17, 3))
    for k, p in enumerate(face_points(pos, rot, idx)):
        out[:, k] = p
    for k, name in COCO_BODY.items():
        out[:, k] = pos[:, idx[name]]
    return out


def convert(motion):
    """동작 번호(예: 69_70) → (kpts z-up 30fps, states)."""
    subject = int(motion.split("_")[0])
    joints, data, frame_time = parse_bvh(SRC / f"{subject:03d}" / f"{motion}.bvh")
    data = data[1:]   # cgspeed 변환본은 모든 파일의 첫 프레임이 T포즈(위치는 첫 동작) → 항상 제거
    idx = {jt["name"]: j for j, jt in enumerate(joints)}
    pos, rot = forward_kinematics(joints, data)
    pos *= HIP_REST / rest_hip(joints, data.shape[1], idx)
    kpts = to_coco(pos, rot, idx) @ TO_ZUP.T
    feet = pos[:, [idx["LeftToeBase_end"], idx["RightToeBase_end"], idx["LeftFoot"], idx["RightFoot"]]] @ TO_ZUP.T
    kpts[..., 2] -= feet[..., 2].min()
    step = max(1, round(1 / frame_time / FPS))
    kpts = kpts[::step]
    hip = kpts[:, 11:13, 2].mean(1)
    return kpts.astype(np.float32), np.where(hip < FLOOR_HIP, 2, 0).astype(np.int8)


def save(motion, kpts, states):
    out = paths.OUTPUT_DIR / f"cmu_adl_{motion}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "kpts3d.npz", kpts=kpts, states=states, fps=np.float64(FPS))
    hip = kpts[:, 11:13, 2].mean(1)
    print(f"[bvh] {out.name:<18} 프레임 {len(kpts):>4} | 골반 시작 {hip[0]:.2f} 최저 {hip.min():.2f}m | 바닥 프레임 {int((states == 2).sum())}")


def main():
    for motion in sys.argv[1:]:
        save(motion, *convert(motion))


if __name__ == "__main__":
    main()
