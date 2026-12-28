// 리깅 캐릭터 (S5-B3): 3D 관절 17점(COCO)으로 MPFB 캐릭터의 뼈를 돌린다.
// 방식: 매 프레임 휴지 자세로 되돌린 뒤 root(몸통 방향) → 목 → 팔다리 순서로
//       "지금 뼈 방향 → 목표 방향" 최소 회전을 월드 기준으로 곱한다. 비틀림은 휴지 자세 유지.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const MODEL_URL = "models/human.glb";
const STATE_COLOR = { NORMAL: 0x22c55e, FALLING: 0xf59e0b, DOWN: 0xef4444, WAIT: 0x9aa3b2 };
// [움직일 뼈, 방향을 잴 끝 뼈, 시작 관절, 끝 관절] — 부모가 먼저 오도록 순서 유지
const LIMBS = [
  ["upperarm01.L", "lowerarm01.L", 5, 7], ["lowerarm01.L", "wrist.L", 7, 9],
  ["upperarm01.R", "lowerarm01.R", 6, 8], ["lowerarm01.R", "wrist.R", 8, 10],
  ["upperleg01.L", "lowerleg01.L", 11, 13], ["lowerleg01.L", "foot.L", 13, 15],
  ["upperleg01.R", "lowerleg01.R", 12, 14], ["lowerleg01.R", "foot.R", 14, 16],
];

let model = null;
let mesh = null;
const bones = {};
const rest = new Map();

export function loadCharacter(scene) {
  new GLTFLoader().load(MODEL_URL, (gltf) => {
    model = gltf.scene;
    model.traverse((o) => {
      if (o.isBone) {
        bones[o.userData.name ?? o.name] = o;   // GLTFLoader가 이름의 '.'을 지우므로 원래 이름으로 찾는다
        rest.set(o, o.quaternion.clone());
      }
      if (o.isSkinnedMesh) {
        mesh = o;
        o.material = new THREE.MeshStandardMaterial({ color: STATE_COLOR.WAIT, roughness: 0.7, transparent: true });
        o.frustumCulled = false;
      }
    });
    model.visible = false;
    scene.add(model);
  });
}

function worldPos(name) {
  return bones[name].getWorldPosition(new THREE.Vector3());
}

function mid(a, b) {
  return a.clone().add(b).multiplyScalar(0.5);
}

function rotateWorld(bone, q) {
  // 뼈에 월드 기준 회전 q를 더한다: local = parent⁻¹ · q · world
  const world = bone.getWorldQuaternion(new THREE.Quaternion());
  const parent = bone.parent.getWorldQuaternion(new THREE.Quaternion());
  bone.quaternion.copy(parent.invert().multiply(q.multiply(world)));
  bone.updateMatrixWorld(true);
}

function aim(name, endName, dir) {
  const cur = worldPos(endName).sub(worldPos(name)).normalize();
  rotateWorld(bones[name], new THREE.Quaternion().setFromUnitVectors(cur, dir.clone().normalize()));
}

function basis(right, up) {
  // 오른쪽·위 벡터로 몸통 좌표계(쿼터니언)를 만든다
  const x = right.clone().normalize();
  const z = new THREE.Vector3().crossVectors(x, up).normalize();
  const y = new THREE.Vector3().crossVectors(z, x);
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}

function resetPose() {
  rest.forEach((q, b) => b.quaternion.copy(q));
  model.position.set(0, 0, 0);
  model.updateMatrixWorld(true);
}

function poseRoot(J) {
  // 몸통 방향: 오른쪽 = 오른골반→왼골반, 위 = 골반 중점→어깨 중점. 그다음 골반 위치를 맞춘다
  const hipL = worldPos("upperleg01.L"), hipR = worldPos("upperleg01.R");
  const restQ = basis(hipL.clone().sub(hipR), worldPos("neck01").sub(mid(hipL, hipR)));
  const goalQ = basis(J[11].clone().sub(J[12]), mid(J[5], J[6]).sub(mid(J[11], J[12])));
  rotateWorld(bones.root, goalQ.multiply(restQ.invert()));
  const hip = mid(worldPos("upperleg01.L"), worldPos("upperleg01.R"));
  model.position.add(mid(J[11], J[12]).sub(hip));
  model.updateMatrixWorld(true);
}

// 바닥 붙이기: 뼈(관절 중심) 높이에서 살 두께를 뺀 값이 몸의 가장 낮은 점
const GROUND = [["toe1-1.L", 0.02], ["toe1-1.R", 0.02], ["foot.L", 0.07], ["foot.R", 0.07],
  ["wrist.L", 0.03], ["wrist.R", 0.03], ["head", 0.10], ["spine03", 0.12], ["lowerleg02.L", 0.05], ["lowerleg02.R", 0.05]];

function groundCharacter(state) {
  // 서 있으면 발끝을 바닥에 딱 붙이고, 누우면 몸 어디도 바닥 아래로 안 들어가게만 들어 올린다
  const low = Math.min(...GROUND.filter(([n]) => bones[n]).map(([n, r]) => worldPos(n).y - r));
  model.position.y += -low;   // 모든 상태: 가장 낮은 곳을 바닥에 (모델 다리 길이 차이로 뜨는 것 방지)
  model.updateMatrixWorld(true);
}

// 딛는 발 고정 (화면에 그리는 마지막 단계, RESULTS 37)
// 서버의 발 고정은 관절 좌표 기준이라, 캐릭터 다리 길이와 걷기 보정이 더해지면 화면의 발은 다시 미끄러진다.
// 딛는 발은 디딘 자리에 두고 엉덩이~발목을 IK로 다시 맞춘다. 몸은 옮기지 않는다. 발을 떼면 원래 자세로 부드럽게 돌아간다.
const PLANT = true;
const PLANT_KEEP = 0.2;      // 딛는 발을 바꾼 뒤 이 시간(초)은 다시 바꾸지 않음
const PLANT_RELEASE = 0.12;  // 뗀 발이 원래 자세로 돌아가는 시간(초)
const PLANT_BLEND = 0.08;    // 딛는 자세 ↔ 뗀 자세를 섞어 넘어가는 시간(초)
const FOOT_LOW = 0.02;       // 다른 발보다 이만큼(m) 넘게 들려 있으면 딛는 발로 보지 않음
const KNEE_MIN = 12;           // 딛는 다리도 이만큼은 굽혀 둔다(도)
const KNEE_PEAK = 62, KNEE_GAIN = 1.35;   // 걸을 때 뗀 발의 무릎이 가장 많이 굽는 각도(CMU 걸음 기준, 도) / 최대 보정 배율
const PLANT_MAX = 0.35;      // 원래 자세와 이보다 멀어지면(m) 디딘 자리를 끌어온다
const LEG = { L: ["upperleg01.L", "lowerleg01.L", "foot.L"], R: ["upperleg01.R", "lowerleg01.R", "foot.R"] };
const plant = { side: null, since: 0, t: 0, raw: null, speed: { L: 0, R: 0 }, spot: new THREE.Vector3(),
  off: { L: new THREE.Vector3(), R: new THREE.Vector3() }, hold: { L: 0, R: 0 }, peak: { L: 62, R: 62 } };

function resetPlant() {
  plant.side = plant.raw = null;
  plant.off.L.set(0, 0, 0);
  plant.off.R.set(0, 0, 0);
}

function footSpeeds(raw, dt) {
  // 고정하기 전 두 발의 수평 속도 (0.1초 정도로 다듬음)
  for (const k of ["L", "R"]) {
    const v = plant.raw ? Math.hypot(raw[k].x - plant.raw[k].x, raw[k].z - plant.raw[k].z) / dt : 0;
    plant.speed[k] += (v - plant.speed[k]) * Math.min(1, dt / 0.1);
  }
  plant.raw = raw;
}

function stanceSide(now, raw) {
  // 덜 움직이는 발이 딛는 발. 반대쪽이 확실히 느려지고, 들려 있지 않을 때만 바꾼다
  if (!plant.side) return plant.speed.L <= plant.speed.R ? "L" : "R";
  const other = plant.side === "L" ? "R" : "L";
  const change = now - plant.since > PLANT_KEEP * 1000 && plant.speed[other] < 0.7 * plant.speed[plant.side]
    && raw[other].y < raw[plant.side].y + FOOT_LOW;
  return change ? other : plant.side;
}

function kneePoint(hip, knee, target, a, b) {
  // 허벅지 a, 종아리 b로 hip에서 target에 닿을 때의 무릎 위치 (지금 굽힌 방향 유지)
  const dir = target.clone().sub(hip), d = Math.min(Math.max(dir.length(), Math.abs(a - b) + 0.01), a + b - 0.002);
  dir.normalize();
  const along = (a * a - b * b + d * d) / (2 * d);
  const bend = knee.clone().sub(hip);
  bend.addScaledVector(dir, -bend.dot(dir));
  if (bend.lengthSq() < 1e-6) bend.set(0, 0, 1);
  return hip.clone().addScaledVector(dir, along).addScaledVector(bend.normalize(), Math.sqrt(Math.max(a * a - along * along, 0)));
}

function legTo(side, target) {
  // 엉덩이~무릎~발목을 target에 맞추고 발의 방향은 그대로 둔다
  const [up, low, foot] = LEG[side];
  const hip = worldPos(up), knee = worldPos(low), ankle = worldPos(foot);
  const footQ = bones[foot].getWorldQuaternion(new THREE.Quaternion());
  const k = kneePoint(hip, knee, target, hip.distanceTo(knee), knee.distanceTo(ankle));
  aim(up, low, k.clone().sub(hip));
  aim(low, foot, target.clone().sub(worldPos(low)));
  bones[foot].quaternion.copy(bones[foot].parent.getWorldQuaternion(new THREE.Quaternion()).invert().multiply(footQ));
  bones[foot].updateMatrixWorld(true);
}

function kneeBend(side) {
  // 무릎을 굽힌 각도(도). 0 = 완전히 폄
  const [up, low, foot] = LEG[side], knee = worldPos(low);
  return 180 - THREE.MathUtils.radToDeg(worldPos(up).sub(knee).angleTo(worldPos(foot).sub(knee)));
}

function legReach(side, bend) {
  // 무릎을 bend도 굽혔을 때 엉덩이~발목 거리
  const [up, low, foot] = LEG[side], knee = worldPos(low);
  const a = worldPos(up).distanceTo(knee), b = knee.distanceTo(worldPos(foot));
  return Math.sqrt(a * a + b * b + 2 * a * b * Math.cos(THREE.MathUtils.degToRad(bend)));
}

function extraBend(side) {
  // 걷는데 최근 가장 많이 굽힌 각도가 KNEE_PEAK보다 작으면, 뗀 발의 무릎을 그 비율만큼 더 굽힌다 (영상에서 작게 추정되는 것 보정)
  const bend = kneeBend(side);
  plant.peak[side] = Math.max(plant.peak[side] * 0.997, bend, 25);
  const gain = Math.min(KNEE_PEAK / plant.peak[side], KNEE_GAIN);
  return bend + Math.max(gain - 1, 0) * Math.max(bend - 15, 0) * gait.moving;
}

function placeFoot(side, raw, dt) {
  // hold: 딛는 발이면 1로, 떼면 0으로. 뗀 발은 무릎 굽힘을 살리고, 딛는 발은 자리를 지킨다
  const step = 1 - Math.exp(-dt / PLANT_BLEND), hip = worldPos(LEG[side][0]);
  plant.hold[side] += ((side === plant.side ? 1 : 0) - plant.hold[side]) * step;
  const planted = raw.clone().add(plant.off[side]);
  const free = planted.clone().sub(hip).setLength(legReach(side, extraBend(side))).add(hip);
  const spot = free.lerp(planted, plant.hold[side]).sub(hip);
  const most = Math.max(raw.distanceTo(hip), legReach(side, KNEE_MIN));       // 다리가 일자로 펴지며 무릎이 튀지 않게
  legTo(side, spot.clampLength(0, most).add(hip));
}

function plantFeet(state) {
  const now = performance.now(), dt = Math.min(Math.max((now - plant.t) / 1000, 0.001), 0.1);
  plant.t = now;
  if (!PLANT || state !== "NORMAL") return resetPlant();
  const raw = { L: worldPos("foot.L"), R: worldPos("foot.R") };
  if (plant.raw && raw.L.distanceTo(plant.raw.L) > 0.5) resetPlant();   // 순간이동하면 새로 시작
  footSpeeds(raw, dt);
  const side = stanceSide(now, raw);
  if (side !== plant.side) {
    plant.side = side;
    plant.since = now;
    plant.spot.copy(raw[side]).add(plant.off[side]);
  }
  plant.off[side].set(plant.spot.x - raw[side].x, 0, plant.spot.z - raw[side].z);
  if (plant.off[side].length() > PLANT_MAX) {
    plant.off[side].setLength(PLANT_MAX);
    plant.spot.copy(raw[side]).add(plant.off[side]);
  }
  plant.off[side === "L" ? "R" : "L"].multiplyScalar(Math.exp(-dt / PLANT_RELEASE));
  for (const k of ["L", "R"]) placeFoot(k, raw[k], dt);
}

// 걷기 보정 (산업안전 화면 전용 가공 — 판단·기록·모캡 앱에는 쓰지 않음)
// 멀리 있어 다리 벌림이 2D에 안 찍히면, 실제 이동 속도에 맞춰 다리·무릎·팔 흔들기를 덧붙인다.
// 보폭·각도는 고정값 없이 계산: 보폭 = 다리 길이 × (0.3 + 0.37 × 속도), 가까이서 관측한 실제 보폭으로 사람별 비율 학습
const GAIT_ON = true;
const gait = { phase: 0, speed: 0, lastHip: null, lastT: 0, peak: 0, ratio: 1, moving: 0 };

function legLength(J) {
  const l = J[11].distanceTo(J[13]) + J[13].distanceTo(J[15]);
  const r = J[12].distanceTo(J[14]) + J[14].distanceTo(J[16]);
  return Math.max((l + r) / 2, 0.5);
}

function gaitStep(J) {
  // 속도·보폭·박자를 갱신하고 [보정 강도 계산용 값들]을 돌려준다
  const now = performance.now(), hip = mid(J[11], J[12]);
  const dt = gait.lastT ? Math.min((now - gait.lastT) / 1000, 0.1) : 0;
  const v = gait.lastHip && dt > 0 ? Math.hypot(hip.x - gait.lastHip.x, hip.z - gait.lastHip.z) / dt : 0;
  gait.lastHip = hip;
  gait.lastT = now;
  gait.speed += (v - gait.speed) * 0.1;
  const L = legLength(J), spread = J[15].distanceTo(J[16]);
  const base = L * Math.min(Math.max(0.3 + 0.37 * gait.speed, 0.3), 1.0);     // 보행 연구의 보폭-속도 관계
  gait.peak = Math.max(gait.peak * 0.995, spread);                              // 최근 최대 발 간격 ≈ 실제 보폭
  const moving = Math.min(Math.max((gait.speed - 0.25) / 0.5, 0), 1);
  const closed = Math.min(Math.max(1 - gait.peak / (0.5 * L), 0), 1);          // 최근 2~3초 동안 발이 계속 붙어 보일수록 1 (한 걸음마다 켜졌다 꺼지지 않게, RESULTS 37)
  if (moving > 0.5 && closed < 0.3) {                                           // 가까이서 다리가 잘 보일 때 사람별 비율 학습
    gait.ratio += 0.02 * (Math.min(Math.max(gait.peak / base, 0.6), 1.4) - gait.ratio);
  }
  const step = base * gait.ratio;
  gait.phase += Math.PI * gait.speed * dt / step;                                // 한 걸음마다 반 주기
  gait.moving = moving;
  return { L, step, moving, closed };
}

function swing(name, axis, deg) {
  if (bones[name] && Math.abs(deg) > 0.1) {
    rotateWorld(bones[name], new THREE.Quaternion().setFromAxisAngle(axis, THREE.MathUtils.degToRad(deg)));
  }
}

function applyGait(J, state) {
  const { L, step, moving, closed } = gaitStep(J);
  const w = GAIT_ON && state === "NORMAL" ? moving * closed : 0;
  if (w <= 0.01) return;
  const hipDeg = THREE.MathUtils.radToDeg(Math.asin(Math.min(step / 2 / L, 0.9)));   // 보폭과 다리 길이로 계산
  const side = J[11].clone().sub(J[12]);                                              // 몸의 좌우 축 (오른쪽 → 왼쪽)
  side.y = 0;
  side.normalize();
  const s = Math.sin(gait.phase), c = Math.cos(gait.phase);
  swing("upperleg01.L", side, w * hipDeg * s);                 // +: 다리가 뒤로
  swing("upperleg01.R", side, -w * hipDeg * s);
  swing("lowerleg01.L", side, w * 1.6 * hipDeg * Math.max(0, -c));   // 앞으로 나가는 다리의 무릎 굽힘
  swing("lowerleg01.R", side, w * 1.6 * hipDeg * Math.max(0, c));
  swing("upperarm01.L", side, -w * 0.6 * hipDeg * s);          // 팔은 다리와 반대로
  swing("upperarm01.R", side, w * 0.6 * hipDeg * s);
}

export function poseCharacter(J, state, live = true) {
  if (!model) return;
  model.visible = true;
  resetPose();
  poseRoot(J);
  aim("neck01", "head", mid(J[3], J[4]).sub(mid(J[5], J[6])));
  LIMBS.forEach(([b, e, s, t]) => aim(b, e, J[t].clone().sub(J[s])));
  applyGait(J, state);
  groundCharacter(state);
  plantFeet(state);
  mesh.material.color.setHex(STATE_COLOR[state] ?? STATE_COLOR.WAIT);
  mesh.material.opacity = typeof live === "number" ? live : (live ? 1 : 0.35);   // 끊긴 동안은 반투명: 실시간 자세가 아님을 표시
}

export function hideCharacter() {
  if (model) model.visible = false;
}
