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

// 발 고정 (걸을 때 미끄러짐 방지): 바닥을 딛는 발(더 낮은 발)은 땅에 붙여 두고 몸을 옮긴다
const FOOT_LOCK = false;    // 꺼 둠: 3D 발 높이가 흔들려 딛는 발 판정이 자주 바뀌고 몸이 밀림 (RESULTS 23)
const FOOT = { L: "toe1-1.L", R: "toe1-1.R" };
const STANCE_GAP = 0.02;     // 두 발 높이 차가 이보다 커야 딛는 발을 바꿈 (깜빡임 방지)
const OFFSET_DECAY = 0.97;   // 관측 위치에서 너무 멀어지지 않게 매 프레임 조금씩 되돌림
let stance = null;
const stancePos = new THREE.Vector3();
const footOffset = new THREE.Vector3();

function lockFeet(state) {
  if (state !== "NORMAL") {
    stance = null;
    footOffset.set(0, 0, 0);
    return;
  }
  model.position.add(footOffset);
  model.updateMatrixWorld(true);
  const l = worldPos(FOOT.L), r = worldPos(FOOT.R);
  const side = l.y < r.y - STANCE_GAP ? "L" : r.y < l.y - STANCE_GAP ? "R" : (stance ?? (l.y <= r.y ? "L" : "R"));
  const foot = side === "L" ? l : r;
  if (side === stance) {
    const shift = new THREE.Vector3(stancePos.x - foot.x, 0, stancePos.z - foot.z);
    footOffset.add(shift);
    model.position.add(shift);
  } else {
    stance = side;
    stancePos.copy(foot);
  }
  footOffset.multiplyScalar(OFFSET_DECAY);
  model.updateMatrixWorld(true);
}

// 걷기 보정 (산업안전 화면 전용 가공 — 판단·기록·모캡 앱에는 쓰지 않음)
// 멀리 있어 다리 벌림이 2D에 안 찍히면, 실제 이동 속도에 맞춰 다리·무릎·팔 흔들기를 덧붙인다.
// 보폭·각도는 고정값 없이 계산: 보폭 = 다리 길이 × (0.3 + 0.37 × 속도), 가까이서 관측한 실제 보폭으로 사람별 비율 학습
const GAIT_ON = true;
const gait = { phase: 0, speed: 0, lastHip: null, lastT: 0, peak: 0, ratio: 1 };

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
  const closed = Math.min(Math.max(1 - spread / (0.5 * L), 0), 1);              // 발이 붙어 보일수록 1
  if (moving > 0.5 && closed < 0.3) {                                           // 가까이서 다리가 잘 보일 때 사람별 비율 학습
    gait.ratio += 0.02 * (Math.min(Math.max(gait.peak / base, 0.6), 1.4) - gait.ratio);
  }
  const step = base * gait.ratio;
  gait.phase += Math.PI * gait.speed * dt / step;                                // 한 걸음마다 반 주기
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
  if (FOOT_LOCK) lockFeet(state);
  mesh.material.color.setHex(STATE_COLOR[state] ?? STATE_COLOR.WAIT);
  mesh.material.opacity = typeof live === "number" ? live : (live ? 1 : 0.35);   // 끊긴 동안은 반투명: 실시간 자세가 아님을 표시
}

export function hideCharacter() {
  if (model) model.visible = false;
}
