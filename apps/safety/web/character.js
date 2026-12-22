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

export function poseCharacter(J, state, live = true) {
  if (!model) return;
  model.visible = true;
  resetPose();
  poseRoot(J);
  aim("neck01", "head", mid(J[3], J[4]).sub(mid(J[5], J[6])));
  LIMBS.forEach(([b, e, s, t]) => aim(b, e, J[t].clone().sub(J[s])));
  mesh.material.color.setHex(STATE_COLOR[state] ?? STATE_COLOR.WAIT);
  mesh.material.opacity = live ? 1 : 0.35;   // 끊긴 동안은 반투명: 실시간 자세가 아님을 표시
}

export function hideCharacter() {
  if (model) model.visible = false;
}
